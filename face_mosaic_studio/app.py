"""Desktop UI for Face Mosaic Studio.

Run with ``python app.py``.  The UI is intentionally built on Tkinter so a
fresh Python installation can run it without a large GUI framework.
"""

from __future__ import annotations

import queue
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from collections import OrderedDict, deque
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

# OpenCV otherwise picks the full logical CPU count.  On high-core machines
# that oversubscription makes each DNN call compete with Tk's preview thread
# and produces visible seek jitter.  Eight workers is a good upper bound for
# this small real-time model while still leaving the UI responsive.
try:
    cv2.setNumThreads(min(8, max(1, cv2.getNumberOfCPUs())))
except (AttributeError, cv2.error):
    pass

try:  # Supports both ``python app.py`` and ``python -m face_mosaic_studio.app``.
    from .processor import EffectMode, MosaicProcessor, ProcessingConfig
    from .draft import DraftExportWorker, DraftProgress
    from .media import prepare_video_for_opencv
except ImportError:
    from processor import EffectMode, MosaicProcessor, ProcessingConfig
    from draft import DraftExportWorker, DraftProgress
    from media import prepare_video_for_opencv


@dataclass
class PreviewPacket:
    frame: np.ndarray
    index: int
    is_seek: bool = False
    # Every seek request gets a monotonically increasing generation.  The UI
    # can discard packets from an older generation immediately after a drag,
    # instead of painting stale frames that were already waiting in the queue.
    generation: int = 0


@dataclass
class ExportProgress:
    written: int
    total: int
    done: bool = False
    error: str = ""


def playback_frame_index(anchor_frame: int, elapsed_seconds: float, fps: float, speed: float) -> int:
    """Map wall-clock playback time to a source frame index.

    The detector may take longer than one source frame interval on a CPU-only
    machine. Playback still follows the video's clock by skipping intermediate
    source frames instead of letting inference time silently turn 2x into 1x.
    """
    safe_fps = max(1.0, float(fps))
    safe_speed = max(0.25, min(3.0, float(speed)))
    elapsed = max(0.0, float(elapsed_seconds))
    return max(int(anchor_frame), int(anchor_frame) + int(elapsed * safe_fps * safe_speed))


def playback_frame_due_seconds(anchor_frame: int, next_frame: int, fps: float, speed: float) -> float:
    """Return the wall-clock offset at which ``next_frame`` may be shown."""
    safe_fps = max(1.0, float(fps))
    safe_speed = max(0.25, min(3.0, float(speed)))
    return max(0.0, float(int(next_frame) - int(anchor_frame))) / (safe_fps * safe_speed)


def preview_needs_detector(
    frame_index: int,
    interval: int,
    speed: float,
    has_face_tracks: bool,
    did_seek: bool = False,
) -> bool:
    """Decide when the preview may afford a full detector refresh.

    At normal speed the configured cadence is preserved.  Fast playback uses
    optical-flow rendering between refreshes so a CPU-only machine can keep
    the source clock instead of blocking on SCRFD/YuNet for every frame.
    Seeking and an empty track set always force a detector pass.
    """
    if did_seek or not has_face_tracks:
        return True
    safe_interval = max(1, int(interval))
    return float(speed) <= 1.0 and int(frame_index) % safe_interval == 0


class PreviewFrameCache:
    """Small LRU cache for decoded and processed seek frames.

    The cache is bounded by count and stores only frames requested through the
    timeline.  It keeps repeated scrubbing responsive without retaining an
    entire video in memory.
    """

    def __init__(self, capacity: int = 24) -> None:
        self.capacity = max(0, int(capacity))
        self._items: OrderedDict[tuple, np.ndarray] = OrderedDict()

    def get(self, key: tuple) -> np.ndarray | None:
        value = self._items.pop(key, None)
        if value is None:
            return None
        self._items[key] = value
        return value.copy()

    def put(self, key: tuple, frame: np.ndarray) -> None:
        if self.capacity <= 0 or frame is None or frame.size == 0:
            return
        self._items.pop(key, None)
        self._items[key] = frame.copy()
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()


class PreviewWorker(threading.Thread):
    def __init__(self, path: str, output_queue: queue.Queue, stop_event: threading.Event, pause_event: threading.Event, config_getter, speed_getter):
        super().__init__(daemon=True)
        self.path = path
        self.output_queue = output_queue
        self.stop_event = stop_event
        self.pause_event = pause_event
        self.config_getter = config_getter
        self.speed_getter = speed_getter
        self.seek_lock = threading.Lock()
        # A slider emits many positions during one drag.  Keeping one
        # ``seek_target`` made the worker discard every completed frame except
        # the last one.  A short FIFO lets the preview visibly follow the
        # pointer while bounding work after a very fast drag.
        self.seek_targets: deque[tuple[int, int, bool, bool]] = deque()
        # A long FIFO turns a quick drag into seconds of stale work.  Keep a
        # short, ordered window so the pointer remains responsive while the
        # worker still presents intermediate positions instead of jumping to
        # the final release frame.
        self.max_seek_backlog = 16
        self.seek_generation = 0
        self.active_seek_generation = 0
        # A drag is one logical preview session.  Reusing one generation for
        # all pointer positions lets the UI paint the ordered intermediate
        # frames instead of treating every mouse move as a replacement seek.
        self.drag_generation: int | None = None
        self.processor = MosaicProcessor()
        self.frame_cache = PreviewFrameCache(capacity=24)
        # Full detector refreshes run outside the playback loop. The playback
        # thread can therefore keep decoding and rendering source frames while
        # SCRFD/YuNet updates the stable tracks in the background.
        self.detector_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-detector")
        self.detector_future: Future | None = None
        self.detector_processor: MosaicProcessor | None = None
        self.last_detector_frame = -10**9
        self.detector_refresh_in_flight = False

    def _clear_output_queue(self) -> None:
        while True:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                return

    def request_seek(
        self,
        frame_index: int,
        *,
        replace_pending: bool = False,
        fast_preview: bool = False,
    ) -> int:
        """Queue a seek and return its generation.

        Slider callbacks arrive faster than a CPU detector can finish.  A
        replacement request therefore clears both pending decoder work and
        already-rendered packets.  The generation is also attached to output
        packets so one in-flight frame cannot reappear after a newer drag.
        """
        with self.seek_lock:
            target = max(0, int(frame_index))
            if (
                not replace_pending
                and self.seek_targets
                and self.seek_targets[-1][0] == target
                and self.seek_targets[-1][3] == bool(fast_preview)
            ):
                return self.seek_targets[-1][1]
            if fast_preview:
                # Fast preview requests belong to the drag session created by
                # begin_drag_preview().  Do not increment the generation on
                # every pointer motion.  A new generation would make the UI
                # discard the completed frames from the preceding position.
                if getattr(self, "drag_generation", None) is None:
                    self.seek_generation += 1
                    self.drag_generation = self.seek_generation
                generation = self.drag_generation
            else:
                # The release request is authoritative.  It replaces any
                # remaining fast drag work and resets the detector at the
                # exact final position.
                self.drag_generation = None
                self.seek_generation += 1
                generation = self.seek_generation
            if replace_pending and not fast_preview:
                self.seek_targets.clear()
                self._clear_output_queue()
            if not self.seek_targets or self.seek_targets[-1][0] != target:
                if len(self.seek_targets) >= self.max_seek_backlog:
                    self.seek_targets.popleft()
                self.seek_targets.append((target, generation, bool(replace_pending), bool(fast_preview)))
            return generation

    def begin_drag_preview(self) -> int:
        """Start a bounded, ordered seek session for one slider drag."""
        with self.seek_lock:
            self.seek_generation += 1
            self.drag_generation = self.seek_generation
            self.seek_targets.clear()
            self._clear_output_queue()
            return self.drag_generation

    def _take_seek(self) -> tuple[int, int, bool, bool] | None:
        with self.seek_lock:
            return self.seek_targets.popleft() if self.seek_targets else None

    def _has_seek(self) -> bool:
        with self.seek_lock:
            return bool(self.seek_targets)

    def _seek_generation_is_current(self, generation: int) -> bool:
        with self.seek_lock:
            return int(generation) == int(self.seek_generation)

    def cancel_seeks(self) -> int:
        """Stop pending scrub work and invalidate frames already in flight."""
        with self.seek_lock:
            self.seek_generation += 1
            self.drag_generation = None
            self.active_seek_generation = self.seek_generation
            self.seek_targets.clear()
            self._clear_output_queue()
            return self.seek_generation

    def _detector_task(self, frame: np.ndarray, config: ProcessingConfig, state: dict[str, object]) -> dict[str, object]:
        """Run one forced detector refresh on a private processor state."""
        if self.detector_processor is None:
            self.detector_processor = MosaicProcessor()
        detector = self.detector_processor
        detector.import_tracking_state(state)
        detector_config = dataclass_replace(config, detection_interval=1)
        detector.process(frame, detector_config)
        return detector.export_tracking_state()

    def _schedule_detector_refresh(self, frame: np.ndarray, config: ProcessingConfig) -> None:
        if self.detector_future is not None and not self.detector_future.done():
            return
        state = self.processor.export_tracking_state()
        # The task owns its frame copy because the decoder reuses its memory
        # on the next read.
        self.detector_future = self.detector_executor.submit(
            self._detector_task, frame.copy(), config, state
        )
        self.detector_refresh_in_flight = True

    def _adopt_detector_refresh(self) -> None:
        future = self.detector_future
        if future is None or not future.done():
            return
        self.detector_future = None
        self.detector_refresh_in_flight = False
        try:
            state = future.result()
        except Exception:
            return
        # Keep the playback clock and the most recent gray frame owned by the
        # renderer. The detector snapshot may have been captured several
        # frames earlier, so optical flow will bridge it from the current
        # render frame on the next iteration.
        self.processor.import_tracking_state(state, preserve_clock=True)

    def _shutdown_detector(self) -> None:
        try:
            self.detector_executor.shutdown(wait=False, cancel_futures=True)
        except TypeError:
            self.detector_executor.shutdown(wait=False)

    def _put_latest(self, packet: PreviewPacket) -> None:
        if packet.is_seek and packet.generation:
            # A pause or authoritative release increments ``seek_generation``.
            # An in-flight decoder pass keeps its original generation, so it
            # cannot repaint the canvas after that cancellation wins the race.
            with self.seek_lock:
                if packet.generation != self.seek_generation:
                    return
        # Keep slider frames in order. Replacing them with the newest packet
        # makes a fast drag appear to jump straight to its final frame.
        if packet.is_seek:
            # Seek packets are ordered, but they must not block the decoder
            # behind a stale UI queue.  Drop the oldest displayed packet when
            # the queue is full and retry immediately.  The seek request FIFO
            # above remains bounded, so this preserves a short visible path
            # without accumulating an unbounded lag.
            while not self.stop_event.is_set():
                try:
                    self.output_queue.put_nowait(packet)
                    return
                except queue.Full:
                    try:
                        self.output_queue.get_nowait()
                    except queue.Empty:
                        pass
            return
        try:
            self.output_queue.put_nowait(packet)
        except queue.Full:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.output_queue.put_nowait(packet)
            except queue.Full:
                pass

    def run(self) -> None:
        capture = cv2.VideoCapture(self.path)
        if not capture.isOpened():
            self._put_latest(
                PreviewPacket(
                    np.empty((0, 0, 3), dtype=np.uint8),
                    -1,
                    generation=self.active_seek_generation,
                )
            )
            return
        fps = max(1.0, float(capture.get(cv2.CAP_PROP_FPS) or 25.0))
        total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        next_frame = 0
        anchor_frame = 0
        anchor_time = time.monotonic()
        last_speed: float | None = None
        clock_needs_reanchor = True
        was_paused = False
        try:
            while not self.stop_event.is_set():
                self._adopt_detector_refresh()
                seek_request = self._take_seek()
                did_seek = seek_request is not None
                seek_generation = self.active_seek_generation
                seek_forced_detector = False
                coalesce_current_seek = False
                fast_seek_preview = False
                if seek_request is not None:
                    seek_target, seek_generation, coalesce_current_seek, fast_seek_preview = seek_request
                    self.active_seek_generation = seek_generation
                    target = max(0, int(seek_target))
                    # During a drag, neighbouring forward positions can be
                    # reached by advancing the existing optical-flow tracks.
                    # This avoids a cold SCRFD/YuNet pass for every slider
                    # callback while retaining a detector refresh for large or
                    # backward jumps.
                    forward_delta = target - next_frame
                    can_track_seek = (
                        fast_seek_preview
                        and forward_delta >= 0
                        and forward_delta <= 45
                        and bool(self.processor._face_boxes)
                    )
                    if can_track_seek:
                        track_config = self.config_getter()
                        for _ in range(forward_delta):
                            ok, bridge_frame = capture.read()
                            if not ok:
                                break
                            self.processor.render_tracked(bridge_frame, track_config)
                        next_frame = target
                    else:
                        next_frame = target
                        capture.set(cv2.CAP_PROP_POS_FRAMES, next_frame)
                        if not fast_seek_preview:
                            self.processor.reset()
                            seek_forced_detector = True
                    anchor_frame = next_frame
                    anchor_time = time.monotonic()
                    last_speed = None
                    clock_needs_reanchor = True

                # A pause must stop the playback clock. Resetting the anchor on
                # resume prevents a long pause from turning into a large jump.
                if self.pause_event.is_set() and not did_seek:
                    was_paused = True
                    self.stop_event.wait(0.05)
                    continue
                if was_paused and not did_seek:
                    anchor_frame = next_frame
                    anchor_time = time.monotonic()
                    last_speed = None
                    clock_needs_reanchor = True
                    was_paused = False

                # A newer slider request arrived while the previous frame was
                # being decoded.  Do not spend another detector pass on an
                # obsolete playback frame.  The next loop handles the newest
                # target immediately.
                if not did_seek and self._has_seek():
                    continue

                if total_frames and next_frame >= total_frames:
                    self._put_latest(
                        PreviewPacket(
                            np.empty((0, 0, 3), dtype=np.uint8),
                            -2,
                            generation=self.active_seek_generation,
                        )
                    )
                    break

                speed = max(0.25, min(3.0, float(self.speed_getter())))
                now = time.monotonic()
                if not did_seek:
                    if last_speed is None or abs(speed - last_speed) > 1e-6:
                        # Changing speed re-anchors at the next source frame so
                        # the first frame after a speed change is immediate.
                        anchor_frame = next_frame
                        anchor_time = now
                        last_speed = speed
                        clock_needs_reanchor = True
                    # Pace every speed from the source clock. At 1x a worker
                    # that can keep up emits every source frame. If inference
                    # is slower than the deadline, the clock skips only the
                    # frames that are already late instead of slowing 2x/3x
                    # playback down to detector speed.
                target_frame = playback_frame_index(
                    anchor_frame, now - anchor_time, fps, speed
                )
                # Pace the next source frame from the stable wall clock.  The
                # old ``target_frame < next_frame`` check treated equality as
                # immediately due, so the worker could run through a whole
                # clip as fast as decoding allowed.  Equality still means the
                # frame may be in the future, for example frame 1 is due one
                # 60th of a second after frame 0 at 2x on a 30 FPS source.
                due = playback_frame_due_seconds(anchor_frame, next_frame, fps, speed)
                wait_time = anchor_time + due - now
                if wait_time > 0:
                    self.stop_event.wait(min(wait_time, 0.05))
                    continue
                if target_frame > next_frame:
                    skip_count = target_frame - next_frame
                    # Small skips are cheaper and more accurate as grabs.
                    # Larger skips use the decoder's random seek path.
                    if skip_count <= 8:
                        for _ in range(skip_count):
                            if not capture.grab():
                                break
                    else:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    next_frame = target_frame

                ok, frame = capture.read()
                if not ok:
                    self._put_latest(PreviewPacket(np.empty((0, 0, 3), dtype=np.uint8), -2, generation=self.active_seek_generation))
                    break
                output_index = next_frame
                config = self.config_getter()
                cache_key = (
                    int(output_index), config.mode.value, int(config.block_size),
                    int(config.detection_interval), bool(config.high_recall),
                )
                # Fast drag frames use the current track snapshot and must
                # never replace a later authoritative release result in the
                # cache.
                output = self.frame_cache.get(cache_key) if did_seek and not fast_seek_preview else None
                if output is None:
                    interval = max(1, int(config.detection_interval))
                    needs_detector = preview_needs_detector(
                        self.processor._frame_index,
                        interval,
                        speed,
                        bool(self.processor._face_boxes),
                        seek_forced_detector,
                    )
                    if did_seek and fast_seek_preview and self.processor._face_boxes:
                        # Drag callbacks must never wait for a DNN pass. Draw
                        # the last validated tracks on the requested decoded
                        # frame immediately. Release performs a full correction.
                        output = self.processor.render_tracked(
                            frame, config, update_flow=False
                        )
                    elif did_seek and fast_seek_preview and not self.processor._face_boxes:
                        # Before the first detection result, one synchronous
                        # pass is needed to establish a valid privacy track.
                        output = self.processor.process(frame, config)
                    elif did_seek and seek_forced_detector:
                        output = self.processor.process(frame, config)
                    elif needs_detector and not self.detector_refresh_in_flight:
                        # Detector refreshes run in the background. The render
                        # loop continues with optical flow while it completes.
                        self._schedule_detector_refresh(frame, config)
                        output = self.processor.render_tracked(
                            frame, config, update_flow=True
                        )
                    else:
                        # Every decoded source frame is rendered. Optical flow
                        # is cheap enough to update each frame at 1x and on a
                        # small stride at faster speeds.
                        flow_stride = 1 if speed <= 1.0 else (2 if speed <= 2.0 else 3)
                        update_flow = self.processor._frame_index % flow_stride == 0
                        output = self.processor.render_tracked(
                            frame,
                            config,
                            update_flow=update_flow,
                        )
                    if did_seek and not fast_seek_preview:
                        self.frame_cache.put(cache_key, output)
                # If another seek arrived while this frame was processed,
                # suppress the obsolete packet and jump straight to it.
                if coalesce_current_seek and self._has_seek():
                    continue
                # The user may have pressed Space or released the slider while
                # this frame was being processed.  The packet carries the
                # generation captured when its seek started, so discard it
                # rather than letting a stale frame appear after pause.
                if did_seek and not self._seek_generation_is_current(seek_generation):
                    continue
                if not did_seek and self.pause_event.is_set():
                    continue
                self._put_latest(
                    PreviewPacket(
                        output,
                        output_index,
                        is_seek=did_seek,
                        generation=seek_generation if did_seek else self.active_seek_generation,
                    )
                )
                next_frame = output_index + 1
                if clock_needs_reanchor:
                    # Detector inference and random decoder seeks can take
                    # longer than one source frame interval on CPU.  Start the
                    # wall-clock measurement after the frame is actually
                    # available, otherwise the next iteration immediately
                    # skips a large block of frames at 2x or 3x.
                    # The frame just painted is the clock origin.  Keeping
                    # ``output_index`` here leaves one source-frame interval
                    # before the following frame instead of making it due at
                    # once when ``next_frame`` is incremented below.
                    anchor_frame = output_index
                    anchor_time = time.monotonic()
                    last_speed = speed
                    clock_needs_reanchor = False
        finally:
            capture.release()
            self._shutdown_detector()


class ExportWorker(threading.Thread):
    def __init__(
        self,
        source_path: str,
        output_path: str,
        output_queue: queue.Queue,
        stop_event: threading.Event,
        config: ProcessingConfig,
        max_frames: int = 0,
        audio_source_path: str | None = None,
    ):
        super().__init__(daemon=True)
        self.source_path = source_path
        self.audio_source_path = audio_source_path or source_path
        self.output_path = output_path
        self.output_queue = output_queue
        self.stop_event = stop_event
        self.config = config
        self.max_frames = max(0, int(max_frames))
        self.processor = MosaicProcessor()

    def _progress(self, value: ExportProgress) -> None:
        try:
            self.output_queue.put_nowait(value)
        except queue.Full:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.output_queue.put_nowait(value)
            except queue.Full:
                pass

    @staticmethod
    def _codec_candidates(output_path: str) -> tuple[str, ...]:
        """Return codecs in a practical order for the requested container."""
        suffix = Path(output_path).suffix.lower()
        if suffix == ".avi":
            return ("XVID", "MJPG")
        if suffix == ".mkv":
            return ("mp4v", "XVID", "MJPG")
        return ("mp4v", "avc1")

    @classmethod
    def _open_writer(cls, output_path: str, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter | None, str]:
        for codec in cls._codec_candidates(output_path):
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*codec), fps, size)
            if writer.isOpened():
                return writer, codec
            writer.release()
        return None, ""

    @staticmethod
    def _ffmpeg_path() -> str | None:
        """Find the bundled ffmpeg first, then a system installation."""
        candidates: list[Path] = []
        if getattr(sys, "frozen", False):
            candidates.append(Path(sys.executable).with_name("ffmpeg.exe"))
        candidates.append(Path(__file__).with_name("ffmpeg.exe"))
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        return shutil.which("ffmpeg")

    @classmethod
    def _mux_audio(cls, video_path: str, source_path: str, output_path: str, fps: float, frame_count: int) -> str:
        """Mux the source audio into the processed video.

        The OpenCV writer intentionally handles only video frames.  ffmpeg is
        used after the frame pass so the original audio clock is retained. AVI
        video is re-encoded at a fixed frame rate because some AVI muxers
        duplicate frames when an OpenCV MP4V stream is copied directly. MP4
        and MKV keep the processed video stream. If a source audio codec cannot
        be copied, the retry below transcodes to AAC.
        """
        ffmpeg = cls._ffmpeg_path()
        if not ffmpeg:
            return "未找到 ffmpeg，无法保留原音频。请安装 ffmpeg 后重试。"
        output = Path(output_path)
        muxed = output.with_name(f"{output.stem}.muxing{output.suffix}")
        muxed.unlink(missing_ok=True)
        suffix = output.suffix.lower()
        # AAC is accepted by the Windows ffmpeg AVI muxer and keeps the
        # original samples intact.  If a source codec cannot be copied, the
        # retry below transcodes to AAC for all three containers.
        audio_args = ["-c:a", "copy"]
        video_args = ["-c:v", "mpeg4", "-q:v", "3", "-r", f"{fps:.6f}"] if suffix == ".avi" else ["-c:v", "copy"]
        duration = max(0.001, float(frame_count) / max(1.0, float(fps)))
        command = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", video_path, "-i", source_path,
            "-map", "0:v:0", "-map", "1:a:0?", "-t", f"{duration:.6f}",
            *video_args, *audio_args,
        ]
        if suffix == ".mp4":
            command.extend(["-movflags", "+faststart"])
        command.append(str(muxed))

        def run_mux(args: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(args, capture_output=True, text=True, timeout=3600, check=False)

        try:
            result = run_mux(command)
            if result.returncode != 0:
                fallback = command.copy()
                audio_index = fallback.index("-c:a")
                fallback[audio_index:audio_index + 2] = ["-c:a", "aac", "-b:a", "192k"]
                result = run_mux(fallback)
            if result.returncode != 0:
                detail = (result.stderr or "ffmpeg 导出失败").strip().splitlines()[-1]
                return f"音频复用失败：{detail}"
            muxed.replace(output)
            return ""
        except (OSError, subprocess.SubprocessError) as exc:
            return f"音频复用失败：{exc}"
        finally:
            muxed.unlink(missing_ok=True)

    def run(self) -> None:
        capture = cv2.VideoCapture(self.source_path)
        if not capture.isOpened():
            self._progress(ExportProgress(0, 0, error="无法打开源视频"))
            return
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        source_total = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        total = min(source_total, self.max_frames) if self.max_frames else source_total
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Prefer broadly supported OpenCV codecs and fall back when a local
        # build lacks the first choice. The container is selected from the
        # user-chosen extension, so MP4, AVI and MKV remain predictable.
        output = Path(self.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor, temporary_video_name = tempfile.mkstemp(
            prefix=f".{output.stem}.", suffix=output.suffix, dir=str(output.parent)
        )
        os.close(file_descriptor)
        temporary_video = Path(temporary_video_name)
        writer, codec = self._open_writer(str(temporary_video), fps, (width, height))
        if writer is None:
            capture.release()
            temporary_video.unlink(missing_ok=True)
            self._progress(ExportProgress(0, total, error="无法创建输出视频，请更换保存路径或扩展名"))
            return
        written = 0
        read_frames = 0
        pending_frame = None
        last_written_frame = None
        try:
            while not self.stop_event.is_set() and (not total or read_frames < total):
                ok, frame = capture.read()
                if not ok:
                    break
                read_frames += 1
                processed_frame = self.processor.process(frame, self.config)
                # Keep one processed frame pending so a terminal all-black
                # source frame can be replaced by the previous visible frame.
                # This avoids an accidental black tail in the exported file
                # while preserving the exact source frame count and duration.
                if pending_frame is not None:
                    writer.write(pending_frame)
                    last_written_frame = pending_frame
                    written += 1
                    if written == 1 or written % 5 == 0:
                        self._progress(ExportProgress(written, total))
                pending_frame = processed_frame
            if pending_frame is not None and not self.stop_event.is_set():
                gray = cv2.cvtColor(pending_frame, cv2.COLOR_BGR2GRAY)
                is_terminal_black = float(gray.mean()) < 2.0 or float((gray < 2).mean()) > 0.995
                if is_terminal_black and last_written_frame is not None:
                    pending_frame = last_written_frame.copy()
                writer.write(pending_frame)
                written += 1
                if written == 1 or written % 5 == 0 or written == total:
                    self._progress(ExportProgress(written, total))
            # Finalize the container before ffmpeg reads the temporary video.
            writer.release()
            if self.stop_event.is_set():
                self._progress(ExportProgress(written, total, error="导出已取消"))
            elif written and written == total:
                mux_error = self._mux_audio(str(temporary_video), self.audio_source_path, self.output_path, fps, written)
                if mux_error:
                    self._progress(ExportProgress(written, total, error=mux_error))
                else:
                    self._progress(ExportProgress(written, total, done=True))
            else:
                self._progress(ExportProgress(written, total, error="源视频读取未完成，未生成带音频的导出文件"))
        except Exception as exc:  # surfaced in the UI instead of killing the thread silently
            self._progress(ExportProgress(written, total, error=str(exc)))
        finally:
            writer.release()
            capture.release()
            temporary_video.unlink(missing_ok=True)


class FaceMosaicStudio(tk.Tk):
    BG = "#0f172a"
    PANEL = "#17233b"
    PANEL_2 = "#1e2d4a"
    TEXT = "#e5eefc"
    MUTED = "#9db0cb"
    ACCENT = "#43d6a1"
    ACCENT_2 = "#62a8ff"

    def __init__(self) -> None:
        super().__init__()
        self.title("视频人脸隐私处理")
        self.geometry("1220x780")
        self.minsize(980, 650)
        self.configure(bg=self.BG)
        self.protocol("WM_DELETE_WINDOW", self._close)

        self.source_path = ""
        self.decode_path = ""
        self.video_size = (0, 0)
        self.total_frames = 0
        self.current_index = 0
        self.current_frame: np.ndarray | None = None
        self.frame_transform = (0.0, 0.0, 1.0)
        self.excluded_points: list[tuple[float, float]] = []
        self.image_ref: ImageTk.PhotoImage | None = None
        # Keep only a short presentation window. A large queue makes a fast
        # detector burst appear as a delayed, stuttering preview after a seek.
        self.preview_queue: queue.Queue[PreviewPacket] = queue.Queue(maxsize=8)
        self.export_queue: queue.Queue[ExportProgress] = queue.Queue(maxsize=4)
        self.draft_queue: queue.Queue[DraftProgress] = queue.Queue(maxsize=4)
        self.preview_stop = threading.Event()
        self.preview_pause = threading.Event()
        self.export_stop = threading.Event()
        self.draft_stop = threading.Event()
        self.preview_worker: PreviewWorker | None = None
        self.export_worker: ExportWorker | None = None
        self.draft_worker: DraftExportWorker | None = None
        self.preview_after_id = None
        self.export_after_id = None
        self.draft_after_id = None
        self.config_lock = threading.Lock()
        self.config_cache = ProcessingConfig()
        self.playback_speed = 1.0

        self.mode_var = tk.StringVar(value=EffectMode.FACE.value)
        self.block_var = tk.IntVar(value=16)
        # Detector inference is considerably slower than source decoding on a
        # CPU-only machine.  Fifteen-frame refreshes plus optical-flow
        # rendering keep a 30 fps preview close to real time while refreshing
        # boxes twice per second.  Users can lower this to 1 for a stricter
        # detector cadence when throughput is sufficient.
        self.interval_var = tk.IntVar(value=15)
        self.box_var = tk.BooleanVar(value=False)
        self.high_recall_var = tk.BooleanVar(value=True)
        self.speed_var = tk.StringVar(value="1x")
        self.speed_hint_var = tk.StringVar(value="目标 25 fps")
        # Native Tk combobox keyboard selection can update the bound variable
        # without consistently emitting <<ComboboxSelected>>. Keep the
        # playback speed and the visible target-fps hint synchronized for both
        # mouse and keyboard selection paths.
        self.speed_var.trace_add("write", lambda *_args: self._speed_changed())
        self.output_format_var = tk.StringVar(value="mp4")
        self.source_fps = 25.0
        self.timeline_var = tk.DoubleVar(value=0)
        self.timeline_dragging = False
        self.timeline_resume_after = False
        self.timeline_pause_override = False
        self.manual_pause = False
        self.timeline_target_index = 0
        self.latest_seek_generation = 0
        self.status_var = tk.StringVar(value="请选择一个视频开始")
        self.file_var = tk.StringVar(value="尚未导入视频")
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_text = tk.StringVar(value="")

        self._configure_styles()
        self._build_ui()
        self.bind_all("<space>", self._space_pressed)
        # ttk buttons handle Space in their class binding before bind_all.
        # Override that class binding so Space always controls preview pause
        # instead of activating whichever button currently has focus.
        self.bind_class("TButton", "<space>", self._space_pressed)
        self._sync_config()
        self.preview_after_id = self.after(10, self._drain_preview)
        self.export_after_id = self.after(100, self._drain_export)
        self.draft_after_id = self.after(100, self._drain_draft)

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=self.BG)
        style.configure("Panel.TFrame", background=self.PANEL)
        style.configure("TLabel", background=self.BG, foreground=self.TEXT, font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background=self.PANEL, foreground=self.TEXT, font=("Segoe UI", 10))
        style.configure("Muted.Panel.TLabel", background=self.PANEL, foreground=self.MUTED, font=("Segoe UI", 9))
        style.configure("Title.Panel.TLabel", background=self.PANEL, foreground=self.TEXT, font=("Segoe UI Semibold", 17))
        style.configure("Section.Panel.TLabel", background=self.PANEL, foreground=self.ACCENT, font=("Segoe UI Semibold", 10))
        style.configure("TButton", padding=(12, 8), font=("Segoe UI Semibold", 10))
        style.configure("Accent.TButton", background=self.ACCENT, foreground="#09251c")
        style.map("Accent.TButton", background=[("active", "#72e8ba")])
        style.configure("Secondary.TButton", background=self.PANEL_2, foreground=self.TEXT)
        style.configure("TRadiobutton", background=self.PANEL, foreground=self.TEXT, font=("Segoe UI", 10))
        style.map("TRadiobutton", background=[("active", self.PANEL)], foreground=[("active", self.ACCENT)])
        style.configure("TCheckbutton", background=self.PANEL, foreground=self.TEXT)
        style.map("TCheckbutton", background=[("active", self.PANEL)])
        style.configure("Horizontal.TScale", background=self.PANEL, troughcolor="#314563")
        style.configure("TProgressbar", background=self.ACCENT, troughcolor="#263957", bordercolor=self.PANEL)

    def _build_ui(self) -> None:
        root = ttk.Frame(self)
        root.pack(fill="both", expand=True, padx=18, pady=18)

        controls_shell = ttk.Frame(root, style="Panel.TFrame", width=320)
        controls_shell.pack(side="left", fill="y", padx=(0, 14))
        controls_shell.pack_propagate(False)
        sidebar_canvas = tk.Canvas(controls_shell, background=self.PANEL, highlightthickness=0, borderwidth=0)
        sidebar_scroll = ttk.Scrollbar(controls_shell, orient="vertical", command=sidebar_canvas.yview)
        sidebar_canvas.configure(yscrollcommand=sidebar_scroll.set)
        sidebar_scroll.pack(side="right", fill="y")
        actions = ttk.Frame(controls_shell, style="Panel.TFrame")
        actions.pack(side="bottom", fill="x", padx=8, pady=(4, 8))
        sidebar_canvas.pack(side="left", fill="both", expand=True)
        controls = ttk.Frame(sidebar_canvas, style="Panel.TFrame")
        sidebar_window = sidebar_canvas.create_window((0, 0), window=controls, anchor="nw")

        def update_sidebar_region(_event=None):
            sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all"))

        def resize_sidebar_content(event):
            sidebar_canvas.itemconfigure(sidebar_window, width=event.width)

        def scroll_sidebar(event):
            sidebar_canvas.yview_scroll(int(-event.delta / 120), "units")

        controls.bind("<Configure>", update_sidebar_region)
        sidebar_canvas.bind("<Configure>", resize_sidebar_content)
        sidebar_canvas.bind("<Enter>", lambda _event: sidebar_canvas.bind_all("<MouseWheel>", scroll_sidebar))
        sidebar_canvas.bind("<Leave>", lambda _event: sidebar_canvas.unbind_all("<MouseWheel>"))
        preview_side = ttk.Frame(root)
        preview_side.pack(side="right", fill="both", expand=True)

        ttk.Label(controls, text="视频人脸隐私处理", style="Title.Panel.TLabel").pack(anchor="w", padx=18, pady=(20, 2))
        ttk.Label(controls, text="本地处理，不上传视频", style="Muted.Panel.TLabel").pack(anchor="w", padx=18, pady=(0, 20))
        ttk.Button(controls, text="选择视频", command=self._open_video, style="Accent.TButton").pack(fill="x", padx=18)
        ttk.Label(controls, textvariable=self.file_var, style="Muted.Panel.TLabel", wraplength=250).pack(anchor="w", padx=18, pady=(8, 18))

        ttk.Label(controls, text="处理模式", style="Section.Panel.TLabel").pack(anchor="w", padx=18, pady=(0, 7))
        modes = (("eyes", "只遮眼睛 · 白色隐私条"), ("face", "整脸马赛克"), ("person", "整个人马赛克"))
        for value, label in modes:
            ttk.Radiobutton(controls, text=label, variable=self.mode_var, value=value, command=self._mode_changed).pack(anchor="w", padx=18, pady=4)
        ttk.Label(controls, text="单击右侧预览中的人脸，可切换跳过该目标。", style="Muted.Panel.TLabel", wraplength=250).pack(anchor="w", padx=18, pady=(4, 18))

        ttk.Label(controls, text="效果设置", style="Section.Panel.TLabel").pack(anchor="w", padx=18, pady=(0, 7))
        row = ttk.Frame(controls, style="Panel.TFrame")
        row.pack(fill="x", padx=18)
        ttk.Label(row, text="马赛克颗粒", style="Panel.TLabel").pack(side="left")
        self.block_value_label = ttk.Label(row, text="16 px", style="Panel.TLabel")
        self.block_value_label.pack(side="right")
        ttk.Scale(controls, from_=6, to=40, variable=self.block_var, command=self._block_changed).pack(fill="x", padx=18, pady=(4, 11))
        ttk.Label(controls, text="检测间隔（帧，跟踪补帧）", style="Panel.TLabel").pack(anchor="w", padx=18)
        interval = ttk.Spinbox(controls, from_=1, to=16, textvariable=self.interval_var, width=7)
        interval.pack(anchor="w", padx=18, pady=(4, 12))
        ttk.Checkbutton(controls, text="显示检测框（调试）", variable=self.box_var).pack(anchor="w", padx=18, pady=(0, 18))
        ttk.Checkbutton(
            controls,
            text="高覆盖检测（推荐，CPU 占用较高）",
            variable=self.high_recall_var,
            command=self._sync_config,
        ).pack(anchor="w", padx=18, pady=(0, 18))

        format_row = ttk.Frame(controls, style="Panel.TFrame")
        format_row.pack(fill="x", padx=18, pady=(0, 12))
        ttk.Label(format_row, text="导出格式", style="Panel.TLabel").pack(side="left")
        ttk.Combobox(
            format_row,
            textvariable=self.output_format_var,
            values=("mp4", "avi", "mkv"),
            state="readonly",
            width=7,
        ).pack(side="right")

        ttk.Separator(controls).pack(fill="x", padx=18, pady=(0, 18))
        ttk.Label(
            controls,
            text="草稿包包含独立遮挡块、原视频、处理预览、黑白遮罩和逐帧标注。导入剪辑软件后可单独删除、移动或缩放每个遮挡块。",
            style="Muted.Panel.TLabel",
            wraplength=250,
        ).pack(anchor="w", padx=18, pady=(4, 0))
        ttk.Label(controls, text="处理完全在本机进行，视频不会上传。", style="Muted.Panel.TLabel", wraplength=250).pack(anchor="w", padx=18, pady=(20, 0))

        self.play_button = ttk.Button(actions, text="▶  播放预览", command=self._toggle_play, style="Secondary.TButton")
        self.play_button.pack(fill="x", pady=2)
        self.export_button = ttk.Button(actions, text="⇩  导出处理后视频", command=self._export_video, style="Accent.TButton")
        self.export_button.pack(fill="x", pady=2)
        self.draft_button = ttk.Button(actions, text="▣  导出可编辑草稿", command=self._export_draft, style="Secondary.TButton")
        self.draft_button.pack(fill="x", pady=2)

        header = ttk.Frame(preview_side)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="实时预览", font=("Segoe UI Semibold", 15)).pack(side="left")
        self.status_label = ttk.Label(header, textvariable=self.status_var, foreground=self.MUTED)
        self.status_label.pack(side="right")

        self.canvas = tk.Canvas(preview_side, background="#08101f", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self._canvas_click)

        timeline = ttk.Frame(preview_side)
        timeline.pack(fill="x", pady=(8, 0))
        ttk.Label(timeline, text="播放位置（拖动实时预览）").pack(side="left")
        self.timeline_scale = ttk.Scale(timeline, from_=0, to=1, variable=self.timeline_var, command=self._timeline_changed)
        self.timeline_scale.pack(side="left", fill="x", expand=True, padx=(8, 8))
        self.timeline_scale.bind("<ButtonPress-1>", self._timeline_press)
        # Some Windows ttk themes emit the Scale ``command`` callback only
        # intermittently while the thumb is moving.  Feed the pointer motion
        # directly as well so the processed preview follows intermediate
        # positions instead of waiting for button release.  The seek worker
        # still coalesces requests and drops obsolete generations.
        self.timeline_scale.bind("<B1-Motion>", self._timeline_motion)
        self.timeline_scale.bind("<ButtonRelease-1>", self._timeline_release)
        self.timeline_text = ttk.Label(timeline, text="0 / 0 帧", width=15, anchor="e")
        self.timeline_text.pack(side="right")

        playback = ttk.Frame(preview_side)
        playback.pack(fill="x", pady=(10, 0))
        ttk.Label(playback, text="播放速度").pack(side="left")
        speed_box = ttk.Combobox(playback, textvariable=self.speed_var, values=("0.25x", "0.5x", "1x", "1.5x", "2x", "3x"), state="readonly", width=7)
        speed_box.pack(side="left", padx=(8, 0))
        speed_box.bind("<<ComboboxSelected>>", self._speed_changed)
        ttk.Label(playback, textvariable=self.speed_hint_var, foreground=self.MUTED).pack(side="left", padx=(8, 0))
        ttk.Label(playback, textvariable=self.progress_text, anchor="e").pack(side="right")

    def _block_changed(self, value: str) -> None:
        self.block_value_label.configure(text=f"{round(float(value))} px")
        self._sync_config()

    def _mode_changed(self) -> None:
        self.status_var.set("已切换处理模式")
        self._sync_config()
        # When playback is paused there is no next frame to trigger the new
        # mode. Reprocess the frame currently on screen so the radio buttons
        # have immediate, visible feedback.
        if self.preview_worker and self.preview_worker.is_alive() and self.current_index >= 0:
            self._request_preview_seek(self.current_index, replace_pending=True)

    def _read_config_from_ui(self) -> ProcessingConfig:
        try:
            interval = max(1, min(16, int(self.interval_var.get())))
        except (TypeError, ValueError, tk.TclError):
            interval = 2
        return ProcessingConfig(
            mode=EffectMode(self.mode_var.get()),
            block_size=max(6, min(40, int(self.block_var.get()))),
            detection_interval=interval,
            draw_boxes=bool(self.box_var.get()),
            high_recall=bool(self.high_recall_var.get()),
            excluded_points=tuple(self.excluded_points),
        )

    def _sync_config(self) -> None:
        """Copy Tk variables on the UI thread for safe worker access."""
        config = self._read_config_from_ui()
        with self.config_lock:
            self.config_cache = config

    def _worker_config(self) -> ProcessingConfig:
        # Tkinter variables must never be read from a background thread.
        with self.config_lock:
            return self.config_cache

    def _worker_speed(self) -> float:
        with self.config_lock:
            return self.playback_speed

    def _speed_changed(self, _event=None) -> None:
        try:
            value = float(self.speed_var.get().rstrip("x"))
        except (TypeError, ValueError):
            value = 1.0
        with self.config_lock:
            self.playback_speed = max(0.25, min(3.0, value))
        self.speed_hint_var.set(f"目标 {self.source_fps * self.playback_speed:.1f} fps")

    def _timeline_press(self, event=None) -> None:
        self.timeline_dragging = True
        self.timeline_pause_override = False
        self.timeline_resume_after = bool(
            self.preview_worker
            and self.preview_worker.is_alive()
            and not self.preview_pause.is_set()
            and not self.manual_pause
        )
        # Freeze normal playback while the pointer is moving. Each slider
        # update below still renders its requested frame immediately.
        self.preview_pause.set()
        if self.preview_worker and self.preview_worker.is_alive():
            # One generation covers the whole drag.  This clears the old
            # playback frame once, then preserves ordered drag frames.
            self.latest_seek_generation = self.preview_worker.begin_drag_preview()
        # ttk themes differ in whether a trough click updates the variable
        # before the instance binding runs. Set the position explicitly so a
        # single click always jumps to the corresponding frame.
        if self.total_frames and event is not None:
            width = max(1, self.timeline_scale.winfo_width())
            fraction = max(0.0, min(1.0, float(event.x) / width))
            self.timeline_var.set(fraction * max(1, self.total_frames - 1))
            self._timeline_changed(str(self.timeline_var.get()))
        self.status_var.set("拖动时间线，正在实时预览")

    def _timeline_motion(self, event=None) -> None:
        """Convert every pointer motion into an immediate preview seek."""
        if not self.timeline_dragging or not self.total_frames or event is None:
            return
        width = max(1, self.timeline_scale.winfo_width())
        fraction = max(0.0, min(1.0, float(event.x) / width))
        value = fraction * max(1, self.total_frames - 1)
        self.timeline_var.set(value)
        self._timeline_changed(str(value))

    def _timeline_changed(self, value: str) -> None:
        if not self.timeline_dragging or not self.total_frames:
            return
        frame_index = max(0, min(self.total_frames - 1, round(float(value))))
        self.timeline_target_index = frame_index
        self.timeline_text.configure(text=f"{frame_index + 1} / {self.total_frames} 帧")
        self.progress_var.set(100 * (frame_index + 1) / self.total_frames)
        self.progress_text.set(f"{frame_index + 1} / {self.total_frames} 帧")
        if self.timeline_pause_override:
            return
        if self.preview_worker and self.preview_worker.is_alive():
            # Keep a short FIFO of positions so the canvas follows the
            # pointer with visible intermediate frames.  The worker bounds
            # the FIFO and the drag generation prevents stale playback frames
            # from being painted over it.
            self._request_preview_seek(frame_index, replace_pending=False, fast_preview=True)

    def _timeline_release(self, _event=None) -> None:
        self.timeline_dragging = False
        if not self.total_frames:
            return
        frame_index = max(0, min(self.total_frames - 1, round(float(self.timeline_var.get()))))
        self.timeline_target_index = frame_index
        if self.preview_worker and self.preview_worker.is_alive():
            self._request_preview_seek(frame_index, replace_pending=True, fast_preview=False)
        else:
            self._start_preview()
            if self.preview_worker:
                self._request_preview_seek(frame_index, replace_pending=True, fast_preview=False)
        if self.timeline_resume_after and not self.timeline_pause_override and not self.manual_pause:
            self.preview_pause.clear()
            self.play_button.configure(text="Ⅱ  暂停预览")
        else:
            self.preview_pause.set()
            self.play_button.configure(text="▶  继续预览")
        self.status_var.set(f"跳转到第 {frame_index + 1} 帧")

    def _request_preview_seek(
        self,
        frame_index: int,
        *,
        replace_pending: bool = False,
        fast_preview: bool = False,
    ) -> None:
        if not self.preview_worker or not self.preview_worker.is_alive():
            return
        self.latest_seek_generation = self.preview_worker.request_seek(
            frame_index,
            replace_pending=replace_pending,
            fast_preview=fast_preview,
        )

    def _open_video(self) -> None:
        path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=(("视频文件", "*.mp4 *.avi *.mov *.mkv *.webm"), ("所有文件", "*.*")),
        )
        if not path:
            return
        self._stop_preview()
        decode_path, _used_proxy = prepare_video_for_opencv(path)
        capture = cv2.VideoCapture(decode_path)
        if not capture.isOpened():
            messagebox.showerror("导入失败", "无法读取该视频。请确认文件没有损坏，并安装了对应的系统编解码器。")
            return
        self.source_path = path
        self.decode_path = decode_path
        self.source_fps = max(1.0, float(capture.get(cv2.CAP_PROP_FPS) or 25.0))
        self.total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.video_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        capture.release()
        self.speed_hint_var.set(f"目标 {self.source_fps * self.playback_speed:.1f} fps")
        self.current_index = 0
        self.timeline_target_index = 0
        self.latest_seek_generation = 0
        self.manual_pause = False
        self.timeline_pause_override = False
        self.current_frame = None
        self.excluded_points.clear()
        self.file_var.set(Path(path).name)
        self.progress_var.set(0)
        self.progress_text.set("准备预览")
        self.timeline_var.set(0)
        self.timeline_scale.configure(to=max(1, self.total_frames - 1))
        self.timeline_text.configure(text=f"1 / {self.total_frames} 帧" if self.total_frames else "0 / 0 帧")
        self._start_preview()
        self.status_var.set("正在分析视频…")

    def _start_preview(self) -> None:
        if not self.source_path:
            return
        self.preview_stop.clear()
        self.preview_pause.clear()
        self.manual_pause = False
        self.timeline_pause_override = False
        while True:
            try:
                self.preview_queue.get_nowait()
            except queue.Empty:
                break
        self.latest_seek_generation = 0
        self.play_button.configure(text="Ⅱ  暂停预览")
        self._sync_config()
        self.preview_worker = PreviewWorker(
            self.decode_path or self.source_path,
            self.preview_queue,
            self.preview_stop,
            self.preview_pause,
            self._worker_config,
            self._worker_speed,
        )
        self.preview_worker.start()

    def _stop_preview(self) -> None:
        if self.preview_worker and self.preview_worker.is_alive():
            self.preview_stop.set()
            self.preview_worker.join(timeout=1.0)
        self.preview_worker = None
        while True:
            try:
                self.preview_queue.get_nowait()
            except queue.Empty:
                break

    def _toggle_play(self) -> None:
        if not self.source_path:
            return
        if self.timeline_dragging:
            self.timeline_pause_override = not self.timeline_pause_override
            if self.timeline_pause_override:
                self.manual_pause = True
                self.preview_pause.set()
                if self.preview_worker:
                    self.latest_seek_generation = self.preview_worker.cancel_seeks()
                self._clear_preview_queue()
                self.status_var.set("预览已暂停")
            else:
                self.manual_pause = False
                self.preview_pause.set()
                self.status_var.set("拖动时间线，正在实时预览")
                if self.preview_worker:
                    self.latest_seek_generation = self.preview_worker.begin_drag_preview()
                self._request_preview_seek(
                    self.timeline_target_index,
                    replace_pending=False,
                    fast_preview=True,
                )
            return
        if self.preview_worker is None or not self.preview_worker.is_alive():
            self._start_preview()
            return
        if self.preview_pause.is_set():
            self.manual_pause = False
            self.preview_pause.clear()
            self.play_button.configure(text="Ⅱ  暂停预览")
            self.status_var.set("正在预览")
        else:
            self.manual_pause = True
            self.preview_pause.set()
            self.latest_seek_generation = self.preview_worker.cancel_seeks()
            self._clear_preview_queue()
            self.play_button.configure(text="▶  继续预览")
            self.status_var.set("预览已暂停")

    def _space_pressed(self, _event=None) -> str:
        self._toggle_play()
        return "break"

    def _clear_preview_queue(self) -> None:
        while True:
            try:
                self.preview_queue.get_nowait()
            except queue.Empty:
                return

    def _drain_preview(self) -> None:
        self._sync_config()
        # Render at most one packet per UI tick. Draining the queue in one
        # callback collapsed a drag sequence into its final frame and also
        # made the apparent playback speed depend on queue depth.
        packet = None
        if self.timeline_pause_override or (self.manual_pause and self.preview_pause.is_set()):
            self._clear_preview_queue()
            self.preview_after_id = self.after(10, self._drain_preview)
            return
        while True:
            try:
                candidate = self.preview_queue.get_nowait()
            except queue.Empty:
                break
            # A packet rendered before the latest slider request is never
            # useful to the user. Drop it without spending a canvas redraw.
            if candidate.generation < self.latest_seek_generation:
                continue
            packet = candidate
            break
        if packet is not None:
            if packet.index == -1:
                self.status_var.set("视频打开失败")
            elif packet.index == -2:
                self.preview_pause.set()
                self.play_button.configure(text="▶  重新播放")
                self.status_var.set("预览结束")
            else:
                self.current_index = packet.index
                self.current_frame = packet.frame
                self._draw_preview(packet.frame)
                if self.total_frames:
                    if not self.timeline_dragging:
                        self.timeline_var.set(packet.index)
                    if not self.timeline_dragging:
                        self.timeline_text.configure(text=f"{packet.index + 1} / {self.total_frames} 帧")
                        self.progress_var.set(100 * (packet.index + 1) / self.total_frames)
                        self.progress_text.set(f"{packet.index + 1} / {self.total_frames} 帧")
                self.status_var.set("正在预览")
        self.preview_after_id = self.after(10, self._drain_preview)

    def _draw_preview(self, frame: np.ndarray) -> None:
        if frame is None or frame.size == 0:
            return
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        height, width = frame.shape[:2]
        scale = min(canvas_w / width, canvas_h / height)
        draw_w, draw_h = max(1, round(width * scale)), max(1, round(height * scale))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if (draw_w, draw_h) != (width, height):
            # OpenCV's resize is substantially cheaper than a PIL LANCZOS
            # pass for every preview frame.  Keeping this conversion small is
            # important when the worker is pacing 2x/3x playback on CPU.
            interpolation = cv2.INTER_AREA if draw_w < width or draw_h < height else cv2.INTER_LINEAR
            rgb = cv2.resize(rgb, (draw_w, draw_h), interpolation=interpolation)
        image = Image.fromarray(rgb)
        self.image_ref = ImageTk.PhotoImage(image)
        offset_x, offset_y = (canvas_w - draw_w) / 2, (canvas_h - draw_h) / 2
        self.frame_transform = (offset_x, offset_y, scale)
        self.canvas.delete("all")
        self.canvas.create_image(offset_x, offset_y, image=self.image_ref, anchor="nw")
        # Yellow anchors make skipped faces discoverable after a click.
        for px, py in self.excluded_points:
            cx, cy = offset_x + px * width * scale, offset_y + py * height * scale
            radius = max(8, round(min(width, height) * scale * 0.018))
            self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius, outline="#ffd166", width=2)

    def _canvas_click(self, event: tk.Event) -> None:
        if self.current_frame is None or self.current_frame.size == 0:
            return
        offset_x, offset_y, scale = self.frame_transform
        height, width = self.current_frame.shape[:2]
        px = (event.x - offset_x) / (width * scale)
        py = (event.y - offset_y) / (height * scale)
        if not (0 <= px <= 1 and 0 <= py <= 1):
            return
        for point in list(self.excluded_points):
            if abs(point[0] - px) < 0.13 and abs(point[1] - py) < 0.16:
                self.excluded_points.remove(point)
                self.status_var.set("已恢复该目标的处理")
                self._draw_preview(self.current_frame)
                return
        self.excluded_points.append((px, py))
        self.status_var.set("已跳过该目标（再次单击可恢复）")
        self._draw_preview(self.current_frame)

    def _export_video(self) -> None:
        if not self.source_path:
            messagebox.showinfo("还没有视频", "请先导入一个视频。")
            return
        if self.export_worker and self.export_worker.is_alive():
            return
        output = filedialog.asksaveasfilename(
            title="导出处理后视频",
            defaultextension=f".{self.output_format_var.get()}",
            filetypes=(("MP4 视频", "*.mp4"), ("AVI 视频", "*.avi"), ("MKV 视频", "*.mkv"), ("所有视频", "*.mp4 *.avi *.mkv")),
            initialfile=f"{Path(self.source_path).stem}_mosaic.{self.output_format_var.get()}",
        )
        if not output:
            return
        if Path(output).suffix.lower() not in {".mp4", ".avi", ".mkv"}:
            output = f"{output}.{self.output_format_var.get()}"
        self.export_stop.clear()
        self.progress_var.set(0)
        self.progress_text.set("导出准备中")
        self.export_button.configure(state="disabled")
        self.status_var.set("正在导出，请稍候…")
        self._sync_config()
        with self.config_lock:
            export_config = self.config_cache
        self.export_worker = ExportWorker(
            self.decode_path or self.source_path,
            output,
            self.export_queue,
            self.export_stop,
            export_config,
            audio_source_path=self.source_path,
        )
        self.export_worker.start()

    def _drain_export(self) -> None:
        progress = None
        while True:
            try:
                progress = self.export_queue.get_nowait()
            except queue.Empty:
                break
        if progress is not None:
            if progress.total:
                self.progress_var.set(min(100, 100 * progress.written / progress.total))
                self.progress_text.set(f"导出 {progress.written} / {progress.total} 帧")
            if progress.error:
                self.export_button.configure(state="normal")
                self.status_var.set(progress.error)
                if progress.error != "导出已取消":
                    messagebox.showerror("导出失败", progress.error)
            elif progress.done:
                self.export_button.configure(state="normal")
                self.progress_var.set(100)
                self.progress_text.set("导出完成")
                self.status_var.set("导出完成，文件已保存")
                messagebox.showinfo("导出完成", "处理后的视频已经保存。")
        self.export_after_id = self.after(100, self._drain_export)

    def _export_draft(self) -> None:
        if not self.source_path:
            messagebox.showinfo("还没有视频", "请先导入一个视频。")
            return
        if (self.export_worker and self.export_worker.is_alive()) or (self.draft_worker and self.draft_worker.is_alive()):
            return
        output = filedialog.asksaveasfilename(
            title="导出可编辑草稿包",
            defaultextension=".zip",
            filetypes=(("Face Mosaic 草稿包", "*.zip"), ("所有文件", "*.*")),
            initialfile=f"{Path(self.source_path).stem}_editable_draft.zip",
        )
        if not output:
            return
        if Path(output).suffix.lower() != ".zip":
            output = f"{output}.zip"
        self.draft_stop.clear()
        self.progress_var.set(0)
        self.progress_text.set("草稿准备中")
        self.export_button.configure(state="disabled")
        self.draft_button.configure(state="disabled")
        self.status_var.set("正在生成可编辑草稿，请稍候…")
        self._sync_config()
        with self.config_lock:
            draft_config = self.config_cache
        self.draft_worker = DraftExportWorker(
            self.decode_path or self.source_path,
            output,
            self.draft_queue,
            self.draft_stop,
            draft_config,
            source_media_path=self.source_path,
        )
        self.draft_worker.start()

    def _drain_draft(self) -> None:
        progress = None
        while True:
            try:
                progress = self.draft_queue.get_nowait()
            except queue.Empty:
                break
        if progress is not None:
            if progress.total:
                self.progress_var.set(min(100, 100 * progress.written / progress.total))
                self.progress_text.set(f"草稿 {progress.written} / {progress.total} 帧")
            if progress.error:
                self.export_button.configure(state="normal")
                self.draft_button.configure(state="normal")
                self.status_var.set(progress.error)
                if progress.error != "草稿导出已取消":
                    messagebox.showerror("草稿导出失败", progress.error)
            elif progress.done:
                self.export_button.configure(state="normal")
                self.draft_button.configure(state="normal")
                self.progress_var.set(100)
                self.progress_text.set("草稿导出完成")
                self.status_var.set("草稿包已保存，可继续编辑")
                messagebox.showinfo("草稿导出完成", "草稿包已保存。editable_overlays 目录中的每个遮挡块都可以在剪辑软件中单独删除、移动、缩放或调透明度。")
        self.draft_after_id = self.after(100, self._drain_draft)

    def _close(self) -> None:
        for after_id in (self.preview_after_id, self.export_after_id, self.draft_after_id):
            if after_id is not None:
                try:
                    self.after_cancel(after_id)
                except tk.TclError:
                    pass
        self.preview_after_id = self.export_after_id = self.draft_after_id = None
        self.preview_stop.set()
        self.export_stop.set()
        self.draft_stop.set()
        self._stop_preview()
        if self.export_worker and self.export_worker.is_alive():
            self.export_worker.join(timeout=1.0)
        if self.draft_worker and self.draft_worker.is_alive():
            self.draft_worker.join(timeout=1.0)
        self.destroy()


def _run_headless_command() -> int | None:
    """Run a small EXE-level smoke command without opening the Tk window.

    This is used by automated release checks and is also convenient on a
    machine where the desktop should remain untouched. The normal double
    click path still opens the full UI when no headless flag is supplied.
    """
    import argparse
    import json

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--headless-export", nargs=2, metavar=("INPUT", "OUTPUT"))
    parser.add_argument("--headless-draft", nargs=2, metavar=("INPUT", "OUTPUT"))
    parser.add_argument("--headless-preview")
    parser.add_argument("--seek-frames", default="0,30,60")
    parser.add_argument("--mode", choices=[mode.value for mode in EffectMode], default=EffectMode.FACE.value)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument(
        "--detection-interval",
        type=int,
        default=1,
        help="headless processing detection interval in source frames",
    )
    parser.add_argument("--report")
    args, _unknown = parser.parse_known_args()
    if not (args.headless_export or args.headless_draft or args.headless_preview):
        return None

    detection_interval = max(1, int(args.detection_interval))
    config = ProcessingConfig(
        mode=EffectMode(args.mode),
        detection_interval=detection_interval,
        high_recall=True,
    )
    result: dict[str, object] = {"mode": args.mode, "detection_interval": detection_interval}
    if args.headless_preview:
        decode_path, _used_proxy = prepare_video_for_opencv(args.headless_preview)
        packets: queue.Queue[PreviewPacket] = queue.Queue(maxsize=64)
        stop_event = threading.Event()
        pause_event = threading.Event()
        pause_event.set()
        worker = PreviewWorker(
            decode_path,
            packets,
            stop_event,
            pause_event,
            lambda: config,
            lambda: 1.0,
        )
        requested = []
        try:
            requested = [max(0, int(value.strip())) for value in args.seek_frames.split(",") if value.strip()]
            worker.start()
            received: list[int] = []
            # CPU-only SCRFD/YuNet inference can take several seconds on a
            # cold frame.  A short fixed timeout made the release smoke check
            # report a false seek failure on machines without a GPU.
            deadline = time.monotonic() + max(30.0, 10.0 * len(requested))
            # ``request_seek`` intentionally coalesces rapid slider updates in
            # the desktop UI.  The headless smoke command is different: it is
            # asking for a deterministic sequence, so wait for each packet
            # before submitting the next target.
            for frame_index in requested:
                if time.monotonic() >= deadline:
                    break
                worker.request_seek(frame_index)
                while time.monotonic() < deadline:
                    try:
                        packet = packets.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    if packet.index == frame_index:
                        received.append(int(packet.index))
                        break
            result.update({"requested_frames": requested, "received_frames": received, "drag_followed": received == requested})
        finally:
            stop_event.set()
            worker.join(timeout=5.0)
    else:
        input_path, output_path = args.headless_export or args.headless_draft
        decode_path, _used_proxy = prepare_video_for_opencv(input_path)
        progress_queue: queue.Queue = queue.Queue(maxsize=128)
        stop_event = threading.Event()
        if args.headless_export:
            worker = ExportWorker(
                decode_path,
                output_path,
                progress_queue,
                stop_event,
                config,
                max_frames=args.frames,
                audio_source_path=input_path,
            )
        else:
            worker = DraftExportWorker(
                decode_path,
                output_path,
                progress_queue,
                stop_event,
                config,
                max_frames=args.frames,
                source_media_path=input_path,
            )
        started = time.perf_counter()
        worker.start()
        worker.join(timeout=3600.0)
        updates = []
        while True:
            try:
                updates.append(progress_queue.get_nowait())
            except queue.Empty:
                break
        terminal = updates[-1].__dict__ if updates else {}
        result.update(
            {
                "input": input_path,
                "output": output_path,
                "worker_finished": not worker.is_alive(),
                "terminal": terminal,
                "exists": Path(output_path).exists(),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        )
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(payload + "\n", encoding="utf-8")
    # A PyInstaller windowed build sets stdout/stderr to ``None``.  The
    # headless path is still useful from that EXE, so never let the final
    # diagnostic print turn a successful export into a silent crash.  The
    # machine-readable report remains the authoritative result channel.
    if sys.stdout is not None:
        print(payload)
    if args.headless_preview:
        return 0 if result.get("drag_followed") else 1
    return 0 if result.get("worker_finished") and result.get("terminal", {}).get("done") and result.get("exists") else 1


if __name__ == "__main__":
    headless_result = _run_headless_command()
    if headless_result is None:
        FaceMosaicStudio().mainloop()
    else:
        raise SystemExit(headless_result)

