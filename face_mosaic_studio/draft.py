"""Editable draft export helpers for Face Mosaic Studio.

A draft package keeps the original media alongside a rendered preview, a
luminance mask, frame-level privacy regions and an FCPXML timeline.  Editors
can use the preview immediately, while an engineer can correct ``tracks.jsonl``
and rerender a new video with ``render_from_draft.py``.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np

try:
    from .processor import EffectMode, MosaicProcessor, ProcessingConfig, _clip_box
    from .media import prepare_video_for_opencv
except ImportError:
    from processor import EffectMode, MosaicProcessor, ProcessingConfig, _clip_box
    from media import prepare_video_for_opencv


@dataclass
class DraftProgress:
    written: int
    total: int
    done: bool = False
    error: str = ""
    output_path: str = ""


def _codec_candidates(output_path: str) -> tuple[str, ...]:
    suffix = Path(output_path).suffix.lower()
    if suffix == ".avi":
        return ("XVID", "MJPG")
    if suffix == ".mkv":
        return ("mp4v", "XVID", "MJPG")
    return ("mp4v", "avc1")


def _open_writer(output_path: str, fps: float, size: tuple[int, int]) -> cv2.VideoWriter | None:
    for codec in _codec_candidates(output_path):
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    return None


def _source_has_audio(source_path: str) -> bool:
    """Return whether ffprobe sees a real audio stream in the source."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", source_path],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def _media_duration_seconds(path: Path | str) -> float | None:
    """Read a media duration without making ffprobe a hard dependency."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        value = float(result.stdout.strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _mux_source_audio(source_path: str, video_only_path: Path, output_path: Path) -> bool:
    """Mux source audio while keeping the video-only duration authoritative.

    Draft previews can intentionally contain only a prefix of a source video.
    Muxing the complete source audio into such a prefix leaves a long silent or
    black tail in editors.  The audio is therefore trimmed to the actual video
    duration before muxing.  Full-length exports keep the same duration as the
    source and are handled by the same path.
    """
    if not _source_has_audio(source_path):
        if video_only_path != output_path:
            if output_path.exists():
                output_path.unlink()
            video_only_path.replace(output_path)
        return False
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if video_only_path != output_path:
            if output_path.exists():
                output_path.unlink()
            video_only_path.replace(output_path)
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    duration = _media_duration_seconds(video_only_path)
    duration_args = ["-t", f"{duration:.6f}"] if duration else []
    # The video-only stream remains the timing authority.  Re-encoding the
    # trimmed audio first removes an AAC priming tail from short previews.
    # A stream-copy fallback keeps the export usable on unusual codecs.
    commands = (
        [ffmpeg, "-y", "-v", "error", "-i", str(video_only_path), "-i", str(source_path), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", *( ["-af", f"atrim=duration={duration:.6f},asetpts=N/SR/TB"] if duration else [] ), "-shortest", *duration_args, str(output_path)],
        [ffmpeg, "-y", "-v", "error", "-i", str(video_only_path), "-i", str(source_path), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy", *duration_args, str(output_path)],
    )
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
            video_only_path.unlink(missing_ok=True)
            return True
        output_path.unlink(missing_ok=True)
    if video_only_path != output_path:
        video_only_path.replace(output_path)
    return False


def _pixelate(frame: np.ndarray, box: Sequence[int], block_size: int) -> None:
    height, width = frame.shape[:2]
    clipped = _clip_box(box, width, height)
    if clipped is None:
        return
    x, y, w, h = clipped
    region = frame[y : y + h, x : x + w]
    small_w = max(2, min(w, round(w / max(2, block_size))))
    small_h = max(2, min(h, round(h / max(2, block_size))))
    pixelated = cv2.resize(
        cv2.resize(region, (small_w, small_h), interpolation=cv2.INTER_AREA),
        (w, h),
        interpolation=cv2.INTER_NEAREST,
    )
    frame[y : y + h, x : x + w] = pixelated


def render_regions(frame: np.ndarray, regions: Iterable[dict], block_size: int = 16) -> np.ndarray:
    """Apply edited draft regions to one BGR frame."""
    output = frame.copy()
    for region in regions:
        kind = str(region.get("kind", "pixelate"))
        if kind == "white_bar":
            points = np.asarray(region.get("points", []), dtype=np.int32)
            if len(points) >= 3:
                cv2.fillConvexPoly(output, points, (255, 255, 255))
                cv2.polylines(output, [points], True, (220, 220, 220), 1, cv2.LINE_AA)
                continue
        box = region.get("box")
        if not box or len(box) != 4:
            continue
        if kind == "white_bar":
            clipped = _clip_box(box, output.shape[1], output.shape[0])
            if clipped is not None:
                x, y, w, h = clipped
                cv2.rectangle(output, (x, y), (x + w, y + h), (255, 255, 255), -1)
                cv2.rectangle(output, (x, y), (x + w, y + h), (220, 220, 220), 1)
        else:
            _pixelate(output, box, block_size)
    return output


def render_mask(frame_shape: Sequence[int], regions: Iterable[dict]) -> np.ndarray:
    """Create a white-on-black mask video frame for luma-key workflows."""
    height, width = int(frame_shape[0]), int(frame_shape[1])
    mask = np.zeros((height, width, 3), dtype=np.uint8)
    for region in regions:
        points = region.get("points")
        if points:
            polygon = np.asarray(points, dtype=np.int32)
            if len(polygon) >= 3:
                cv2.fillConvexPoly(mask, polygon, (255, 255, 255))
                continue
        box = region.get("box")
        if box and len(box) == 4:
            clipped = _clip_box(box, width, height)
            if clipped is not None:
                x, y, w, h = clipped
                mask[y : y + h, x : x + w] = 255
    return mask


def _alpha_overlay_frame(frame: np.ndarray, region: dict, block_size: int = 16) -> np.ndarray:
    """Build one transparent RGBA frame containing one editable region.

    The previous draft only exposed a single baked full-frame preview.  That is
    convenient for a quick review, but an editor cannot select one face and
    move, resize, or remove it.  Each overlay asset now contains exactly one
    region on a transparent canvas.  The region follows its tracked box frame
    by frame, while the clip itself remains independently editable in an NLE.
    """
    height, width = frame.shape[:2]
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    kind = str(region.get("kind", "pixelate"))
    points = region.get("points")
    if kind == "white_bar" and points:
        polygon = np.asarray(points, dtype=np.int32)
        if len(polygon) >= 3:
            cv2.fillConvexPoly(rgba[:, :, 0], polygon, 255)
            cv2.fillConvexPoly(rgba[:, :, 1], polygon, 255)
            cv2.fillConvexPoly(rgba[:, :, 2], polygon, 255)
            cv2.fillConvexPoly(rgba[:, :, 3], polygon, 255)
            return rgba
    box = region.get("box")
    if not box or len(box) != 4:
        return rgba
    clipped = _clip_box(box, width, height)
    if clipped is None:
        return rgba
    x, y, w, h = clipped
    if kind == "white_bar":
        rgba[y : y + h, x : x + w, :3] = 255
        rgba[y : y + h, x : x + w, 3] = 255
        return rgba
    source = frame[y : y + h, x : x + w]
    small_w = max(2, min(w, round(w / max(2, block_size))))
    small_h = max(2, min(h, round(h / max(2, block_size))))
    pixelated = cv2.resize(
        cv2.resize(source, (small_w, small_h), interpolation=cv2.INTER_AREA),
        (w, h),
        interpolation=cv2.INTER_NEAREST,
    )
    rgba[y : y + h, x : x + w, :3] = cv2.cvtColor(pixelated, cv2.COLOR_BGR2RGB)
    rgba[y : y + h, x : x + w, 3] = 255
    return rgba


def _region_points_bounds(region: dict, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Return a clipped pixel bounds for a tracked region."""
    points = region.get("points")
    if points:
        polygon = np.asarray(points, dtype=np.int32)
        if len(polygon) >= 3:
            x, y, w, h = cv2.boundingRect(polygon)
            return _clip_box((x, y, w, h), width, height)
    box = region.get("box")
    if box and len(box) == 4:
        return _clip_box(box, width, height)
    return None


def _editable_patch_bounds(
    records: dict[int, dict],
    size: tuple[int, int],
    margin: int = 8,
) -> tuple[int, int, int, int] | None:
    """Find one stable crop covering a target's full tracked path.

    The crop stays fixed for the whole clip. This gives Jianying a normal
    opaque video rectangle to hit-test while preserving exact source pixels
    everywhere outside the privacy effect.
    """
    width, height = size
    bounds: list[tuple[int, int, int, int]] = []
    for region in records.values():
        clipped = _region_points_bounds(region, width, height)
        if clipped is not None:
            bounds.append(clipped)
    if not bounds:
        return None
    x0 = max(0, min(x for x, _, _, _ in bounds) - max(0, int(margin)))
    y0 = max(0, min(y for _, y, _, _ in bounds) - max(0, int(margin)))
    x1 = min(width, max(x + w for x, y, w, h in bounds) + max(0, int(margin)))
    y1 = min(height, max(y + h for x, y, w, h in bounds) + max(0, int(margin)))
    # yuv420p requires even dimensions. Expand into the available source
    # canvas when possible so every patch uses the same H.264 path instead of
    # falling back to a second codec for odd-sized crops.
    if (x1 - x0) % 2:
        if x1 < width:
            x1 += 1
        elif x0 > 0:
            x0 -= 1
        else:
            x1 -= 1
    if (y1 - y0) % 2:
        if y1 < height:
            y1 += 1
        elif y0 > 0:
            y0 -= 1
        else:
            y1 -= 1
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0


def _shift_region(region: dict, dx: int, dy: int) -> dict:
    """Translate a region into an opaque patch's local coordinates."""
    shifted = dict(region)
    if region.get("box") and len(region["box"]) == 4:
        x, y, w, h = (int(value) for value in region["box"])
        shifted["box"] = [x - dx, y - dy, w, h]
    if region.get("points"):
        shifted["points"] = [[int(point[0]) - dx, int(point[1]) - dy] for point in region["points"]]
    return shifted


def _opaque_patch_frame(
    frame: np.ndarray,
    region: dict | None,
    crop: tuple[int, int, int, int],
    block_size: int = 16,
) -> np.ndarray:
    """Return source pixels for a crop with one privacy region applied."""
    x, y, width, height = crop
    patch = frame[y : y + height, x : x + width].copy()
    if region:
        patch = render_regions(patch, [_shift_region(region, x, y)], block_size)
    return patch


def _render_editable_patch(
    source_path: str,
    output_path: Path,
    records: dict[int, dict],
    frame_count: int,
    fps: float,
    crop: tuple[int, int, int, int],
    block_size: int,
) -> bool:
    """Render one opaque H.264-in-MOV source patch for a tracked target."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or frame_count <= 0:
        return False
    _, _, width, height = crop
    output_path.parent.mkdir(parents=True, exist_ok=True)
    codec_commands = (
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"],
        ["-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p"],
    )
    for codec_args in codec_commands:
        output_path.unlink(missing_ok=True)
        command = [
            ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
            *codec_args, str(output_path),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        capture = cv2.VideoCapture(source_path)
        if not capture.isOpened() or process.stdin is None:
            capture.release()
            if process.stdin is not None:
                process.stdin.close()
            if process.poll() is None:
                process.kill()
            process.wait()
            continue
        success = False
        try:
            for frame_index in range(frame_count):
                ok, frame = capture.read()
                if not ok:
                    break
                patch = _opaque_patch_frame(frame, records.get(frame_index), crop, block_size)
                process.stdin.write(patch.tobytes())
            process.stdin.close()
            process.stdin = None
            success = process.wait() == 0 and output_path.exists() and output_path.stat().st_size > 0
        except (BrokenPipeError, OSError):
            success = False
        finally:
            capture.release()
            if process.stdin is not None:
                process.stdin.close()
            if process.poll() is None:
                process.kill()
            process.wait()
        if success:
            return True
    return False


def _render_editable_overlay(
    source_path: str,
    output_path: Path,
    records: dict[int, dict],
    frame_count: int,
    fps: float,
    size: tuple[int, int],
    block_size: int,
) -> bool:
    """Render one transparent PNG-in-MOV overlay track.

    Jianying's Windows decoder keeps the alpha channel of PNG/RGBA MOV clips
    reliably. QuickTime Animation/ARGB clips can present transparent pixels as
    black, which makes an imported overlay look like a full black frame.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or frame_count <= 0:
        return False
    width, height = size
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "png",
        "-pix_fmt",
        "rgba",
        str(output_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    capture = cv2.VideoCapture(source_path)
    if not capture.isOpened() or process.stdin is None:
        capture.release()
        process.kill()
        process.wait()
        return False
    try:
        for frame_index in range(frame_count):
            ok, frame = capture.read()
            if not ok:
                return False
            rgba = _alpha_overlay_frame(frame, records.get(frame_index, {}), block_size)
            process.stdin.write(rgba.tobytes())
        process.stdin.close()
        process.stdin = None
        return process.wait() == 0 and output_path.exists() and output_path.stat().st_size > 0
    except (BrokenPipeError, OSError):
        return False
    finally:
        capture.release()
        if process.stdin is not None:
            process.stdin.close()
        if process.poll() is None:
            process.kill()
        process.wait()


def _write_editable_overlays(
    source_path: str,
    tracks_path: Path,
    output_dir: Path,
    frame_count: int,
    fps: float,
    size: tuple[int, int],
    block_size: int,
) -> list[dict]:
    """Create one independently editable opaque source patch per target.

    Transparent overlays look attractive on paper, but several Windows NLEs
    hit-test only the alpha canvas and therefore cannot select a moving face
    reliably. An opaque source patch has the same pixels as the original at
    its native position, with the privacy effect baked into the target. It is
    selectable as a normal video rectangle and remains independently editable.
    """
    by_id: dict[str, dict[int, dict]] = {}
    target_by_id: dict[str, str] = {}
    with tracks_path.open("r", encoding="utf-8") as tracks_file:
        for line in tracks_file:
            record = json.loads(line)
            frame_index = int(record.get("frame", 0))
            for region in record.get("regions", ()):
                region_id = str(region.get("id", f"region-{frame_index}"))
                by_id.setdefault(region_id, {})[frame_index] = region
                target_by_id.setdefault(region_id, str(region.get("target", "unknown")))
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for region_id in sorted(by_id):
        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in region_id)
        output_path = output_dir / f"{safe_id}.mov"
        crop = _editable_patch_bounds(by_id[region_id], size)
        if crop is None:
            continue
        written = _render_editable_patch(
            source_path,
            output_path,
            by_id[region_id],
            frame_count,
            fps,
            crop,
            block_size,
        )
        if not written:
            output_path.unlink(missing_ok=True)
            continue
        frames_present = sorted(by_id[region_id])
        manifest.append(
            {
                "id": region_id,
                "target": target_by_id.get(region_id, "unknown"),
                "file": f"media/editable_overlays/{output_path.name}",
                "frames": len(frames_present),
                "first_frame": frames_present[0],
                "last_frame": frames_present[-1],
                "format": "mov/h264/yuv420p",
                "alpha": "opaque source patch, no transparent pixels",
                "canvas_origin": [crop[0], crop[1]],
                "canvas_size": [crop[2], crop[3]],
                "editable": ["direct-drag clip", "delete clip", "move clip", "resize clip", "change opacity", "undo"],
            }
        )
    return manifest


def _config_payload(config: ProcessingConfig) -> dict:
    return {
        "mode": config.mode.value,
        "block_size": int(config.block_size),
        "detection_interval": int(config.detection_interval),
        "high_recall": bool(config.high_recall),
        "excluded_points": [list(point) for point in config.excluded_points],
    }


def _format_duration(seconds: float) -> str:
    return f"{max(0.001, float(seconds)):.6f}s"


def _build_fcpxml(
    original_name: str,
    width: int,
    height: int,
    fps: float,
    duration: float,
    overlay_assets: Sequence[str | dict] = (),
) -> str:
    frame_duration = f"1/{max(1, round(fps))}s"
    dur = _format_duration(duration)
    project_name = xml_escape(f"{Path(original_name).stem} 可编辑草稿")
    original_uri = xml_escape(f"file:///media/{Path(original_name).name}")
    normalized_overlays: list[dict] = []
    for item in overlay_assets:
        if isinstance(item, dict):
            file_name = str(item.get("file", ""))
            if "/" in file_name:
                file_name = file_name.rsplit("/", 1)[-1]
            canvas_size = item.get("canvas_size", [width, height])
            canvas_origin = item.get("canvas_origin", [0, 0])
            patch_width = max(1, int(canvas_size[0]))
            patch_height = max(1, int(canvas_size[1]))
            origin_x = int(canvas_origin[0])
            origin_y = int(canvas_origin[1])
            position_x = ((origin_x + patch_width / 2.0) - width / 2.0) * 100.0 / max(1, height)
            position_y = (height / 2.0 - (origin_y + patch_height / 2.0)) * 100.0 / max(1, height)
            normalized_overlays.append({
                "file": file_name,
                "format_id": f"overlayFormat{len(normalized_overlays) + 1}",
                "position": f"{position_x:.6f} {position_y:.6f}",
                "width": patch_width,
                "height": patch_height,
            })
        else:
            normalized_overlays.append({
                "file": str(item),
                "format_id": "r1",
                "position": "0 0",
                "width": width,
                "height": height,
            })
    overlay_formats = "\n".join(
        f'    <format id="{item["format_id"]}" name="Editable source patch" frameDuration="{frame_duration}" width="{item["width"]}" height="{item["height"]}" />'
        for item in normalized_overlays if item["format_id"] != "r1"
    )
    overlay_resources = "\n".join(
        f'    <asset id="overlay{index}" name="{xml_escape(Path(item["file"]).stem)}" src="file:///media/editable_overlays/{xml_escape(Path(item["file"]).name)}" start="0s" duration="{dur}" hasVideo="1" format="{item["format_id"]}" />'
        for index, item in enumerate(normalized_overlays, start=1)
    )
    overlay_clips = "\n".join(
        f'            <asset-clip name="{xml_escape(Path(item["file"]).stem)}" ref="overlay{index}" offset="0s" duration="{dur}" start="0s" lane="{index + 1}">'
        f'<adjust-transform position="{item["position"]}" scale="1 1" /></asset-clip>'
        for index, item in enumerate(normalized_overlays, start=1)
    )
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.9">
  <resources>
    <format id="r1" name="Face Mosaic Draft" frameDuration="{frame_duration}" width="{width}" height="{height}" />
    <asset id="r2" name="original" src="{original_uri}" start="0s" duration="{dur}" hasVideo="1" format="r1" />
    <asset id="r3" name="mosaic_preview" src="file:///media/mosaic_preview.mp4" start="0s" duration="{dur}" hasVideo="1" format="r1" />
{overlay_formats}
{overlay_resources}
  </resources>
  <library>
    <event name="Face Mosaic Draft">
      <project name="{project_name}">
        <sequence format="r1" duration="{dur}" tcStart="0s" tcFormat="NDF">
          <spine>
            <asset-clip name="Original video" ref="r2" offset="0s" duration="{dur}" start="0s" />
            <asset-clip name="Mosaic preview (toggle or relink)" ref="r3" offset="0s" duration="{dur}" start="0s" lane="1" enabled="0" />
{overlay_clips}
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
'''


class DraftExportWorker(threading.Thread):
    def __init__(
        self,
        source_path: str,
        output_path: str,
        output_queue: queue.Queue,
        stop_event: threading.Event,
        config: ProcessingConfig,
        max_frames: int = 0,
        source_media_path: str | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.source_path = str(source_path)
        self.source_media_path = str(source_media_path or source_path)
        self.output_path = str(output_path)
        self.output_queue = output_queue
        self.stop_event = stop_event
        self.config = config
        self.max_frames = max(0, int(max_frames))
        self.processor = MosaicProcessor()

    def _progress(self, value: DraftProgress) -> None:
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

    def run(self) -> None:
        capture = cv2.VideoCapture(self.source_path)
        if not capture.isOpened():
            self._progress(DraftProgress(0, 0, error="无法打开源视频"))
            return
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
        source_total = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        total = min(source_total, self.max_frames) if self.max_frames else source_total
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_path = Path(self.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_root = Path(tempfile.mkdtemp(prefix=".face_mosaic_draft_", dir=str(output_path.parent)))
        writer = None
        mask_writer = None
        written = 0
        try:
            media = temp_root / "media"
            media.mkdir(parents=True, exist_ok=True)
            suffix = Path(self.source_media_path).suffix.lower() or ".mp4"
            original_name = f"original{suffix}"
            shutil.copy2(self.source_media_path, media / original_name)
            preview_video_only = media / "mosaic_preview_video_only.mp4"
            writer = _open_writer(str(preview_video_only), fps, (width, height))
            mask_writer = _open_writer(str(media / "privacy_mask.mp4"), fps, (width, height))
            if writer is None or mask_writer is None:
                raise RuntimeError("无法创建草稿预览或遮罩视频")
            tracks_path = temp_root / "tracks.jsonl"
            with tracks_path.open("w", encoding="utf-8") as tracks_file:
                while not self.stop_event.is_set() and (not self.max_frames or written < self.max_frames):
                    ok, frame = capture.read()
                    if not ok:
                        break
                    processed = self.processor.process(frame, self.config)
                    regions = self.processor.privacy_regions(frame.shape, self.config)
                    writer.write(processed)
                    mask_writer.write(render_mask(frame.shape, regions))
                    tracks_file.write(json.dumps({
                        "frame": written,
                        "time": round(written / fps, 6),
                        "regions": regions,
                    }, ensure_ascii=False, separators=(",", ":")) + "\n")
                    written += 1
                    if written == 1 or written % 5 == 0:
                        self._progress(DraftProgress(written, total))
            # Finalize the MP4 headers before putting the files into the ZIP.
            # OpenCV writes the moov atom on release, so zipping while the
            # writers are still alive produces a package that cannot reopen.
            writer.release()
            writer = None
            mask_writer.release()
            mask_writer = None
            if self.stop_event.is_set():
                self._progress(DraftProgress(written, total, error="草稿导出已取消"))
                return
            preview_path = media / "mosaic_preview.mp4"
            audio_preserved = _mux_source_audio(self.source_media_path, preview_video_only, preview_path)
            duration = written / fps if fps else 0.0
            editable_overlay_manifest = _write_editable_overlays(
                self.source_path,
                tracks_path,
                media / "editable_overlays",
                written,
                fps,
                (width, height),
                self.config.block_size,
            )
            (temp_root / "editable_overlays.json").write_text(
                json.dumps(editable_overlay_manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            metadata = {
                "schema_version": 1,
                "kind": "face_mosaic_editable_draft",
                "source": {"filename": Path(self.source_media_path).name, "fps": fps, "width": width, "height": height, "frames": written, "duration": duration},
                "config": _config_payload(self.config),
                "assets": {"original": f"media/{original_name}", "mosaic_preview": "media/mosaic_preview.mp4", "privacy_mask": "media/privacy_mask.mp4", "editable_overlays": "media/editable_overlays", "overlay_manifest": "editable_overlays.json", "tracks": "tracks.jsonl", "fcpxml": "timeline.fcpxml"},
                "editing": {"region_coordinates": "source pixels, origin at top-left", "white_bar_kind": "white_bar", "pixelate_kind": "pixelate", "rerender_command": "python render_from_draft.py --draft draft.json --output corrected.mp4", "preview_audio_preserved": audio_preserved, "editable_overlay_format": "mov/h264/yuv420p_patch", "editable_overlay_mode": "opaque_source_patch", "editable_overlay_count": len(editable_overlay_manifest)},
            }
            (temp_root / "draft.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            (temp_root / "timeline.fcpxml").write_text(
                _build_fcpxml(original_name, width, height, fps, duration, editable_overlay_manifest),
                encoding="utf-8",
            )
            (temp_root / "README.txt").write_text(
                "Face Mosaic Studio 可编辑草稿包\n\n"
                "media/original.* 是原视频，media/mosaic_preview.mp4 是当前处理预览，media/privacy_mask.mp4 是黑底白色遮罩。\n"
                "media/editable_overlays/ 下的每个 MOV 是一个独立的 H.264 实心源画面补丁，只包含一个跟踪目标。补丁在原位置与原视频像素一致，目标区域替换为马赛克或白条，因此导入剪映后能被鼠标直接命中并单独移动、缩放、删除、调整透明度或撤销。\n"
                "editable_overlays.json 记录每个独立遮挡块对应的目标、帧范围、素材文件、canvas_origin 和 canvas_size。\n"
                "如果系统安装了 ffmpeg，预览视频和重新渲染的视频会复用原视频音频；原视频文件始终原样保留。\n"
                "tracks.jsonl 每行对应一帧，regions 可以直接修改、删除或新增。坐标单位是原视频像素。\n"
                "修改 tracks.jsonl 后，在草稿目录运行 python render_from_draft.py --draft draft.json --output corrected.mp4。\n"
                "timeline.fcpxml 可尝试导入支持 FCPXML 的剪辑软件。剪映等软件若不接受 FCPXML，可直接导入原视频、预览视频和遮罩视频继续剪辑。\n",
                encoding="utf-8",
            )
            if output_path.exists():
                output_path.unlink()
            with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for file in temp_root.rglob("*"):
                    if file.is_file():
                        archive.write(file, file.relative_to(temp_root).as_posix())
            self._progress(DraftProgress(written, total, done=True, output_path=str(output_path)))
        except Exception as exc:
            self._progress(DraftProgress(written, total, error=str(exc)))
        finally:
            if writer is not None:
                writer.release()
            if mask_writer is not None:
                mask_writer.release()
            capture.release()
            shutil.rmtree(temp_root, ignore_errors=True)


def render_from_draft(source_path: str, tracks_path: str, output_path: str, block_size: int = 16) -> int:
    """Render an edited tracks.jsonl file back to a video."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    output = Path(output_path)
    fd, temp_name = tempfile.mkstemp(prefix=".face_mosaic_render_", suffix=output.suffix or ".mp4", dir=str(output.parent))
    os.close(fd)
    video_only = Path(temp_name)
    decode_path, _used_proxy = prepare_video_for_opencv(source_path)
    capture = cv2.VideoCapture(str(decode_path))
    if not capture.isOpened():
        video_only.unlink(missing_ok=True)
        raise RuntimeError(f"无法打开源视频: {source_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    total = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = _open_writer(str(video_only), fps, (width, height))
    if writer is None:
        capture.release()
        video_only.unlink(missing_ok=True)
        raise RuntimeError(f"无法创建输出视频: {output_path}")
    written = 0
    try:
        with Path(tracks_path).open("r", encoding="utf-8") as tracks_file:
            for line in tracks_file:
                record = json.loads(line)
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(render_regions(frame, record.get("regions", ()), block_size))
                written += 1
    finally:
        writer.release()
        capture.release()
    _mux_source_audio(source_path, video_only, output)
    return written
