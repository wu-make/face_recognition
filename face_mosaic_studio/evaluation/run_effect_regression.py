"""Regression test for the four bundled crowd videos.

The report measures detector agreement, privacy-region coverage, processing
latency, and live timeline seek latency for both face and eye modes.  SCRFD is
used as an independent reference detector.  Its labels are a regression proxy,
not hand-labelled ground truth.
"""

from __future__ import annotations

import json
import queue
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from annotate_real_video import ScrfdReference, _greedy_matches  # noqa: E402
from app import PreviewPacket, PreviewWorker  # noqa: E402
from processor import EffectMode, MosaicProcessor, ProcessingConfig, _expand_box  # noqa: E402


VIDEOS = [
    Path(".tmp/yolo-stream/videos/crosswalk_red_car.mp4"),
    Path(".tmp/yolo-stream/videos/pedestrians_summer_street.mp4"),
    Path(".tmp/yolo-stream/videos/street_person_in_red.mp4"),
    Path(".tmp/yolo-stream/videos/yoga_warrior_pose.mp4"),
]
MODEL = ROOT / "models" / "scrfd_2.5g_bnkps.onnx"
FRAMES_PER_VIDEO = 60


def _intersection(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    return max(0, right - left) * max(0, bottom - top)


def _coverage(reference: list[tuple[int, int, int, int]], predicted: list[tuple[int, int, int, int]], width: int, height: int) -> list[float]:
    expanded = [_expand_box(box, width, height, margin=0.30) for box in predicted]
    expanded = [box for box in expanded if box is not None]
    values: list[float] = []
    for box in reference:
        area = max(1, box[2] * box[3])
        values.append(min(1.0, sum(_intersection(box, candidate) for candidate in expanded) / area))
    return values


def _effect_metrics(video: Path, mode: EffectMode) -> dict[str, object]:
    capture = cv2.VideoCapture(str(video))
    reference = ScrfdReference(MODEL)
    processor = MosaicProcessor()
    config = ProcessingConfig(mode=mode, detection_interval=1, high_recall=True)
    latencies: list[float] = []
    coverage_values: list[float] = []
    outside_white = 0
    changed = 0
    outside_changed = 0
    total_ref = total_prod = matched = 0
    verified_ref_total = verified_matched = 0
    frames = 0
    while frames < FRAMES_PER_VIDEO:
        ok, frame = capture.read()
        if not ok:
            break
        refs = reference.detect(frame)
        # The raw SCRFD reference occasionally labels a vehicle panel as a
        # face. Keep those raw counts for transparency, and also calculate a
        # YuNet-confirmed subset that matches the production false-positive
        # guard used for large boxes.
        verification_boxes, _verification_landmarks, _verification_scores = processor._run_yunet(frame, 1280, 0.25)
        verified_refs = [
            box for box in refs
            if box[2] * box[3] < 4000
            or any(__import__("processor")._iou(box, candidate) >= 0.12 for candidate in verification_boxes)
        ]
        started = time.perf_counter()
        output = processor.process(frame, config)
        latencies.append((time.perf_counter() - started) * 1000.0)
        predicted = list(processor._face_boxes)
        pairs = _greedy_matches(refs, predicted)
        verified_pairs = _greedy_matches(verified_refs, predicted)
        total_ref += len(refs)
        total_prod += len(predicted)
        matched += len(pairs)
        verified_ref_total += len(verified_refs)
        verified_matched += len(verified_pairs)
        coverage_values.extend(_coverage(verified_refs, predicted, frame.shape[1], frame.shape[0]))
        delta = np.any(output != frame, axis=2)
        changed += int(delta.sum())
        ref_mask = np.zeros(delta.shape, dtype=bool)
        for x, y, w, h in verified_refs:
            ref_mask[max(0, y) : min(frame.shape[0], y + h), max(0, x) : min(frame.shape[1], x + w)] = True
        outside_changed += int(np.logical_and(delta, ~ref_mask).sum())
        if mode is EffectMode.EYES:
            white = np.all(output >= 245, axis=2) & np.any(frame < 235, axis=2)
            outside_white += int(np.logical_and(white, ~ref_mask).sum())
        frames += 1
    capture.release()
    mean_latency = float(np.mean(latencies)) if latencies else 0.0
    return {
        "mode": mode.value,
        "frames": frames,
        "reference_faces": total_ref,
        "production_faces": total_prod,
        "matched_faces": matched,
        "recall_proxy": round(matched / total_ref, 4) if total_ref else 0.0,
        "precision_proxy": round(matched / total_prod, 4) if total_prod else 0.0,
        "verified_reference_faces": verified_ref_total,
        "verified_matched_faces": verified_matched,
        "verified_recall_proxy": round(verified_matched / verified_ref_total, 4) if verified_ref_total else 0.0,
        "mean_coverage": round(float(np.mean(coverage_values)), 4) if coverage_values else 0.0,
        "p05_coverage": round(float(np.percentile(coverage_values, 5)), 4) if coverage_values else 0.0,
        "under_95_coverage_ratio": round(sum(value < 0.95 for value in coverage_values) / len(coverage_values), 4) if coverage_values else 0.0,
        "mean_latency_ms": round(mean_latency, 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "processing_fps": round(1000.0 / mean_latency, 2) if mean_latency else 0.0,
        "changed_pixels": changed,
        "outside_reference_changed_pixels": outside_changed,
        "outside_reference_changed_ratio": round(outside_changed / changed, 6) if changed else 0.0,
        "new_white_pixels_outside_reference": outside_white,
    }


def _drag_metrics(video: Path, mode: EffectMode) -> dict[str, object]:
    capture = cv2.VideoCapture(str(video))
    total = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    capture.release()
    output_queue: queue.Queue[PreviewPacket] = queue.Queue(maxsize=2)
    stop_event = __import__("threading").Event()
    pause_event = __import__("threading").Event()
    pause_event.set()
    config = ProcessingConfig(mode=mode, detection_interval=1, high_recall=True)
    worker = PreviewWorker(str(video), output_queue, stop_event, pause_event, lambda: config, lambda: 1.0)
    worker.start()
    targets = sorted({0, round(total * 0.25), round(total * 0.50), round(total * 0.75), round(total * 0.90)})
    timings: list[float] = []
    received: list[int] = []
    try:
        for target in targets:
            while True:
                try:
                    output_queue.get_nowait()
                except queue.Empty:
                    break
            started = time.perf_counter()
            worker.request_seek(target)
            deadline = started + 8.0
            packet = None
            while time.perf_counter() < deadline:
                try:
                    candidate = output_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if candidate.index == target:
                    packet = candidate
                    break
            if packet is None:
                raise RuntimeError(f"未在 8 秒内收到拖动帧 {target}")
            timings.append((time.perf_counter() - started) * 1000.0)
            received.append(packet.index)
    finally:
        stop_event.set()
        worker.join(timeout=10.0)
    return {
        "mode": mode.value,
        "seek_targets": targets,
        "received_targets": received,
        "mean_seek_latency_ms": round(float(np.mean(timings)), 2) if timings else 0.0,
        "p95_seek_latency_ms": round(float(np.percentile(timings, 95)), 2) if timings else 0.0,
        "seek_fps_equivalent": round(1000.0 / float(np.mean(timings)), 2) if timings else 0.0,
    }


def _continuous_drag_metrics(video: Path, mode: EffectMode) -> dict[str, object]:
    """Send a rapid slider path and verify that intermediate positions arrive.

    This reproduces the UI gesture more closely than isolated seeks.  The
    worker should render the path in order while the pointer moves, then the
    release operation can replace any remaining backlog with the final frame.
    """
    capture = cv2.VideoCapture(str(video))
    total = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    capture.release()
    output_queue: queue.Queue[PreviewPacket] = queue.Queue(maxsize=32)
    stop_event = __import__("threading").Event()
    pause_event = __import__("threading").Event()
    pause_event.set()
    config = ProcessingConfig(mode=mode, detection_interval=1, high_recall=True)
    worker = PreviewWorker(str(video), output_queue, stop_event, pause_event, lambda: config, lambda: 1.0)
    worker.start()
    ratios = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
    targets = [round((total - 1) * ratio) for ratio in ratios]
    observed: list[int] = []
    started = time.perf_counter()

    def drain() -> None:
        while True:
            try:
                packet = output_queue.get_nowait()
            except queue.Empty:
                return
            if packet.index >= 0:
                observed.append(packet.index)

    try:
        for target in targets:
            worker.request_seek(target)
            time.sleep(0.04)
            drain()
        deadline = time.perf_counter() + 20.0
        while time.perf_counter() < deadline:
            drain()
            if all(target in observed for target in targets):
                break
            time.sleep(0.05)
        drain()
    finally:
        stop_event.set()
        worker.join(timeout=10.0)
    received_targets = [target for target in targets if target in observed]
    target_order = [index for index in observed if index in set(targets)]
    return {
        "mode": mode.value,
        "drag_path_targets": targets,
        "drag_path_received": received_targets,
        "drag_path_follow_ratio": round(len(received_targets) / len(targets), 4),
        "drag_path_order_is_monotonic": all(a <= b for a, b in zip(target_order, target_order[1:])),
        "drag_path_final_received": bool(targets and targets[-1] in observed),
        "drag_path_elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def main() -> int:
    rows: list[dict[str, object]] = []
    for video in VIDEOS:
        if not video.exists():
            raise FileNotFoundError(video)
        print(f"testing {video.name}", flush=True)
        effects = [_effect_metrics(video, mode) for mode in (EffectMode.EYES, EffectMode.FACE)]
        drags = [_drag_metrics(video, mode) for mode in (EffectMode.EYES, EffectMode.FACE)]
        continuous = [_continuous_drag_metrics(video, mode) for mode in (EffectMode.EYES, EffectMode.FACE)]
        rows.append({"video": str(video), "effects": effects, "live_drag": drags, "continuous_drag": continuous})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    output = ROOT / "docs" / "multi-video-effect-regression.json"
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
