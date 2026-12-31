"""Sample full-duration exports against independent SCRFD/person references.

The reference detectors provide a repeatable regression proxy. They are not
manual ground truth, so the report explicitly separates proxy recall/precision
from a human annotation claim.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from annotate_real_video import ScrfdReference, _greedy_matches  # noqa: E402
from person_detector import MPPersonDet  # noqa: E402
from processor import EffectMode, MosaicProcessor, ProcessingConfig  # noqa: E402

SOURCES = {
    "double-arm": Path(r"D:\Temp\face_sources_ascii\double-arm.mp4"),
    "lap-display": Path(r"D:\Temp\face_sources_ascii\lap-display.mp4"),
    "lap-post": Path(r"D:\Temp\face_sources_ascii\lap-post.mp4"),
    "cleaning": Path(r"D:\Temp\face_sources_ascii\cleaning.mp4"),
}
SCRFD = ROOT / "models" / "scrfd_2.5g_bnkps.onnx"
PERSON = ROOT / "models" / "person_detection_mediapipe_2023mar_int8bq.onnx"


def person_boxes(detector: MPPersonDet, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    boxes: list[tuple[int, int, int, int]] = []
    for row in detector.infer(frame):
        x0, y0, x1, y1 = (int(round(float(v))) for v in row[:4])
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1 - x0, y1 - y0))
    return boxes


def sample_indices(total: int, count: int = 40) -> list[int]:
    if total <= 0:
        return []
    return sorted({int(round(v)) for v in np.linspace(0, total - 1, min(count, total))})


def audit_video(path: Path, mode: EffectMode, face_ref: ScrfdReference | None, person_ref: MPPersonDet | None) -> dict:
    capture = cv2.VideoCapture(str(path))
    total = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    indices = sample_indices(total)
    processor = MosaicProcessor()
    config = ProcessingConfig(mode=mode, detection_interval=1, high_recall=True)
    truth_count = predicted_count = matched_count = 0
    changed_pixels = outside_truth_pixels = 0
    frame_rows: list[dict] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            continue
        processor.reset()
        output = processor.process(frame, config)
        if mode is EffectMode.FACE:
            truth = face_ref.detect(frame) if face_ref else []
            predicted = list(processor._face_boxes)
        else:
            truth = person_boxes(person_ref, frame) if person_ref else []
            predicted = list(processor._person_boxes)
        matches = _greedy_matches(truth, predicted, threshold=0.30)
        truth_count += len(truth)
        predicted_count += len(predicted)
        matched_count += len(matches)
        delta = np.any(output != frame, axis=2)
        changed_pixels += int(delta.sum())
        truth_mask = np.zeros(delta.shape, dtype=bool)
        for x, y, w, h in truth:
            truth_mask[max(0, y) : min(frame.shape[0], y + h), max(0, x) : min(frame.shape[1], x + w)] = True
        outside_truth_pixels += int(np.logical_and(delta, ~truth_mask).sum())
        frame_rows.append({"frame": index, "truth": len(truth), "predicted": len(predicted), "matched": len(matches)})
    capture.release()
    return {
        "mode": mode.value,
        "video": str(path),
        "sampled_frames": len(frame_rows),
        "truth_boxes": truth_count,
        "predicted_boxes": predicted_count,
        "matched_boxes": matched_count,
        "recall_proxy": round(matched_count / truth_count, 4) if truth_count else 0.0,
        "precision_proxy": round(matched_count / predicted_count, 4) if predicted_count else 0.0,
        "changed_pixels": changed_pixels,
        "outside_reference_changed_pixels": outside_truth_pixels,
        "outside_reference_changed_ratio": round(outside_truth_pixels / changed_pixels, 6) if changed_pixels else 0.0,
        "frames": frame_rows,
    }


def main() -> int:
    face_ref = ScrfdReference(SCRFD)
    person_ref = MPPersonDet(str(PERSON), scoreThreshold=0.5)
    report = {
        "sample_policy": "40 evenly spaced frames across each complete source video",
        "reference_note": "SCRFD and MediaPipe person detector labels are independent regression proxies, not manual ground truth.",
        "modes": {},
    }
    for mode in (EffectMode.FACE, EffectMode.PERSON):
        rows = []
        for name, path in SOURCES.items():
            row = audit_video(path, mode, face_ref, person_ref)
            row["video_name"] = name
            rows.append(row)
        report["modes"][mode.value] = rows
    totals = {}
    for mode, rows in report["modes"].items():
        truth = sum(row["truth_boxes"] for row in rows)
        predicted = sum(row["predicted_boxes"] for row in rows)
        matched = sum(row["matched_boxes"] for row in rows)
        changed = sum(row["changed_pixels"] for row in rows)
        outside = sum(row["outside_reference_changed_pixels"] for row in rows)
        totals[mode] = {
            "truth_boxes": truth,
            "predicted_boxes": predicted,
            "matched_boxes": matched,
            "recall_proxy": round(matched / truth, 4) if truth else 0.0,
            "precision_proxy": round(matched / predicted, 4) if predicted else 0.0,
            "outside_reference_changed_ratio": round(outside / changed, 6) if changed else 0.0,
        }
    report["totals"] = totals
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
