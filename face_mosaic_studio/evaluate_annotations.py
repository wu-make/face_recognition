"""Evaluate face and eye coverage on a frame-annotated video.

Annotation format

```json
{
  "video": "crowd.mp4",
  "frames": [
    {"frame": 0, "faces": [[x, y, w, h]], "eyes": [[x, y, w, h]]}
  ]
}
```

Coordinates are pixels in the original video. The evaluator uses greedy IoU
matching and reports recall, precision, mean IoU, face-area coverage and eye
mask coverage. It intentionally does not call those values a universal model
accuracy. They describe the supplied labelled clip only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

try:
    from .processor import EffectMode, MosaicProcessor, ProcessingConfig
except ImportError:
    from processor import EffectMode, MosaicProcessor, ProcessingConfig


def intersection_area(a: Sequence[int], b: Sequence[int]) -> int:
    ax, ay, aw, ah = (int(v) for v in a)
    bx, by, bw, bh = (int(v) for v in b)
    return max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))


def iou(a: Sequence[int], b: Sequence[int]) -> float:
    inter = intersection_area(a, b)
    union = int(a[2]) * int(a[3]) + int(b[2]) * int(b[3]) - inter
    return inter / union if union else 0.0


def expanded_privacy_box(box: Sequence[int], width: int, height: int, margin: float = 0.30) -> tuple[int, int, int, int]:
    """Mirror the face-mode safety margin used by ``MosaicProcessor``."""
    x, y, w, h = (int(v) for v in box)
    dx, dy = round(w * margin), round(h * margin)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(width, x + w + dx), min(height, y + h + dy)
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def greedy_match(ground_truth: Iterable[Sequence[int]], predictions: Iterable[Sequence[int]], threshold: float = 0.5):
    gt = [tuple(int(v) for v in box) for box in ground_truth]
    pred = [tuple(int(v) for v in box) for box in predictions]
    candidates = sorted(
        ((iou(a, b), gi, pi) for gi, a in enumerate(gt) for pi, b in enumerate(pred)),
        reverse=True,
    )
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[float, int, int]] = []
    for score, gi, pi in candidates:
        if score < threshold or gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matches.append((score, gi, pi))
    return matches, len(gt), len(pred)


def evaluate(video: Path, annotation_path: Path, mode: EffectMode, high_recall: bool) -> dict[str, object]:
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    frames = annotation.get("frames", [])
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频: {video}")
    processor = MosaicProcessor()
    total_gt = total_pred = matched = 0
    iou_scores: list[float] = []
    gt_area = covered_area = 0
    eye_pixels = eye_covered = 0
    for item in frames:
        frame_number = int(item["frame"])
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = capture.read()
        if not ok:
            continue
        processor.reset()
        output = processor.process(
            frame,
            ProcessingConfig(mode=mode, detection_interval=1, high_recall=high_recall),
        )
        faces = [tuple(int(v) for v in box) for box in item.get("faces", [])]
        predictions = list(processor._face_boxes)
        matches, gt_count, pred_count = greedy_match(faces, predictions)
        total_gt += gt_count
        total_pred += pred_count
        matched += len(matches)
        iou_scores.extend(score for score, _gi, _pi in matches)
        for gt_box in faces:
            area = int(gt_box[2]) * int(gt_box[3])
            gt_area += area
            if mode is EffectMode.FACE:
                coverage_predictions = [expanded_privacy_box(pred, frame.shape[1], frame.shape[0]) for pred in predictions]
            else:
                coverage_predictions = predictions
            covered_area += min(area, sum(intersection_area(gt_box, pred) for pred in coverage_predictions))
        if mode is EffectMode.EYES:
            for eye_box in item.get("eyes", []):
                x, y, w, h = (int(v) for v in eye_box)
                roi = output[max(0, y) : y + h, max(0, x) : x + w]
                if roi.size:
                    white = np.all(roi >= 235, axis=2)
                    eye_pixels += int(white.size)
                    eye_covered += int(white.sum())
    capture.release()
    return {
        "video": str(video),
        "annotation": str(annotation_path),
        "mode": mode.value,
        "annotated_frames": len(frames),
        "face_recall": round(matched / total_gt, 4) if total_gt else 0.0,
        "face_precision": round(matched / total_pred, 4) if total_pred else 0.0,
        "mean_matched_iou": round(sum(iou_scores) / len(iou_scores), 4) if iou_scores else 0.0,
        "face_area_coverage": round(min(1.0, covered_area / gt_area), 4) if gt_area else 0.0,
        "eye_white_pixel_coverage": round(eye_covered / eye_pixels, 4) if eye_pixels else None,
        "ground_truth_faces": total_gt,
        "predicted_faces": total_pred,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--mode", choices=[mode.value for mode in EffectMode], default=EffectMode.FACE.value)
    parser.add_argument("--no-high-recall", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.video, args.annotations, EffectMode(args.mode), not args.no_high_recall)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

