"""Evaluate face, eye and person regions against reviewed JSON annotations."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    from ..processor import EffectMode, MosaicProcessor, ProcessingConfig, _iou
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from face_mosaic_studio.processor import EffectMode, MosaicProcessor, ProcessingConfig, _iou


def _region_box(region: dict) -> tuple[int, int, int, int] | None:
    if "box" in region:
        return tuple(int(v) for v in region["box"])
    points = region.get("points")
    if not points:
        return None
    xs = [int(point[0]) for point in points]
    ys = [int(point[1]) for point in points]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _match(predicted: list[tuple[int, int, int, int]], truth: list[tuple[int, int, int, int]], threshold: float = 0.30) -> tuple[int, float]:
    pairs = sorted(
        ((_iou(a, b), i, j) for i, a in enumerate(predicted) for j, b in enumerate(truth)),
        reverse=True,
    )
    used_pred: set[int] = set()
    used_truth: set[int] = set()
    overlap_sum = 0.0
    count = 0
    for overlap, i, j in pairs:
        if overlap < threshold or i in used_pred or j in used_truth:
            continue
        used_pred.add(i)
        used_truth.add(j)
        overlap_sum += overlap
        count += 1
    return count, overlap_sum


def _area(box: tuple[int, int, int, int]) -> int:
    return max(0, int(box[2])) * max(0, int(box[3]))


def _intersection_area(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> int:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[0] + first[2], second[0] + second[2])
    y1 = min(first[1] + first[3], second[1] + second[3])
    return max(0, x1 - x0) * max(0, y1 - y0)


def _coverage(truth: list[tuple[int, int, int, int]], predicted: list[tuple[int, int, int, int]]) -> list[float]:
    """Return per-target area coverage by the union of privacy regions."""
    values: list[float] = []
    for target in truth:
        target_area = max(1, _area(target))
        covered = sum(_intersection_area(target, region) for region in predicted)
        # Overlapping predictions must not inflate a coverage score above 1.
        covered = min(target_area, covered)
        values.append(covered / target_area)
    return values


def _is_ignored_prediction(box: tuple[int, int, int, int], ignore_regions: list[tuple[int, int, int, int]]) -> bool:
    if not ignore_regions:
        return False
    prediction_area = max(1, _area(box))
    return any(_intersection_area(box, region) / prediction_area >= 0.50 for region in ignore_regions)


def evaluate(annotation_path: Path) -> dict:
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    requested_modes = annotations.get("modes")
    modes = [EffectMode(value) for value in requested_modes] if requested_modes else list(EffectMode)
    totals = {
        mode.value: {
            "truth": 0,
            "predicted": 0,
            "ignored_predicted": 0,
            "matched": 0,
            "iou_sum": 0.0,
            "truth_area": 0,
            "coverage_sum": 0.0,
            "frames": 0,
        }
        for mode in modes
    }
    per_video: dict[str, dict] = {}
    evaluation_options = annotations.get("evaluation", {})
    sequential = bool(evaluation_options.get("sequential", False))
    detection_interval = max(1, int(evaluation_options.get("detection_interval", 1)))
    for name, video in annotations["videos"].items():
        selected = {int(item["frame"]): item for item in video["frames"]}
        last_selected = max(selected) if selected else -1
        row = {
            mode.value: {
                "truth": 0,
                "predicted": 0,
                "ignored_predicted": 0,
                "matched": 0,
                "iou_sum": 0.0,
                "truth_area": 0,
                "coverage_sum": 0.0,
            }
            for mode in modes
        }
        for mode in modes:
            capture = cv2.VideoCapture(video["path"])
            if not capture.isOpened():
                raise RuntimeError(f"cannot open {video['path']}")
            processor = MosaicProcessor()
            config = ProcessingConfig(mode=mode, detection_interval=detection_interval, high_recall=True)
            if sequential:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_iterator = ((frame_index, *capture.read()) for frame_index in range(last_selected + 1))
            else:
                frame_iterator = []
                for frame_index in sorted(selected):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, frame = capture.read()
                    frame_iterator.append((frame_index, ok, frame))
            for frame_index, ok, frame in frame_iterator:
                if not ok:
                    continue
                if sequential and frame_index not in selected:
                    processor.process(frame, config)
                    continue
                item = selected[frame_index]
                if not sequential:
                    processor.reset()
                processor.process(frame, config)
                predicted = [
                    box for region in processor.privacy_regions(frame.shape, config)
                    if (box := _region_box(region)) is not None
                ]
                truth_key = {EffectMode.FACE: "faces", EffectMode.EYES: "eyes", EffectMode.PERSON: "persons"}[mode]
                truth = [tuple(int(v) for v in entry["box"]) for entry in item[truth_key] if not entry.get("ignore", False)]
                ignore_regions = [
                    region_box for entry in item.get("ignore_regions", [])
                    if (region_box := _region_box(entry)) is not None
                ]
                ignored = [box for box in predicted if _is_ignored_prediction(box, ignore_regions)]
                evaluated_predicted = [box for box in predicted if box not in ignored]
                matched, iou_sum = _match(evaluated_predicted, truth)
                coverage_values = _coverage(truth, evaluated_predicted)
                values = (
                    ("truth", len(truth)),
                    ("predicted", len(evaluated_predicted)),
                    ("ignored_predicted", len(ignored)),
                    ("matched", matched),
                    ("iou_sum", iou_sum),
                    ("truth_area", sum(_area(box) for box in truth)),
                    ("coverage_sum", float(sum(coverage_values))),
                )
                for key, value in values:
                    row[mode.value][key] += value
                    totals[mode.value][key] += value
                row[mode.value]["frames"] = row[mode.value].get("frames", 0) + 1
                totals[mode.value]["frames"] += 1
            capture.release()
            del processor
            gc.collect()
        per_video[name] = row
    for values in totals.values():
        values["recall"] = values["matched"] / values["truth"] if values["truth"] else 0.0
        values["precision"] = values["matched"] / values["predicted"] if values["predicted"] else 0.0
        values["mean_iou"] = values["iou_sum"] / values["matched"] if values["matched"] else 0.0
        values["coverage"] = values["coverage_sum"] / values["truth"] if values["truth"] else 0.0
    for row in per_video.values():
        for values in row.values():
            values["recall"] = values["matched"] / values["truth"] if values["truth"] else 0.0
            values["precision"] = values["matched"] / values["predicted"] if values["predicted"] else 0.0
            values["mean_iou"] = values["iou_sum"] / values["matched"] if values["matched"] else 0.0
            values["coverage"] = values["coverage_sum"] / values["truth"] if values["truth"] else 0.0
    return {"annotation": str(annotation_path), "modes": [mode.value for mode in modes], "totals": totals, "per_video": per_video}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("annotation", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.annotation)
    output = args.output or args.annotation.with_name("manual-evaluation-v1.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


