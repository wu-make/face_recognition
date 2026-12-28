"""Evaluate face, eye and person regions against reviewed JSON annotations."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import cv2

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


def evaluate(annotation_path: Path) -> dict:
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    requested_modes = annotations.get("modes")
    modes = [EffectMode(value) for value in requested_modes] if requested_modes else list(EffectMode)
    totals = {
        mode.value: {"truth": 0, "predicted": 0, "matched": 0, "iou_sum": 0.0, "frames": 0}
        for mode in modes
    }
    per_video: dict[str, dict] = {}
    for name, video in annotations["videos"].items():
        selected = {int(item["frame"]): item for item in video["frames"]}
        last_selected = max(selected) if selected else -1
        row = {mode.value: {"truth": 0, "predicted": 0, "matched": 0, "iou_sum": 0.0} for mode in modes}
        for mode in modes:
            capture = cv2.VideoCapture(video["path"])
            if not capture.isOpened():
                raise RuntimeError(f"cannot open {video['path']}")
            processor = MosaicProcessor()
            config = ProcessingConfig(mode=mode, detection_interval=1, high_recall=True)
            for frame_index, item in sorted(selected.items()):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = capture.read()
                if not ok:
                    continue
                processor.reset()
                processor.process(frame, config)
                predicted = [
                    box for region in processor.privacy_regions(frame.shape, config)
                    if (box := _region_box(region)) is not None
                ]
                truth_key = {EffectMode.FACE: "faces", EffectMode.EYES: "eyes", EffectMode.PERSON: "persons"}[mode]
                truth = [tuple(int(v) for v in entry["box"]) for entry in item[truth_key] if not entry.get("ignore", False)]
                matched, iou_sum = _match(predicted, truth)
                for key, value in (("truth", len(truth)), ("predicted", len(predicted)), ("matched", matched), ("iou_sum", iou_sum)):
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
    for row in per_video.values():
        for values in row.values():
            values["recall"] = values["matched"] / values["truth"] if values["truth"] else 0.0
            values["precision"] = values["matched"] / values["predicted"] if values["predicted"] else 0.0
            values["mean_iou"] = values["iou_sum"] / values["matched"] if values["matched"] else 0.0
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


