"""Regression checks for monitor, poster and endoscope false positives.

The fixtures are real frames from the four local validation videos.  Negative
frames contain a monitor/slide/endoscope feed or a robot/instrument with no
visible human face.  Positive frames contain a visible person and protect the
recall side of the filter.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

try:
    from ..processor import MosaicProcessor, _iou
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from face_mosaic_studio.processor import MosaicProcessor, _iou


CASES = [
    {"video": "lap-display", "path": r"D:\Temp\face_sources_ascii\lap-display.mp4", "frame": 6136, "expected": "negative", "reason": "robot/instrument beside monitor"},
    {"video": "lap-post", "path": r"D:\Temp\face_sources_ascii\lap-post.mp4", "frame": 7268, "expected": "negative", "reason": "monitor and slide collage"},
    {"video": "cleaning", "path": r"D:\Temp\face_sources_ascii\cleaning.mp4", "frame": 1500, "expected": "negative", "reason": "endoscope image on laptop"},
    {"video": "cleaning", "path": r"D:\Temp\face_sources_ascii\cleaning.mp4", "frame": 1600, "expected": "negative", "reason": "large endoscope panel"},
    {"video": "cleaning", "path": r"D:\Temp\face_sources_ascii\cleaning.mp4", "frame": 0, "expected": "positive", "target": (1819, 219, 64, 105), "reason": "masked person at right"},
    {"video": "lap-post", "path": r"D:\Temp\face_sources_ascii\lap-post.mp4", "frame": 8177, "expected": "positive", "target": (749, 190, 203, 227), "reason": "glare/occluded surgeon"},
    {"video": "lap-post", "path": r"D:\Temp\face_sources_ascii\lap-post.mp4", "frame": 8177, "expected": "positive", "target": (27, 464, 93, 136), "reason": "edge face"},
]


def run() -> dict:
    rows = []
    for case in CASES:
        capture = cv2.VideoCapture(case["path"])
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(case["frame"]))
        ok, frame = capture.read()
        capture.release()
        if not ok:
            rows.append({**case, "passed": False, "error": "frame_read_failed"})
            continue
        processor = MosaicProcessor()
        processor._frame_index = int(case["frame"])
        boxes, _landmarks, scores = processor._detect_faces(frame, high_recall=True)
        if case["expected"] == "negative":
            passed = len(boxes) == 0
            row = {**case, "predicted": [list(box) for box in boxes], "scores": [round(float(score), 4) for score in scores], "passed": passed}
        else:
            target = tuple(int(value) for value in case["target"])
            overlaps = [round(float(_iou(box, target)), 4) for box in boxes]
            passed = any(overlap >= 0.30 for overlap in overlaps)
            row = {**case, "predicted": [list(box) for box in boxes], "scores": [round(float(score), 4) for score in scores], "target": list(target), "overlaps": overlaps, "passed": passed}
        rows.append(row)
    return {"cases": rows, "all_pass": all(row.get("passed", False) for row in rows), "negative_cases": sum(row["expected"] == "negative" for row in rows), "positive_cases": sum(row["expected"] == "positive" for row in rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    output = args.output or Path(__file__).with_name("screen-content-regression.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
