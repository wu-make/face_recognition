"""Generate independent reference labels and a visual audit video.

This helper uses an SCRFD ONNX model supplied by the caller. It writes one
JSON record for every source frame and an MP4 with reference boxes in green,
production YuNet boxes in blue, and unmatched production boxes in red. The
SCRFD labels are an independent detector reference, not hand-labelled ground
truth. They are useful for regression and review of real crowded footage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

try:
    from ..processor import EffectMode, MosaicProcessor, ProcessingConfig, _iou
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from processor import EffectMode, MosaicProcessor, ProcessingConfig, _iou


def _letterbox(frame: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, int, int]:
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    pad_x, pad_y = (size - new_width) // 2, (size - new_height) // 2
    canvas[pad_y : pad_y + new_height, pad_x : pad_x + new_width] = resized
    return canvas, scale, pad_x, pad_y


class ScrfdReference:
    def __init__(self, model_path: Path, input_size: int = 640) -> None:
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.input_size = input_size
        self.strides = (16, 32, 8)

    def detect(self, frame: np.ndarray, score_threshold: float = 0.25, nms_threshold: float = 0.40) -> list[tuple[int, int, int, int]]:
        height, width = frame.shape[:2]
        image, scale, pad_x, pad_y = _letterbox(frame, self.input_size)
        blob = cv2.dnn.blobFromImage(image, 1 / 128.0, (self.input_size, self.input_size), (127.5, 127.5, 127.5), swapRB=True)
        self.net.setInput(blob)
        outputs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        candidates: list[list[float]] = []
        scores: list[float] = []
        for output_index, stride in enumerate(self.strides):
            boxes = outputs[output_index][0]
            confidence = outputs[6 + output_index][0, :, 0]
            grid_width = grid_height = self.input_size // stride
            centres = np.stack(np.meshgrid(np.arange(grid_width), np.arange(grid_height)), axis=-1).reshape(-1, 2) * stride
            centres = np.repeat(centres, 2, axis=0)
            for distances, score, centre in zip(boxes, confidence, centres):
                score = float(score)
                if score < score_threshold:
                    continue
                left, top, right, bottom = distances * stride
                x0 = (float(centre[0] - left) - pad_x) / scale
                y0 = (float(centre[1] - top) - pad_y) / scale
                x1 = (float(centre[0] + right) - pad_x) / scale
                y1 = (float(centre[1] + bottom) - pad_y) / scale
                candidates.append([x0, y0, x1 - x0, y1 - y0])
                scores.append(score)
        kept = cv2.dnn.NMSBoxes(candidates, scores, score_threshold, nms_threshold)
        result: list[tuple[int, int, int, int]] = []
        for index in kept:
            x, y, w, h = (int(round(value)) for value in candidates[int(index)])
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(width, x + w), min(height, y + h)
            if x1 > x0 and y1 > y0:
                result.append((x0, y0, x1 - x0, y1 - y0))
        return result


def _greedy_matches(reference: Iterable[Sequence[int]], production: Iterable[Sequence[int]], threshold: float = 0.30):
    ref = list(reference)
    pred = list(production)
    pairs = sorted(
        ((_iou(a, b), ai, bi) for ai, a in enumerate(ref) for bi, b in enumerate(pred)),
        reverse=True,
    )
    used_ref: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[float, int, int]] = []
    for score, ai, bi in pairs:
        if score < threshold or ai in used_ref or bi in used_pred:
            continue
        used_ref.add(ai)
        used_pred.add(bi)
        matches.append((score, ai, bi))
    return matches


def annotate(video: Path, model: Path, output_video: Path, output_json: Path, score: float, max_frames: int | None, detection_interval: int = 2) -> dict[str, object]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"无法创建标注视频: {output_video}")
    reference_detector = ScrfdReference(model)
    production = MosaicProcessor()
    frames: list[dict[str, object]] = []
    total_reference = total_production = total_matched = 0
    iou_scores: list[float] = []
    frame_index = 0
    try:
        while max_frames is None or frame_index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            reference = reference_detector.detect(frame, score_threshold=score)
            output = production.process(frame, ProcessingConfig(mode=EffectMode.FACE, detection_interval=max(1, detection_interval), high_recall=True))
            predicted = list(production._face_boxes)
            matches = _greedy_matches(reference, predicted)
            total_reference += len(reference)
            total_production += len(predicted)
            total_matched += len(matches)
            iou_scores.extend(match[0] for match in matches)
            matched_ref = {match[1] for match in matches}
            matched_pred = {match[2] for match in matches}
            audited = output.copy()
            for index, box in enumerate(reference):
                x, y, w, h = box
                cv2.rectangle(audited, (x, y), (x + w, y + h), (50, 220, 50) if index in matched_ref else (0, 165, 255), 2)
            for index, box in enumerate(predicted):
                x, y, w, h = box
                if index not in matched_pred:
                    cv2.rectangle(audited, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(audited, f"frame {frame_index}  ref {len(reference)}  prod {len(predicted)}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(audited)
            frames.append({"frame": frame_index, "faces": [list(box) for box in reference], "production_faces": [list(box) for box in predicted], "matched": len(matches)})
            frame_index += 1
    finally:
        writer.release()
        capture.release()
    result = {
        "video": str(video),
        "reference_model": str(model),
        "reference_detector": "SCRFD 2.5G, independent ONNX reference labels",
        "score_threshold": score,
        "detection_interval": max(1, detection_interval),
        "frames": frame_index,
        "reference_faces": total_reference,
        "production_faces": total_production,
        "matched_faces": total_matched,
        "reference_recall_proxy": round(total_matched / total_reference, 4) if total_reference else 0.0,
        "production_precision_proxy": round(total_matched / total_production, 4) if total_production else 0.0,
        "mean_matched_iou": round(sum(iou_scores) / len(iou_scores), 4) if iou_scores else 0.0,
        "frame_annotations": frames,
        "label_note": "参考检测器标签用于真实视频回归和人工复核，不等同于人工真值。",
    }
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True, help="SCRFD 2.5G ONNX 模型")
    parser.add_argument("--output-video", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--score", type=float, default=0.25)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--detection-interval", type=int, default=2)
    args = parser.parse_args()
    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    result = annotate(args.video, args.model, args.output_video, args.output_json, args.score, args.max_frames, args.detection_interval)
    print(json.dumps({key: result[key] for key in ("frames", "reference_faces", "production_faces", "matched_faces", "reference_recall_proxy", "production_precision_proxy", "mean_matched_iou")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
