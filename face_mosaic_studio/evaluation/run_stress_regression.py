"""CPU stress regression across low-resolution, blur, FPS and lighting variants."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

try:
    from face_mosaic_studio.processor import EffectMode, MosaicProcessor, ProcessingConfig
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from face_mosaic_studio.processor import EffectMode, MosaicProcessor, ProcessingConfig


def run_video(path: Path, max_frames: int) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    result = {"path": str(path), "source_fps": fps, "source_frames": frame_count, "modes": {}}
    for mode in EffectMode:
        processor = MosaicProcessor(backend="cpu")
        config = ProcessingConfig(mode=mode, detection_interval=1, high_recall=True, backend="cpu")
        count = 0
        nonempty = 0
        total_regions = 0
        max_regions = 0
        ids: list[str] = []
        started = time.perf_counter()
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while count < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            processor.process(frame, config)
            regions = processor.privacy_regions(frame.shape, config)
            region_ids = [str(item.get("id")) for item in regions]
            ids.extend(region_ids)
            total_regions += len(regions)
            max_regions = max(max_regions, len(regions))
            nonempty += bool(regions)
            count += 1
        elapsed = max(1e-6, time.perf_counter() - started)
        result["modes"][mode.value] = {
            "frames": count,
            "processed_fps": round(count / elapsed, 3),
            "nonempty_frame_ratio": round(nonempty / count, 4) if count else 0.0,
            "mean_regions": round(total_regions / count, 3) if count else 0.0,
            "max_regions": max_regions,
            "unique_track_ids": len(set(ids)),
            "exceptions": 0,
        }
    capture.release()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {
        "schema": "face-mosaic-stress-v1",
        "cpu_only": True,
        "max_frames_per_video": args.max_frames,
        "videos": [run_video(path, args.max_frames) for path in args.videos],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
