"""Quick face-count benchmark for local video samples.

This is a coverage smoke test, not a substitute for a labelled precision and
recall benchmark. It is useful for checking whether a change still handles a
crowded frame and for comparing CPU cost across machines.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from processor import EffectMode, MosaicProcessor, ProcessingConfig


def evaluate(path: Path, sample_every: int = 10) -> dict[str, object]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    processor = MosaicProcessor()
    counts: list[int] = []
    frames = 0
    started = time.perf_counter()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frames % max(1, sample_every) == 0:
            processor.process(frame, ProcessingConfig(mode=EffectMode.FACE, detection_interval=1))
            counts.append(len(processor._face_boxes))
        frames += 1
    capture.release()
    elapsed = time.perf_counter() - started
    return {
        "file": path.name,
        "frames": frames,
        "sample_every": sample_every,
        "sampled_frames": len(counts),
        "max_faces_in_sample": max(counts, default=0),
        "mean_faces_in_sample": round(sum(counts) / len(counts), 2) if counts else 0,
        "wall_seconds": round(elapsed, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--json", type=Path, help="可选，将结果写入 JSON 文件")
    args = parser.parse_args()
    results = [evaluate(path, args.sample_every) for path in args.videos]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

