"""Run a CPU audit over the extended real-video set.

The audit samples 30 frames per video and runs both eye and face effects. It
records continuity, empty-frame behavior and exceptions without uploading any
video data. The numbers are regression metrics, not independent ground truth.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent.parent
VIDEO_ROOT = ROOT.parent.parent / "yolo-stream" / "videos"
sys.path.insert(0, str(ROOT))

from processor import EffectMode, MosaicProcessor, ProcessingConfig  # noqa: E402


VIDEOS = {
    "crosswalk_red_car": VIDEO_ROOT / "crosswalk_red_car.mp4",
    "pedestrians_summer_street": VIDEO_ROOT / "pedestrians_summer_street.mp4",
    "street_person_in_red": VIDEO_ROOT / "street_person_in_red.mp4",
    "yoga_warrior_pose": VIDEO_ROOT / "yoga_warrior_pose.mp4",
    "busy_intersection": VIDEO_ROOT / "busy_intersection.mp4",
    "city_traffic_dense": VIDEO_ROOT / "city_traffic_dense.mp4",
    "street_dogs_bikes": VIDEO_ROOT / "street_dogs_bikes.mp4",
    "stretching_from_above": VIDEO_ROOT / "stretching_from_above.mp4",
    "double_arm_live": Path(r"D:\护士+内窥镜系统论文和ppt\双臂活体视频.mp4"),
}


def _sample_indices(total: int, count: int = 30) -> list[int]:
    if total <= 0:
        return []
    if total <= count:
        return list(range(total))
    return sorted({round(index * (total - 1) / (count - 1)) for index in range(count)})


def _audit_video(path: Path) -> dict[str, object]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    indices = _sample_indices(total)
    rows: dict[str, dict[str, object]] = {}
    for mode in (EffectMode.EYES, EffectMode.FACE):
        processor = MosaicProcessor()
        config = ProcessingConfig(mode=mode, detection_interval=1, high_recall=True)
        processed = 0
        frames_with_face = 0
        frames_with_face_no_region = 0
        frames_with_region_no_face = 0
        faces_total = 0
        regions_total = 0
        exceptions = 0
        latencies: list[float] = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                continue
            started = time.perf_counter()
            try:
                processor.process(frame, config)
                face_count = len(processor._face_boxes)
                region_count = len(processor.privacy_regions(frame.shape, config))
                faces_total += face_count
                regions_total += region_count
                frames_with_face += int(face_count > 0)
                frames_with_face_no_region += int(face_count > 0 and region_count == 0)
                frames_with_region_no_face += int(face_count == 0 and region_count > 0)
                processed += 1
            except Exception:
                exceptions += 1
            latencies.append((time.perf_counter() - started) * 1000.0)
        rows[mode.value] = {
            "frames": processed,
            "source_frames": total,
            "source_fps": round(fps, 3),
            "faces_total": faces_total,
            "regions_total": regions_total,
            "frames_with_face": frames_with_face,
            "frames_with_face_no_region": frames_with_face_no_region,
            "frames_with_region_no_face": frames_with_region_no_face,
            "nonempty_when_face_ratio": round(
                (frames_with_face - frames_with_face_no_region) / frames_with_face, 6
            )
            if frames_with_face
            else 1.0,
            "exceptions": exceptions,
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "processing_fps": round(1000.0 / (sum(latencies) / len(latencies)), 2)
            if latencies and sum(latencies) > 0
            else 0.0,
        }
    capture.release()
    return {"video": path.name, "frames_sampled": len(indices), "modes": rows}


def main() -> int:
    rows: dict[str, object] = {
        "schema": "face-mosaic-extended-video-audit-v1",
        "cpu_only": True,
        "sample_frames_per_video": 30,
        "videos": {},
    }
    for name, path in VIDEOS.items():
        print(f"testing {name}", flush=True)
        rows["videos"][name] = _audit_video(path)
    output = ROOT / "docs" / "extended-video-audit-v1.json"
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
