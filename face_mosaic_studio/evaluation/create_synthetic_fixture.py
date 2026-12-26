"""Create a small, deterministic labelled video for detector regression tests.

The source image is supplied by the caller. A crop containing one face is
placed on a plain background in a 4-by-3 grid, with a small motion between
frames. The generated JSON contains the exact pasted face rectangles and
approximate eye rectangles, so the result can be evaluated without manually
annotating the fixture.

Example
-------
python evaluation/create_synthetic_fixture.py \
    --source C:/path/to/face.jpg \
    --output-video ../.tmp/synthetic_faces.mp4 \
    --output-json ../.tmp/synthetic_faces.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def detect_source_face(image: np.ndarray) -> tuple[int, int, int, int]:
    """Return the largest frontal face in the supplied source image."""
    cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        raise RuntimeError("未能在源图片中找到人脸，请换一张正面人脸图片")
    return max((tuple(int(v) for v in box) for box in faces), key=lambda box: box[2] * box[3])


def make_fixture(source_path: Path, video_path: Path, annotation_path: Path, frames: int = 6) -> dict[str, object]:
    source = cv2.imread(str(source_path))
    if source is None:
        raise FileNotFoundError(source_path)
    x, y, w, h = detect_source_face(source)
    # Add a little hair and chin context around the detector crop. This gives
    # the model a realistic face patch while keeping the pasted box known.
    pad_x, pad_y = round(w * 0.18), round(h * 0.24)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(source.shape[1], x + w + pad_x), min(source.shape[0], y + h + pad_y)
    patch = source[y0:y1, x0:x1].copy()
    face_offset = (x - x0, y - y0, w, h)

    width, height = 1280, 720
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频文件: {video_path}")

    # Relative eye positions are derived from the standard Lena landmarks.
    # They are deliberately broad boxes because the metric measures privacy
    # coverage, rather than landmark localisation error.
    eye_centres = ((0.44, 0.43), (0.62, 0.45))
    placements = [(40 + col * 300, 18 + row * 230) for row in range(3) for col in range(4)]
    annotation_frames: list[dict[str, object]] = []
    try:
        for frame_index in range(frames):
            canvas = np.full((height, width, 3), 76, dtype=np.uint8)
            boxes: list[list[int]] = []
            eyes: list[list[int]] = []
            motion_x = (frame_index % 3) - 1
            motion_y = ((frame_index + 1) % 3) - 1
            for index, (base_x, base_y) in enumerate(placements):
                scale = (0.78, 0.9, 1.0)[(index + frame_index) % 3]
                resized = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                px = base_x + motion_x * (index % 2)
                py = base_y + motion_y * (index % 3)
                ph, pw = resized.shape[:2]
                if px + pw > width or py + ph > height:
                    continue
                canvas[py : py + ph, px : px + pw] = resized
                fx, fy, fw, fh = face_offset
                face_box = [
                    px + round(fx * scale),
                    py + round(fy * scale),
                    round(fw * scale),
                    round(fh * scale),
                ]
                boxes.append(face_box)
                for cx, cy in eye_centres:
                    ew, eh = max(8, round(face_box[2] * 0.24)), max(6, round(face_box[3] * 0.12))
                    ex = round(face_box[0] + face_box[2] * cx - ew / 2)
                    ey = round(face_box[1] + face_box[3] * cy - eh / 2)
                    eyes.append([ex, ey, ew, eh])
            writer.write(canvas)
            annotation_frames.append({"frame": frame_index, "faces": boxes, "eyes": eyes})
    finally:
        writer.release()

    annotation = {
        "video": str(video_path),
        "source": "synthetic repeated face patches from a caller-provided image",
        "frames": annotation_frames,
    }
    annotation_path.write_text(json.dumps(annotation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return annotation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-video", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=6)
    args = parser.parse_args()
    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    result = make_fixture(args.source, args.output_video, args.output_json, max(1, args.frames))
    print(json.dumps({"video": str(args.output_video), "annotation": str(args.output_json), "frames": len(result["frames"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
