"""Tiny CPU-only frame annotation tool for the Face Mosaic benchmark.

Run it with a video path and a JSON output path.  The annotator can scrub with
the left and right arrows, drag face boxes with the mouse, and press ``s`` to
save.  Labels are intentionally plain JSON so they can be reviewed in a text
editor and consumed by ``evaluate_manual_annotations.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


class ManualAnnotator:
    def __init__(self, video: Path, output: Path) -> None:
        self.video = video
        self.output = output
        self.capture = cv2.VideoCapture(str(video))
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open {video}")
        self.total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frame_index = 0
        self.frame = None
        self.boxes: dict[int, list[list[int]]] = {}
        self.drag_start: tuple[int, int] | None = None

    def read(self, index: int) -> None:
        self.frame_index = max(0, min(self.total - 1, int(index)))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
        ok, self.frame = self.capture.read()
        if not ok:
            self.frame = None

    def draw(self) -> None:
        if self.frame is None:
            return
        canvas = self.frame.copy()
        for x, y, w, h in self.boxes.get(self.frame_index, []):
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            canvas,
            f"frame {self.frame_index + 1}/{self.total}  boxes={len(self.boxes.get(self.frame_index, []))}  [s]ave [n/p] next/prev [d]elete last [q]uit",
            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.imshow("Face Mosaic manual annotation", canvas)

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            sx, sy = self.drag_start
            left, right = sorted((sx, x))
            top, bottom = sorted((sy, y))
            if right - left >= 4 and bottom - top >= 4:
                self.boxes.setdefault(self.frame_index, []).append([left, top, right - left, bottom - top])
            self.drag_start = None
            self.draw()

    def save(self) -> None:
        payload = {
            "schema": "face-mosaic-manual-v1",
            "video": str(self.video),
            "frame_count": self.total,
            "coordinate_space": "source pixels, x/y/w/h",
            "frames": [
                {"frame": index, "faces": [{"box": box, "ignore": False} for box in boxes]}
                for index, boxes in sorted(self.boxes.items())
            ],
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def run(self) -> None:
        self.read(0)
        cv2.namedWindow("Face Mosaic manual annotation", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Face Mosaic manual annotation", self.on_mouse)
        while True:
            self.draw()
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                self.save()
            elif key in (ord("n"), 83):
                self.read(self.frame_index + 1)
            elif key in (ord("p"), 81):
                self.read(self.frame_index - 1)
            elif key == ord("d") and self.boxes.get(self.frame_index):
                self.boxes[self.frame_index].pop()
        self.save()
        self.capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ManualAnnotator(args.video, args.output).run()


if __name__ == "__main__":
    main()
