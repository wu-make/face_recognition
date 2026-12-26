"""Lightweight, CPU-friendly anonymisation primitives for Face Mosaic Studio.

The processor deliberately uses OpenCV's bundled Haar cascades and HOG detector,
so the first run does not need to download a model.  Detection is throttled and
the last boxes are reused between detection frames, which keeps the preview
responsive on ordinary laptops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


class EffectMode(str, Enum):
    EYES = "eyes"
    FACE = "face"
    PERSON = "person"


@dataclass(frozen=True)
class ProcessingConfig:
    mode: EffectMode = EffectMode.FACE
    block_size: int = 16
    detection_interval: int = 2
    draw_boxes: bool = False
    high_recall: bool = True
    excluded_points: tuple[tuple[float, float], ...] = field(default_factory=tuple)


def _clip_box(box: Sequence[int], width: int, height: int) -> tuple[int, int, int, int] | None:
    x, y, w, h = (int(v) for v in box)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0


def _expand_box(box: Sequence[int], width: int, height: int, margin: float = 0.30) -> tuple[int, int, int, int] | None:
    """Expand a privacy region so small detector-box errors do not leak pixels."""
    x, y, w, h = (int(v) for v in box)
    dx, dy = round(w * margin), round(h * margin)
    return _clip_box((x - dx, y - dy, w + 2 * dx, h + 2 * dy), width, height)


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _smooth_boxes(previous: Iterable[Sequence[int]], current: Iterable[Sequence[int]]) -> list[tuple[int, int, int, int]]:
    """Blend detections with their closest previous box to reduce jitter."""
    old = [tuple(int(v) for v in box) for box in previous]
    result: list[tuple[int, int, int, int]] = []
    for box in current:
        box = tuple(int(v) for v in box)
        matches = [(index, _iou(box, candidate)) for index, candidate in enumerate(old)]
        best_index, best_iou = max(matches, key=lambda item: item[1], default=(-1, 0.0))
        if best_index >= 0 and best_iou >= 0.20:
            prior = old[best_index]
            # A modest EMA makes a moving face stable without introducing much lag.
            box = tuple(round(0.65 * now + 0.35 * before) for now, before in zip(box, prior))
        result.append(box)
    return result


class MosaicProcessor:
    """Detect targets and apply an anonymisation effect to one BGR frame."""

    def __init__(self) -> None:
        cascade_root = Path(cv2.data.haarcascades)
        self.face_cascade = cv2.CascadeClassifier(str(cascade_root / "haarcascade_frontalface_default.xml"))
        self.eye_cascade = cv2.CascadeClassifier(str(cascade_root / "haarcascade_eye_tree_eyeglasses.xml"))
        if self.face_cascade.empty() or self.eye_cascade.empty():
            raise RuntimeError("OpenCV Haar cascade files could not be loaded")

        # YuNet is small (about 230 KB), handles profile faces and crowded
        # frames much better than a Haar cascade, and runs through OpenCV's
        # built-in DNN backend without an additional runtime dependency.
        self.yunet = None
        yunet_path = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
        if yunet_path.exists() and hasattr(cv2, "FaceDetectorYN_create"):
            try:
                # Keep the detector threshold low and apply the final score
                # policy after the multi-scale merge below.
                self.yunet = cv2.FaceDetectorYN_create(
                    str(yunet_path), "", (320, 320), 0.25, 0.30, 5000
                )
            except cv2.error:
                self.yunet = None

        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._frame_index = 0
        self._face_missed_detections = 0
        self._max_missed_detections = 4
        self._face_boxes: list[tuple[int, int, int, int]] = []
        self._face_landmarks: list[np.ndarray | None] = []
        self._person_boxes: list[tuple[int, int, int, int]] = []
        self._eye_boxes: dict[int, tuple[tuple[int, int, int, int], ...]] = {}

    def reset(self) -> None:
        self._frame_index = 0
        self._face_missed_detections = 0
        self._face_boxes.clear()
        self._face_landmarks.clear()
        self._person_boxes.clear()
        self._eye_boxes.clear()

    @staticmethod
    def _detect_scale(frame: np.ndarray, max_width: int = 800) -> tuple[np.ndarray, float]:
        height, width = frame.shape[:2]
        if width <= max_width:
            return frame, 1.0
        scale = max_width / float(width)
        return cv2.resize(frame, (max_width, max(1, round(height * scale))), interpolation=cv2.INTER_AREA), scale

    def _run_yunet(
        self, frame: np.ndarray, max_width: int, min_score: float
    ) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray | None], list[float]]:
        height, width = frame.shape[:2]
        if self.yunet is None:
            return [], [], []
        small, scale = self._detect_scale(frame, max_width=max_width)
        self.yunet.setInputSize((small.shape[1], small.shape[0]))
        try:
            _status, detections = self.yunet.detect(small)
        except cv2.error:
            detections = None
        boxes: list[tuple[int, int, int, int]] = []
        landmarks: list[np.ndarray | None] = []
        scores: list[float] = []
        if detections is not None:
            for detection in detections:
                score = float(detection[14])
                if score < min_score:
                    continue
                raw = detection[:4]
                if scale != 1.0:
                    raw = [float(value) / scale for value in raw]
                box = _clip_box(raw, width, height)
                if box is None:
                    continue
                points = np.asarray(detection[4:14], dtype=np.float32).reshape(5, 2)
                if scale != 1.0:
                    points /= scale
                boxes.append(box)
                landmarks.append(points)
                scores.append(score)
        return boxes, landmarks, scores

    def _detect_faces(
        self, frame: np.ndarray, high_recall: bool = True
    ) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray | None]]:
        height, width = frame.shape[:2]
        if self.yunet is not None:
            # The full-resolution pass handles ordinary faces. A second,
            # smaller pass catches distant faces that disappear after a video
            # resize. Only non-overlapping, reasonably confident boxes from
            # the second pass are added, which keeps false positives bounded.
            boxes, landmarks, scores = self._run_yunet(frame, 1280, 0.55)
            if high_recall:
                extra_boxes, extra_landmarks, extra_scores = self._run_yunet(frame, 640, 0.50)
                for box, points, score in zip(extra_boxes, extra_landmarks, extra_scores):
                    if any(_iou(box, existing) >= 0.15 for existing in boxes):
                        continue
                    boxes.append(box)
                    landmarks.append(points)
                    scores.append(score)
            if boxes:
                return boxes, landmarks

        # Haar remains useful as a no-model fallback and for environments
        # where OpenCV was built without FaceDetectorYN.
        small, scale = self._detect_scale(frame)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        boxes = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.10,
            minNeighbors=5,
            minSize=(max(24, round(34 / scale)), max(24, round(34 / scale))),
        )
        if scale != 1.0:
            boxes = [(round(x / scale), round(y / scale), round(w / scale), round(h / scale)) for x, y, w, h in boxes]
        clipped_boxes = [box for raw in boxes if (box := _clip_box(raw, width, height)) is not None]
        return clipped_boxes, [None] * len(clipped_boxes)

    def _detect_people(self, frame: np.ndarray, face_boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        # HOG is only run on a reduced frame and only at the configured interval.
        small, scale = self._detect_scale(frame, max_width=640)
        found: list[tuple[int, int, int, int]] = []
        try:
            boxes, _weights = self.hog.detectMultiScale(
                small, hitThreshold=0.0, winStride=(8, 8), padding=(8, 8), scale=1.05
            )
            if scale != 1.0:
                boxes = [(round(x / scale), round(y / scale), round(w / scale), round(h / scale)) for x, y, w, h in boxes]
            height, width = frame.shape[:2]
            found = [box for raw in boxes if (box := _clip_box(raw, width, height)) is not None]
        except cv2.error:
            # Some OpenCV builds omit the optimized HOG backend. The face-based
            # fallback still provides a useful full-person anonymisation region.
            found = []

        # HOG can miss small or partially occluded bodies even when YuNet has
        # a solid face detection. Add a conservative body region for every
        # uncovered face, so full-person mode never silently leaves a detected
        # face untouched.
        height, width = frame.shape[:2]
        for x, y, w, h in face_boxes:
            centre_x, centre_y = x + w / 2, y + h / 2
            covered = any(
                px <= centre_x <= px + pw and py <= centre_y <= py + ph
                for px, py, pw, ph in found
            )
            if covered:
                continue
            # Approximate shoulders and torso around a face when HOG has no hit.
            raw = (x - round(0.45 * w), y - round(0.05 * h), round(1.9 * w), round(3.25 * h))
            clipped = _clip_box(raw, width, height)
            if clipped is not None:
                found.append(clipped)
        return found

    def _detect_eyes(self, frame: np.ndarray, faces: list[tuple[int, int, int, int]]) -> dict[int, tuple[tuple[int, int, int, int], ...]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        results: dict[int, tuple[tuple[int, int, int, int], ...]] = {}
        for index, (x, y, w, h) in enumerate(faces):
            upper_h = max(1, round(h * 0.62))
            roi = gray[y : y + upper_h, x : x + w]
            eyes = self.eye_cascade.detectMultiScale(
                roi, scaleFactor=1.10, minNeighbors=4, minSize=(max(8, w // 10), max(6, h // 14))
            )
            absolute: list[tuple[int, int, int, int]] = []
            for ex, ey, ew, eh in eyes:
                # Ignore eyebrows, cheeks and duplicate detections outside the eye band.
                if ey > upper_h * 0.72 or ey + eh < upper_h * 0.18:
                    continue
                absolute.append((x + ex, y + ey, ew, eh))
            absolute.sort(key=lambda box: box[0])
            results[index] = tuple(absolute[:2])
        return results

    @staticmethod
    def _is_excluded(box: Sequence[int], frame_shape: Sequence[int], points: Sequence[tuple[float, float]]) -> bool:
        if not points:
            return False
        height, width = frame_shape[:2]
        x, y, w, h = box
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        return any(abs(cx - px) <= 0.13 and abs(cy - py) <= 0.16 for px, py in points)

    @staticmethod
    def _pixelate(frame: np.ndarray, box: Sequence[int], block_size: int, ellipse: bool = False) -> None:
        height, width = frame.shape[:2]
        clipped = _clip_box(box, width, height)
        if clipped is None:
            return
        x, y, w, h = clipped
        region = frame[y : y + h, x : x + w]
        small_w = max(2, min(w, round(w / max(2, block_size))))
        small_h = max(2, min(h, round(h / max(2, block_size))))
        pixelated = cv2.resize(cv2.resize(region, (small_w, small_h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
        if not ellipse:
            frame[y : y + h, x : x + w] = pixelated
            return
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2), (max(1, w // 2), max(1, h // 2)), 0, 0, 360, 255, -1)
        frame[y : y + h, x : x + w] = np.where(mask[..., None] == 255, pixelated, region)

    @staticmethod
    def _draw_box(frame: np.ndarray, box: Sequence[int], color: tuple[int, int, int]) -> None:
        x, y, w, h = (int(v) for v in box)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)

    def process(self, frame: np.ndarray, config: ProcessingConfig) -> np.ndarray:
        """Return an anonymised copy of ``frame`` in BGR order."""
        if frame is None or frame.size == 0:
            return frame
        output = frame.copy()
        interval = max(1, int(config.detection_interval))
        should_detect = (
            self._frame_index % interval == 0
            or not self._face_boxes
            or (config.mode is EffectMode.EYES and not self._eye_boxes)
            or (config.mode is EffectMode.PERSON and not self._person_boxes)
        )
        if should_detect:
            current_faces, current_landmarks = self._detect_faces(frame, config.high_recall)
            if current_faces:
                self._face_missed_detections = 0
                self._face_boxes = _smooth_boxes(self._face_boxes, current_faces)
                self._face_landmarks = []
                for box in self._face_boxes:
                    best_index, best_iou = -1, 0.0
                    for index, candidate in enumerate(current_faces):
                        overlap = _iou(box, candidate)
                        if overlap > best_iou:
                            best_index, best_iou = index, overlap
                    self._face_landmarks.append(
                        current_landmarks[best_index] if best_index >= 0 and best_iou >= 0.20 else None
                    )
            elif self._face_boxes and self._face_missed_detections < self._max_missed_detections:
                # Privacy processing should fail closed. Keep the last safe
                # regions for a few detector cycles during a blink, motion blur
                # or short occlusion instead of exposing a single frame.
                self._face_missed_detections += 1
            else:
                self._face_missed_detections += 1
                self._face_boxes = []
                self._face_landmarks = []
            if config.mode is EffectMode.PERSON:
                self._person_boxes = _smooth_boxes(self._person_boxes, self._detect_people(frame, self._face_boxes))
            if config.mode is EffectMode.EYES:
                self._eye_boxes = self._detect_eyes(frame, self._face_boxes)
        self._frame_index += 1

        if config.mode is EffectMode.PERSON:
            for box in self._person_boxes:
                if not self._is_excluded(box, frame.shape, config.excluded_points):
                    self._pixelate(output, box, config.block_size)
                if config.draw_boxes:
                    self._draw_box(output, box, (72, 196, 255))
        elif config.mode is EffectMode.EYES:
            for index, face in enumerate(self._face_boxes):
                if self._is_excluded(face, frame.shape, config.excluded_points):
                    continue
                landmarks = self._face_landmarks[index] if index < len(self._face_landmarks) else None
                if landmarks is not None and len(landmarks) >= 2:
                    # YuNet returns left-eye and right-eye landmarks. A
                    # rotated polygon follows head tilt better than a fixed
                    # horizontal rectangle and remains conservative for
                    # glasses and partial occlusion.
                    left_eye, right_eye = landmarks[0], landmarks[1]
                    centre = (left_eye + right_eye) / 2.0
                    direction = right_eye - left_eye
                    distance = max(1.0, float(np.linalg.norm(direction)))
                    angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
                    bar_width = distance * 1.75
                    bar_height = max(6.0, face[3] * 0.17)
                    rectangle = ((float(centre[0]), float(centre[1])), (bar_width, bar_height), angle)
                    polygon = cv2.boxPoints(rectangle).astype(np.int32)
                    cv2.fillConvexPoly(output, polygon, (255, 255, 255))
                    cv2.polylines(output, [polygon], True, (220, 220, 220), 1, cv2.LINE_AA)
                else:
                    eyes = self._eye_boxes.get(index, ())
                    if len(eyes) >= 2:
                        # Extend the two eye boxes into one clean privacy bar.
                        left = min(eye[0] for eye in eyes)
                        top = min(eye[1] for eye in eyes)
                        right = max(eye[0] + eye[2] for eye in eyes)
                        bottom = max(eye[1] + eye[3] for eye in eyes)
                        pad_x, pad_y = round((right - left) * 0.12), round((bottom - top) * 0.75)
                        x, y, w, h = left - pad_x, top - pad_y, right - left + pad_x * 2, bottom - top + pad_y * 2
                    else:
                        x, y, w, h = face
                        x, y, w, h = x + round(w * 0.12), y + round(h * 0.30), round(w * 0.76), round(h * 0.19)
                    clipped = _clip_box((x, y, w, h), output.shape[1], output.shape[0])
                    if clipped is not None:
                        bx, by, bw, bh = clipped
                        cv2.rectangle(output, (bx, by), (bx + bw, by + bh), (255, 255, 255), -1)
                        cv2.rectangle(output, (bx, by), (bx + bw, by + bh), (220, 220, 220), 1)
                if config.draw_boxes:
                    self._draw_box(output, face, (72, 196, 255))
        else:
            for face in self._face_boxes:
                if not self._is_excluded(face, frame.shape, config.excluded_points):
                    # A rectangular region with a generous privacy margin is
                    # deliberate. It covers detector jitter and face edges in
                    # motion, which is safer than leaving elliptical corners
                    # visible when the user selects full-face anonymisation.
                    mask_box = _expand_box(face, frame.shape[1], frame.shape[0], margin=0.30)
                    if mask_box is not None:
                        self._pixelate(output, mask_box, config.block_size)
                if config.draw_boxes:
                    self._draw_box(output, face, (72, 196, 255))

        return output

