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
import os
import copy

try:
    from .person_detector import MPPersonDet
except ImportError:
    try:
        from person_detector import MPPersonDet
    except ImportError:
        MPPersonDet = None

# Keep OpenCV's DNN and image kernels from oversubscribing the machine during
# preview and export.  The bundled SCRFD model is CPU-bound and eight threads
# is faster and noticeably smoother than spawning one worker per logical core.
try:
    cv2.setNumThreads(min(8, max(1, cv2.getNumberOfCPUs())))
except (AttributeError, cv2.error):
    pass


class EffectMode(str, Enum):
    EYES = "eyes"
    FACE = "face"
    PERSON = "person"


@dataclass(frozen=True)
class ProcessingConfig:
    mode: EffectMode = EffectMode.FACE
    block_size: int = 16
    detection_interval: int = 1
    draw_boxes: bool = False
    high_recall: bool = True
    excluded_points: tuple[tuple[float, float], ...] = field(default_factory=tuple)
    # ``auto`` keeps the default CPU-only behaviour.  ``cuda`` and
    # ``openvino`` are opt-in when the local OpenCV build exposes them.
    backend: str = "auto"

    def __post_init__(self) -> None:
        # Accept plain strings from scripts and integrations as well as the
        # enum values used by the desktop UI.
        if not isinstance(self.mode, EffectMode):
            object.__setattr__(self, "mode", EffectMode(str(self.mode).strip().lower()))


def _configure_dnn_backend(net: cv2.dnn_Net, preference: str = "auto") -> str:
    """Select an available OpenCV DNN backend without requiring a GPU.

    The function is deliberately defensive.  A Windows build can expose the
    CUDA enum while lacking a usable driver, so every optional target is
    probed and failures fall back to the portable CPU path.
    """
    preference = (preference or "auto").strip().lower()
    candidates: list[tuple[str, int, int]] = []
    if preference in {"auto", "cuda", "gpu"}:
        try:
            if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                candidates.append(("cuda", cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA_FP16))
        except (AttributeError, cv2.error):
            pass
    if preference in {"auto", "openvino"}:
        backend = getattr(cv2.dnn, "DNN_BACKEND_INFERENCE_ENGINE", None)
        target = getattr(cv2.dnn, "DNN_TARGET_CPU", None)
        if backend is not None and target is not None:
            candidates.append(("openvino", backend, target))
    candidates.append(("cpu", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU))
    for name, backend, target in candidates:
        try:
            net.setPreferableBackend(backend)
            net.setPreferableTarget(target)
            return name
        except cv2.error:
            continue
    return "cpu"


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


def _eye_bar_polygon(face: Sequence[int], landmarks: np.ndarray) -> np.ndarray:
    """Build a compact eye bar that scales with the detected face.

    The old fixed eight-pixel minimum was appropriate for medium faces but
    covered too much of a distant face.  Width is bounded by the face box and
    height follows the smaller of face width and height, so the bar remains
    useful for tiny faces without spilling onto the cheeks or hair.
    """
    x, y, w, h = (float(value) for value in face)
    left_eye, right_eye = landmarks[0], landmarks[1]
    centre = (left_eye + right_eye) / 2.0
    centre = centre + np.array([0.0, h * 0.04], dtype=np.float32)
    direction = right_eye - left_eye
    distance = max(1.0, float(np.linalg.norm(direction)))
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
    face_width = max(1.0, w)
    bar_width = min(face_width * 0.88, max(distance * 1.35, face_width * 0.45))
    bar_height = max(4.0, min(h * 0.16, face_width * 0.16))
    rectangle = ((float(centre[0]), float(centre[1])), (bar_width, bar_height), angle)
    return cv2.boxPoints(rectangle).astype(np.int32)


class _ScrfdDetector:
    """Small OpenCV-DNN decoder for the bundled SCRFD 2.5G model."""

    def __init__(self, model_path: Path, input_size: int = 640) -> None:
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.input_size = input_size
        self.strides = (16, 32, 8)

    def detect(
        self, frame: np.ndarray, score_threshold: float = 0.25, nms_threshold: float = 0.40
    ) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray | None], list[float]]:
        height, width = frame.shape[:2]
        scale = min(self.input_size / width, self.input_size / height)
        new_width, new_height = round(width * scale), round(height * scale)
        resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        pad_x, pad_y = (self.input_size - new_width) // 2, (self.input_size - new_height) // 2
        canvas = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        canvas[pad_y : pad_y + new_height, pad_x : pad_x + new_width] = resized
        blob = cv2.dnn.blobFromImage(
            canvas, 1 / 128.0, (self.input_size, self.input_size), (127.5, 127.5, 127.5), swapRB=True
        )
        self.net.setInput(blob)
        try:
            outputs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        except cv2.error:
            return [], [], []
        candidates: list[list[float]] = []
        landmarks_candidates: list[np.ndarray] = []
        scores: list[float] = []
        for output_index, stride in enumerate(self.strides):
            boxes = outputs[output_index][0]
            keypoints = outputs[3 + output_index][0]
            confidence = outputs[6 + output_index][0, :, 0]
            grid_width = grid_height = self.input_size // stride
            centres = np.stack(np.meshgrid(np.arange(grid_width), np.arange(grid_height)), axis=-1).reshape(-1, 2) * stride
            centres = np.repeat(centres, 2, axis=0)
            for distances, points, score, centre in zip(boxes, keypoints, confidence, centres):
                score = float(score)
                if score < score_threshold:
                    continue
                left, top, right, bottom = distances * stride
                x0 = (float(centre[0] - left) - pad_x) / scale
                y0 = (float(centre[1] - top) - pad_y) / scale
                x1 = (float(centre[0] + right) - pad_x) / scale
                y1 = (float(centre[1] + bottom) - pad_y) / scale
                candidates.append([x0, y0, x1 - x0, y1 - y0])
                landmarks_candidates.append(
                    np.asarray(
                        [[(float(points[i]) * stride + float(centre[0]) - pad_x) / scale,
                          (float(points[i + 1]) * stride + float(centre[1]) - pad_y) / scale]
                         for i in range(0, 10, 2)],
                        dtype=np.float32,
                    )
                )
                scores.append(score)
        kept = cv2.dnn.NMSBoxes(candidates, scores, score_threshold, nms_threshold)
        result: list[tuple[int, int, int, int]] = []
        result_landmarks: list[np.ndarray | None] = []
        result_scores: list[float] = []
        for index in kept:
            index = int(index)
            x, y, w, h = (int(round(value)) for value in candidates[index])
            clipped = _clip_box((x, y, w, h), width, height)
            if clipped is None:
                continue
            result.append(clipped)
            result_landmarks.append(landmarks_candidates[index])
            result_scores.append(scores[index])
        return result, result_landmarks, result_scores


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _centre_distance(a: Sequence[int], b: Sequence[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return float(((ax + aw / 2.0 - bx - bw / 2.0) ** 2 + (ay + ah / 2.0 - by - bh / 2.0) ** 2) ** 0.5)


def _boxes_match(a: Sequence[int], b: Sequence[int], minimum_iou: float = 0.10) -> bool:
    overlap = _iou(a, b)
    if overlap >= minimum_iou:
        return True
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    scale = max(4.0, min((aw * ah) ** 0.5, (bw * bh) ** 0.5))
    return _centre_distance(a, b) <= 0.85 * scale


def _tracks_are_duplicate(a: Sequence[int], b: Sequence[int]) -> bool:
    """Return true for two vertically shifted boxes around one face."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, right = max(ax, bx), min(ax + aw, bx + bw)
    horizontal_overlap = max(0, right - left) / max(1.0, min(aw, bw))
    if horizontal_overlap < 0.55:
        return False
    acx, bcx = ax + aw / 2.0, bx + bw / 2.0
    if abs(acx - bcx) > 0.65 * max(aw, ah, bw, bh):
        return False
    scale = max(1.0, max((aw * ah) ** 0.5, (bw * bh) ** 0.5))
    return _centre_distance(a, b) <= 1.0 * scale and _iou(a, b) >= 0.03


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
            # A stronger EMA makes the privacy region stable between detector
            # updates while still following a moving face without a large lag.
            box = tuple(round(0.45 * now + 0.55 * before) for now, before in zip(box, prior))
        result.append(box)
    return result


def _assign_stable_ids(
    previous_boxes: Sequence[Sequence[int]],
    previous_ids: Sequence[int],
    current_boxes: Sequence[Sequence[int]],
    next_id: int,
    minimum_iou: float = 0.12,
) -> tuple[list[int], int]:
    """Match current boxes to previous tracks with a one-to-one greedy pass.

    This small tracker is intentionally dependency-free.  It gives exported
    regions stable IDs for manual correction and avoids swapping two nearby
    targets when detector order changes between frames.
    """
    pairs = sorted(
        ((_iou(old, new), old_i, new_i)
         for old_i, old in enumerate(previous_boxes)
         for new_i, new in enumerate(current_boxes)),
        reverse=True,
    )
    matched_old: set[int] = set()
    matched_new: set[int] = set()
    result = [-1] * len(current_boxes)
    for overlap, old_i, new_i in pairs:
        if not _boxes_match(previous_boxes[old_i], current_boxes[new_i], minimum_iou) or old_i in matched_old or new_i in matched_new:
            continue
        if old_i >= len(previous_ids):
            continue
        matched_old.add(old_i)
        matched_new.add(new_i)
        result[new_i] = int(previous_ids[old_i])
    for index in range(len(result)):
        if result[index] < 0:
            result[index] = next_id
            next_id += 1
    return result, next_id


class MosaicProcessor:
    """Detect targets and apply an anonymisation effect to one BGR frame."""

    def __init__(self, backend: str | None = None) -> None:
        cascade_root = Path(cv2.data.haarcascades)
        self.face_cascade = cv2.CascadeClassifier(str(cascade_root / "haarcascade_frontalface_default.xml"))
        # The DNN models are strongest on frontal faces. The profile cascade
        # is used only as supporting evidence or a conservative fallback for
        # side faces, so a profile detector hit can rescue a missed cheek or
        # ear-facing pose without opening the general false-positive path.
        self.profile_cascade = cv2.CascadeClassifier(str(cascade_root / "haarcascade_profileface.xml"))
        self.eye_cascade = cv2.CascadeClassifier(str(cascade_root / "haarcascade_eye_tree_eyeglasses.xml"))
        if self.face_cascade.empty() or self.eye_cascade.empty():
            raise RuntimeError("OpenCV Haar cascade files could not be loaded")
        if self.profile_cascade.empty():
            self.profile_cascade = None

        # YuNet is small (about 230 KB), handles profile faces and crowded
        # frames much better than a Haar cascade, and runs through OpenCV's
        # built-in DNN backend without an additional runtime dependency.
        self.requested_backend = (backend or os.environ.get("FACE_MOSAIC_BACKEND", "auto")).lower()
        self.backend = "cpu"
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
        self.scrfd = None
        scrfd_path = Path(__file__).resolve().parent / "models" / "scrfd_2.5g_bnkps.onnx"
        if scrfd_path.exists():
            try:
                self.scrfd = _ScrfdDetector(scrfd_path)
                self.backend = _configure_dnn_backend(self.scrfd.net, self.requested_backend)
            except cv2.error:
                self.scrfd = None

        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.person_detector = None
        self.person_verifier = None
        self.person_backend = "cpu"
        person_model_path = Path(__file__).resolve().parent / "models" / "person_detection_mediapipe_2023mar_int8bq.onnx"
        # The model is bundled as a higher-recall verifier for difficult
        # small, occluded and reflective faces. It is only invoked for low
        # confidence candidates, so the normal face path remains light.
        enable_person_model = os.environ.get("FACE_MOSAIC_ENABLE_MEDIAPIPE_PERSON", "0").lower() in {"1", "true", "yes"}
        if enable_person_model and MPPersonDet is not None and person_model_path.exists():
            try:
                self.person_detector = MPPersonDet(
                    modelPath=str(person_model_path),
                    nmsThreshold=0.30,
                    scoreThreshold=float(os.environ.get("FACE_MOSAIC_PERSON_MODEL_THRESHOLD", "0.25")),
                    topK=500,
                )
                self.person_backend = _configure_dnn_backend(self.person_detector.model, self.requested_backend)
            except (cv2.error, ValueError, RuntimeError):
                self.person_detector = None
        # Enable the verifier by default. It runs once per frame only when a
        # candidate is below the detector confidence gate. Set the variable
        # to 0 on very slow CPUs when preview latency matters more than recall.
        verify_low_faces = os.environ.get("FACE_MOSAIC_VERIFY_LOW_FACES", "1").lower() in {"1", "true", "yes"}
        if (
            verify_low_faces
            and self.person_detector is None
            and MPPersonDet is not None
            and person_model_path.exists()
        ):
            try:
                self.person_verifier = MPPersonDet(
                    modelPath=str(person_model_path),
                    nmsThreshold=0.30,
                    scoreThreshold=float(os.environ.get("FACE_MOSAIC_PERSON_VERIFY_THRESHOLD", "0.25")),
                    topK=500,
                )
                _configure_dnn_backend(self.person_verifier.model, self.requested_backend)
            except (cv2.error, ValueError, RuntimeError):
                self.person_verifier = None
        if self.person_detector is not None:
            self.person_verifier = self.person_detector
        self._frame_index = 0
        self._face_missed_detections = 0
        # One-frame persistence covers a blink or a compressed frame while
        # limiting stale privacy boxes when a person leaves a crowded scene.
        self._max_missed_detections = 1
        self._face_boxes: list[tuple[int, int, int, int]] = []
        self._face_landmarks: list[np.ndarray | None] = []
        self._face_scores: list[float] = []
        self._face_miss_counts: list[int] = []
        # Per-track optical-flow validity. A missed detector frame may keep a
        # target covered only while enough face-region points still follow the
        # image. This prevents a stale box from surviving after a person exits
        # the frame or an occluder takes its place.
        self._face_flow_ok: list[bool] = []
        self._face_track_ids: list[int] = []
        self._next_track_id = 1
        self._face_track_effective_scores: dict[int, float] = {}
        self._face_track_score_frame: dict[int, int] = {}
        self._pending_low_faces: list[dict[str, object]] = []
        self._person_verifier_frame = -1
        self._person_verifier_boxes: list[tuple[int, int, int, int]] = []
        # MediaPipe's person model also returns a small set of body
        # keypoints.  Keeping those points lets us validate a face that is
        # standing in front of a monitor/poster even when the returned body
        # crop is partially clipped or vertically loose.
        self._person_verifier_keypoints: list[tuple[tuple[float, float], ...]] = []
        self._person_verifier_scores: list[float] = []
        self._eye_evidence: list[bool] = []
        self._previous_gray: np.ndarray | None = None
        self._person_boxes: list[tuple[int, int, int, int]] = []
        self._person_miss_counts: list[int] = []
        self._person_track_ids: list[int] = []
        self._eye_boxes: dict[int, tuple[tuple[int, int, int, int], ...]] = {}
        self._eye_miss_counts: dict[int, int] = {}

    def reset(self) -> None:
        self._frame_index = 0
        self._face_missed_detections = 0
        self._face_boxes.clear()
        self._face_landmarks.clear()
        self._face_scores.clear()
        self._face_miss_counts.clear()
        self._face_flow_ok.clear()
        self._face_track_ids.clear()
        self._next_track_id = 1
        self._face_track_effective_scores.clear()
        self._face_track_score_frame.clear()
        self._pending_low_faces.clear()
        self._person_verifier_frame = -1
        self._person_verifier_boxes.clear()
        self._person_verifier_keypoints.clear()
        self._person_verifier_scores.clear()
        self._eye_evidence.clear()
        self._previous_gray = None
        self._person_boxes.clear()
        self._person_miss_counts.clear()
        self._person_track_ids.clear()
        self._eye_boxes.clear()
        self._eye_miss_counts.clear()

    _TRACKING_STATE_ATTRS = (
        "_frame_index",
        "_face_missed_detections",
        "_face_boxes",
        "_face_landmarks",
        "_face_scores",
        "_face_miss_counts",
        "_face_flow_ok",
        "_face_track_ids",
        "_next_track_id",
        "_face_track_effective_scores",
        "_face_track_score_frame",
        "_pending_low_faces",
        "_person_verifier_frame",
        "_person_verifier_boxes",
        "_person_verifier_keypoints",
        "_person_verifier_scores",
        "_eye_evidence",
        "_previous_gray",
        "_person_boxes",
        "_person_miss_counts",
        "_person_track_ids",
        "_eye_boxes",
        "_eye_miss_counts",
    )

    def export_tracking_state(self) -> dict[str, object]:
        """Copy detector and tracker state for an asynchronous preview refresh."""
        return {
            name: copy.deepcopy(getattr(self, name))
            for name in self._TRACKING_STATE_ATTRS
        }

    def import_tracking_state(self, state: dict[str, object], *, preserve_clock: bool = False) -> None:
        """Restore a tracker snapshot without sharing mutable arrays."""
        for name in self._TRACKING_STATE_ATTRS:
            if preserve_clock and name in {"_frame_index", "_previous_gray"}:
                continue
            if name in state:
                setattr(self, name, copy.deepcopy(state[name]))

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

    def _crop_yunet_confirmation(
        self, frame: np.ndarray, box: Sequence[int]
    ) -> float:
        """Confirm a stable tiny face with a local upscaled YuNet pass."""
        if self.yunet is None:
            return 0.0
        height, width = frame.shape[:2]
        x, y, w, h = (int(value) for value in box)
        tile_width = min(width, max(300, 4 * max(1, w)))
        tile_height = min(height, max(280, 4 * max(1, h)))
        centre_x = x + w / 2.0
        centre_y = y + h / 2.0
        x0 = max(0, min(width - tile_width, int(centre_x - tile_width / 2.0)))
        y0 = max(0, min(height - tile_height, int(centre_y - tile_height / 2.0)))
        crop = frame[y0 : y0 + tile_height, x0 : x0 + tile_width]
        if crop.size == 0:
            return 0.0
        enlarged = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        try:
            candidates, _landmarks, scores = self._run_yunet(enlarged, 640, 0.10)
        except cv2.error:
            return 0.0
        best_score = 0.0
        for candidate, score in zip(candidates, scores):
            mapped = (
                round(candidate[0] / 3.0 + x0),
                round(candidate[1] / 3.0 + y0),
                round(candidate[2] / 3.0),
                round(candidate[3] / 3.0),
            )
            if _iou(mapped, box) >= 0.25:
                best_score = max(best_score, float(score))
        return best_score

    def _detect_profile_faces(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Find side faces with the bundled profile cascade.

        The cascade is deliberately a supplement, rather than the primary
        detector. It runs on a reduced grayscale image and both orientations,
        then returns only geometrically plausible boxes. DNN detections that
        overlap these boxes receive profile support during the confidence
        gate below.
        """
        if self.profile_cascade is None:
            return []
        height, width = frame.shape[:2]
        small, scale = self._detect_scale(frame, max_width=960)
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        found: list[tuple[int, int, int, int]] = []
        for image, mirrored in ((gray, False), (cv2.flip(gray, 1), True)):
            try:
                raw_boxes = self.profile_cascade.detectMultiScale(
                    image,
                    scaleFactor=1.06,
                    minNeighbors=4,
                    minSize=(max(20, round(26 / scale)), max(20, round(26 / scale))),
                )
            except cv2.error:
                raw_boxes = ()
            for x, y, w, h in raw_boxes:
                if mirrored:
                    x = image.shape[1] - x - w
                if scale != 1.0:
                    x, y, w, h = (round(value / scale) for value in (x, y, w, h))
                box = _clip_box((x, y, w, h), width, height)
                if box is None:
                    continue
                _x, _y, _w, _h = box
                ratio = _w / max(1.0, float(_h))
                area = _w * _h
                if area < 400 or ratio < 0.45 or ratio > 1.65:
                    continue
                if any(_iou(box, existing) >= 0.35 for existing in found):
                    continue
                found.append(box)
        return found

    @staticmethod
    def _profile_supports(
        box: Sequence[int], profile_boxes: Sequence[Sequence[int]]
    ) -> bool:
        if not profile_boxes:
            return False
        return any(
            _iou(box, profile) >= 0.16 or _boxes_match(box, profile, 0.04)
            for profile in profile_boxes
        )

    def _low_face_has_person_context(
        self, frame: np.ndarray, face: Sequence[int], candidate_score: float | None = None
    ) -> bool:
        """Check an ambiguous face against the lightweight body detector.

        This verifier is called only for low-confidence face candidates. It
        helps keep genuine tiny faces in crowded scenes while rejecting a
        one-frame face-shaped patch on a vehicle or building. The model is
        optional and remains CPU-safe.
        """
        detector = self.person_verifier
        if detector is None:
            return False
        if self._person_verifier_frame != self._frame_index:
            self._person_verifier_boxes = []
            self._person_verifier_keypoints = []
            self._person_verifier_scores = []
            try:
                height, width = frame.shape[:2]
                for result in detector.infer(frame):
                    score = float(result[-1])
                    # MediaPipe's very low-score tail often fires on cars and
                    # road furniture. Keep a moderate threshold for the body
                    # context used to validate weak face candidates.
                    # Keep a little of the low-score tail for partial bodies
                    # at the edge of a frame.  The geometric upper-half test
                    # and screen-content gate below remain mandatory, so this
                    # does not reopen the monitor/poster false-positive path.
                    # Keep the moderate-score tail for keypoint-based
                    # validation.  A cropped person in front of a poster can
                    # have a loose body box with a score around 0.30, while
                    # its face-level keypoint remains useful evidence.
                    if score < 0.25:
                        continue
                    x1, y1, x2, y2 = (float(value) for value in result[:4])
                    box = _clip_box((round(x1), round(y1), round(x2 - x1), round(y2 - y1)), width, height)
                    if box is None:
                        continue
                    x, y, w, h = box
                    if h >= 1.5 * max(8, w * 0.35):
                        self._person_verifier_boxes.append(box)
                        raw_points = np.asarray(result[4:-1], dtype=np.float32).reshape(-1, 2) if len(result) >= 7 else np.empty((0, 2), dtype=np.float32)
                        self._person_verifier_keypoints.append(
                            tuple((float(point[0]), float(point[1])) for point in raw_points if np.isfinite(point).all())
                        )
                        self._person_verifier_scores.append(score)
            except (cv2.error, ValueError, TypeError):
                self._person_verifier_boxes = []
                self._person_verifier_keypoints = []
                self._person_verifier_scores = []
            self._person_verifier_frame = self._frame_index
        x, y, w, h = (int(value) for value in face)
        centre_x, centre_y = x + w / 2.0, y + h / 2.0
        face_area = max(1, w * h)
        frame_height, frame_width = frame.shape[:2]
        edge_candidate = (
            x <= 0.04 * frame_width
            or y <= 0.04 * frame_height
            or x + w >= 0.96 * frame_width
            or y + h >= 0.96 * frame_height
        )
        for person_index, (px, py, pw, ph) in enumerate(self._person_verifier_boxes):
            # Unit-test and legacy integrations may provide only body boxes.
            # Preserve the previous geometric verifier behaviour in that
            # case, while real model outputs still use their score gate.
            person_score = self._person_verifier_scores[person_index] if person_index < len(self._person_verifier_scores) else 0.60
            # A face should sit in the upper half of its body box.  The old
            # full-height test let the verifier's square false positives on
            # pig tissue and surgical equipment validate a face-shaped patch
            # near the middle or bottom of the image.
            if pw * ph < 1.5 * face_area or ph < 1.5 * h:
                continue
            if person_score >= 0.50 and (
                px - 0.08 * pw <= centre_x <= px + 1.08 * pw
                # The MediaPipe verifier returns square crops.  A candidate
                # sitting exactly on or above the crop boundary is usually a
                # hand, poster or screen texture.  Require the face centre to
                # be a little inside the upper part of the crop.
                and py + 0.03 * ph <= centre_y <= py + 0.36 * ph
            ):
                return True
            # A person entering or leaving through the frame edge may have a
            # detector crop that starts at the shoulders while the face sits
            # above that crop.  Keep the edge rescue tied to a moderate body
            # score and a narrow horizontal relationship to the body box so
            # a screen-shaped candidate cannot borrow arbitrary context.
            if edge_candidate and person_score >= 0.50:
                if (
                    px - 0.12 * pw <= centre_x <= px + 1.40 * pw
                    and py - 1.05 * ph <= centre_y <= py + 0.36 * ph
                    and face_area <= 0.08 * max(1, pw * ph)
                ):
                    return True
            # The body crop can be vertically loose for a person clipped by
            # the frame edge or standing in front of a large poster.  In that
            # case the model's nose/eye keypoint is more reliable than the
            # crop top.  Require a keypoint close to the candidate centre and
            # keep the point inside the body crop with a small tolerance.
            keypoints = self._person_verifier_keypoints[person_index] if person_index < len(self._person_verifier_keypoints) else ()
            # Keypoint-only rescue is reserved for a moderately plausible
            # face candidate.  Very low SCRFD/YuNet scores on an endoscope
            # panel can otherwise borrow a nearby body keypoint and become a
            # false privacy region.
            if candidate_score is not None and float(candidate_score) < 0.30:
                continue
            if face_area > 0.06 * max(1, pw * ph):
                # A screen-sized candidate occupying a large fraction of a
                # nearby body crop is usually the displayed endoscope panel
                # itself.  Keypoint rescue is intended for a small face at
                # the edge of a real person, not a large rectangular patch.
                continue
            for point_x, point_y in keypoints:
                if not (px - 0.10 * pw <= point_x <= px + 1.10 * pw and py - 0.10 * ph <= point_y <= py + 1.10 * ph):
                    continue
                distance = float(np.hypot(point_x - centre_x, point_y - centre_y))
                if distance <= 1.35 * max(w, h):
                    return True
        return False

    @staticmethod
    def _candidate_in_screen_content(frame: np.ndarray, face: Sequence[int]) -> bool:
        """Return ``True`` when a face-shaped candidate sits inside a display.

        YuNet can confidently detect faces printed on a monitor, poster or
        endoscope feed.  Those regions are usually bounded by a large
        rectangular edge, while a real face in the room is not.  This
        deliberately conservative contour test is applied only to ambiguous
        candidates.  It looks for a closed, screen-sized rectangle containing
        the candidate centre and several times the candidate area.  The test
        is resolution independent and does not require a GPU or an OCR model.
        """
        if frame is None or frame.size == 0:
            return False
        height, width = frame.shape[:2]
        x, y, w, h = (int(value) for value in face)
        if w <= 0 or h <= 0:
            return False
        # High-confidence, close-up faces are left alone.  Screen faces in the
        # problematic clips are low/medium confidence and the extra contour
        # work is unnecessary for the normal high-confidence path.
        if w * h > 0.18 * width * height:
            return False
        cx, cy = x + w / 2.0, y + h / 2.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # A modest blur removes text and endoscope texture while preserving a
        # monitor bezel or poster border.  Downscaling keeps the CPU cost low
        # on 4K source material.
        scale = min(1.0, 1280.0 / max(width, height))
        if scale < 1.0:
            small = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
            sx, sy = cx * scale, cy * scale
            sw, sh = w * scale, h * scale
        else:
            small = gray
            sx, sy, sw, sh = cx, cy, float(w), float(h)
        edges = cv2.Canny(small, 40, 120)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(small.shape[0] * small.shape[1])
        face_area = max(1.0, sw * sh)
        for contour in contours:
            rx, ry, rw, rh = cv2.boundingRect(contour)
            rect_area = float(rw * rh)
            # A large YuNet hallucination can cover most of a laptop panel,
            # so the surrounding bezel may be only 1.3x the candidate area.
            # Tiny face-shaped patches still need a much larger enclosing
            # rectangle to avoid classifying an ordinary head contour as a
            # screen.
            enclosing_ratio = 1.15 if face_area >= 0.01 * frame_area else 4.0
            if rect_area < max(900.0 * scale * scale, enclosing_ratio * face_area, 0.006 * frame_area):
                continue
            if rect_area > 0.60 * frame_area:
                continue
            ratio = rw / max(1.0, float(rh))
            if ratio < 0.35 or ratio > 3.2:
                continue
            face_left, face_top = sx - sw / 2.0, sy - sh / 2.0
            face_right, face_bottom = sx + sw / 2.0, sy + sh / 2.0
            overlap_w = max(0.0, min(face_right, rx + rw) - max(face_left, rx))
            overlap_h = max(0.0, min(face_bottom, ry + rh) - max(face_top, ry))
            overlap_ratio = (overlap_w * overlap_h) / max(1.0, face_area)
            centre_inside = rx <= sx <= rx + rw and ry <= sy <= ry + rh
            if not centre_inside and overlap_ratio < 0.45:
                continue
            # Do not let a contour that merely grazes the candidate count as a
            # display.  The candidate centre must be comfortably inside it.
            margin_x, margin_y = max(2.0, 0.15 * sw), max(2.0, 0.15 * sh)
            if not centre_inside and overlap_ratio < 0.70:
                continue
            if centre_inside and not (rx + margin_x <= sx <= rx + rw - margin_x and ry + margin_y <= sy <= ry + rh - margin_y):
                continue
            contour_fill = cv2.contourArea(contour) / max(1.0, rect_area)
            if contour_fill < 0.08:
                continue
            polygon = cv2.approxPolyDP(contour, 0.05 * cv2.arcLength(contour, True), True)
            if 4 <= len(polygon) <= 10:
                return True
        # Posters and wall-mounted displays can have an open or partly
        # occluded bezel, so the closed-contour test above may miss them.
        # Look for a long vertical boundary left of the candidate and a long
        # horizontal boundary above it. Ignore the image border itself, which
        # otherwise looks like a giant display corner in wide video frames.
        line_threshold = max(100, round(3.0 * max(sw, sh)))
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180.0,
            threshold=50,
            minLineLength=line_threshold,
            maxLineGap=30,
        )
        if lines is not None:
            image_height, image_width = small.shape[:2]
            vertical: list[tuple[float, float, float, float]] = []
            horizontal: list[tuple[float, float, float, float]] = []
            for line in lines:
                x1, y1, x2, y2 = (float(value) for value in line[0])
                dx, dy = x2 - x1, y2 - y1
                length = float(np.hypot(dx, dy))
                if length < line_threshold:
                    continue
                angle = abs(np.degrees(np.arctan2(dy, dx)))
                angle = min(angle, 180.0 - angle)
                if abs(angle - 90.0) <= 12.0:
                    vertical.append((x1, y1, x2, y2))
                elif angle <= 12.0:
                    horizontal.append((x1, y1, x2, y2))
            for vx1, vy1, vx2, vy2 in vertical:
                vx = (vx1 + vx2) / 2.0
                vmin, vmax = min(vy1, vy2), max(vy1, vy2)
                if vx <= 0.03 * image_width or vx >= 0.97 * image_width:
                    continue
                if not (1.2 * sw <= sx - vx <= 10.0 * max(sw, sh)):
                    continue
                vlength = vmax - vmin
                if not (vmin + 0.15 * vlength <= sy <= vmax - 0.15 * vlength):
                    continue
                for hx1, hy1, hx2, hy2 in horizontal:
                    hy = (hy1 + hy2) / 2.0
                    hmin, hmax = min(hx1, hx2), max(hx1, hx2)
                    if hy <= 0.03 * image_height or hy >= 0.97 * image_height:
                        continue
                    if not (1.0 * sh <= sy - hy <= 8.0 * max(sw, sh)):
                        continue
                    hlength = hmax - hmin
                    if hmin - 0.10 * hlength <= sx <= hmax + 0.10 * hlength:
                        return True
        return False

    @staticmethod
    def _face_patch_color_evidence(frame: np.ndarray, face: Sequence[int]) -> float:
        """Estimate visible warm/skin-tone pixels in a small face patch.

        This is only a weak edge-face guard. It is intentionally permissive
        and is never used for normal detections, because masks and unusual
        lighting can remove most skin pixels. It helps reject a narrow
        detector box on the back of a head or on a dark poster silhouette.
        """
        if frame is None or frame.size == 0:
            return 0.0
        height, width = frame.shape[:2]
        clipped = _clip_box(face, width, height)
        if clipped is None:
            return 0.0
        x, y, w, h = clipped
        patch = frame[y : y + h, x : x + w]
        if patch.size == 0:
            return 0.0
        blue, green, red = (channel.astype(np.int16) for channel in cv2.split(patch))
        warm = (
            (red >= 55)
            & (red - blue >= 5)
            & (red - green >= 1)
            & (green - blue >= 0)
        )
        return float(np.mean(warm))

    @staticmethod
    def _merge_split_face_candidates(
        boxes: Sequence[tuple[int, int, int, int]],
        landmarks: Sequence[np.ndarray | None],
        scores: Sequence[float],
    ) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray | None], list[float]]:
        """Merge two low-score boxes that are visibly halves of one close-up face.

        Stylised eye videos can make YuNet return one box per eye.  Treating
        those boxes independently either drops both at the confidence gate or
        draws two unrelated eye bars.  A merge requires substantial horizontal
        overlap, almost identical vertical extent, plausible five-point
        geometry, and low-to-medium scores. Adjacent people with a real gap or
        high-confidence independent detections remain separate.
        """
        if len(boxes) < 2:
            return list(boxes), list(landmarks), list(scores)
        used: set[int] = set()
        merged: list[tuple[tuple[int, int, int, int], np.ndarray | None, float]] = []
        for index, box in enumerate(boxes):
            if index in used:
                continue
            match: int | None = None
            best_overlap = 0.0
            x, y, w, h = box
            for other_index in range(index + 1, len(boxes)):
                if other_index in used:
                    continue
                other = boxes[other_index]
                ox, oy, ow, oh = other
                if max(float(scores[index]), float(scores[other_index])) >= 0.78:
                    continue
                vertical_overlap = max(0, min(y + h, oy + oh) - max(y, oy))
                vertical_ratio = vertical_overlap / max(1.0, min(h, oh))
                horizontal_overlap = max(0, min(x + w, ox + ow) - max(x, ox))
                horizontal_ratio = horizontal_overlap / max(1.0, min(w, ow))
                height_ratio = min(h, oh) / max(1.0, max(h, oh))
                if vertical_ratio < 0.70 or horizontal_ratio < 0.10 or height_ratio < 0.60:
                    continue
                first_points = landmarks[index]
                second_points = landmarks[other_index]
                if not MosaicProcessor._landmarks_are_plausible(box, first_points):
                    continue
                if not MosaicProcessor._landmarks_are_plausible(other, second_points):
                    continue
                union_left = min(x, ox)
                union_top = min(y, oy)
                union_right = max(x + w, ox + ow)
                union_bottom = max(y + h, oy + oh)
                union_width = union_right - union_left
                union_height = union_bottom - union_top
                if union_width < 1.45 * max(w, ow) or union_height > 1.30 * max(h, oh):
                    continue
                if horizontal_ratio > best_overlap:
                    match = other_index
                    best_overlap = horizontal_ratio
            if match is None:
                merged.append((box, landmarks[index] if index < len(landmarks) else None, float(scores[index])))
                continue
            used.add(index)
            used.add(match)
            other = boxes[match]
            union_left = min(box[0], other[0])
            union_top = min(box[1], other[1])
            union_right = max(box[0] + box[2], other[0] + other[2])
            union_bottom = max(box[1] + box[3], other[1] + other[3])
            union = (union_left, union_top, union_right - union_left, union_bottom - union_top)
            points = []
            for item in (landmarks[index] if index < len(landmarks) else None, landmarks[match] if match < len(landmarks) else None):
                if item is not None and len(item) >= 2:
                    points.extend(np.asarray(item[:2], dtype=np.float32).tolist())
            if len(points) >= 2:
                left = min(points, key=lambda point: point[0])
                right = max(points, key=lambda point: point[0])
                middle = [(left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0]
                combined_landmarks = np.asarray(
                    [left, right, middle, [left[0], union_top + union[3] * 0.56], [right[0], union_top + union[3] * 0.56]],
                    dtype=np.float32,
                )
            else:
                combined_landmarks = None
            merged.append((union, combined_landmarks, max(float(scores[index]), float(scores[match]))))
        for index, box in enumerate(boxes):
            if index in used:
                continue
            merged.append((box, landmarks[index] if index < len(landmarks) else None, float(scores[index])))
        return [item[0] for item in merged], [item[1] for item in merged], [item[2] for item in merged]

    @staticmethod
    def _deduplicate_face_candidates(
        boxes: Sequence[tuple[int, int, int, int]],
        landmarks: Sequence[np.ndarray | None],
        scores: Sequence[float],
    ) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray | None], list[float]]:
        """Remove overlapping duplicate detector outputs before tracking."""
        order = sorted(range(len(boxes)), key=lambda index: float(scores[index]), reverse=True)
        kept: list[int] = []
        for index in order:
            box = boxes[index]
            duplicate = False
            for other_index in kept:
                other = boxes[other_index]
                overlap = _iou(box, other)
                cx = box[0] + box[2] / 2.0
                cy = box[1] + box[3] / 2.0
                ox = other[0] + other[2] / 2.0
                oy = other[1] + other[3] / 2.0
                scale = max(1.0, min(max(box[2], box[3]), max(other[2], other[3])))
                if overlap >= 0.12 and float(np.hypot(cx - ox, cy - oy)) <= 0.80 * scale:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(index)
        kept.sort()
        return (
            [boxes[index] for index in kept],
            [landmarks[index] if index < len(landmarks) else None for index in kept],
            [float(scores[index]) for index in kept],
        )

    def _detect_faces(
        self, frame: np.ndarray, high_recall: bool = True
    ) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray | None], list[float]]:
        height, width = frame.shape[:2]
        edge_margin_x = max(2, round(width * 0.03))
        edge_margin_y = max(2, round(height * 0.03))
        profile_boxes = self._detect_profile_faces(frame) if high_recall else []
        if self.scrfd is not None:
            try:
                boxes, landmarks, scores = self.scrfd.detect(frame, score_threshold=0.25)
            except cv2.error:
                boxes, landmarks, scores = [], [], []
            if self.yunet is not None:
                # A large SCRFD box that YuNet cannot confirm is a common
                # false positive on vehicle bodywork and storefront texture.
                # Verify only large boxes so tiny distant faces keep SCRFD's
                # recall. The same YuNet pass also supplies high-confidence
                # small-face supplements, avoiding a second DNN inference.
                verify_boxes, verify_landmarks, verify_scores = self._run_yunet(frame, 1280, 0.25)
                verified: list[tuple[tuple[int, int, int, int], np.ndarray | None, float]] = []
                # A low-confidence, medium-sized candidate that appears for a
                # single frame is usually a reflection or a vehicle window.
                # Keep the first-frame candidate for recall, then require one
                # consecutive confirmation for new candidates while the video
                # is already running. Established tracks are unaffected.
                self._pending_low_faces = [
                    item for item in self._pending_low_faces
                    if int(item.get("last_frame", -2)) >= self._frame_index - (5 if item.get("edge") or item.get("low") else 1)
                ]
                carried_edge_pending = [item for item in self._pending_low_faces if item.get("edge")]
                carried_low_pending = [item for item in self._pending_low_faces if item.get("low")]
                next_pending: list[dict[str, object]] = []
                edge_pending_candidates: list[dict[str, object]] = []
                eye_pairs = self._detect_eyes(frame, boxes) if boxes else {}
                for box_index, (box, points, score) in enumerate(zip(boxes, landmarks, scores)):
                    large_box = box[2] * box[3] >= 4000
                    profile_supported = self._profile_supports(box, profile_boxes)
                    candidate_area = box[2] * box[3]
                    candidate_touches_edge = (
                        box[0] <= edge_margin_x
                        or box[1] <= edge_margin_y
                        or box[0] + box[2] >= width - edge_margin_x
                        or box[1] + box[3] >= height - edge_margin_y
                    )
                    # Initialize before the profile rescue gate. The full
                    # body-context verifier runs immediately below, but a
                    # profile candidate can reach this gate first on a new
                    # frame.
                    body_context = False
                    # The profile cascade can fire on a person printed on a
                    # poster. Keep its rescue for real edge/compact faces or
                    # a body-supported candidate, and require a stronger
                    # detector score for a larger candidate in the interior.
                    profile_face_exception = (
                        profile_supported
                        and score >= 0.28
                        and (
                            candidate_touches_edge
                            or candidate_area <= 900
                            or score >= 0.50
                            or body_context
                        )
                    )
                    # Once a face has been accepted, keep allowing the same
                    # spatial track through temporary score drops caused by a
                    # mask, glare or an arm crossing the face.  A new
                    # background-shaped candidate still has to pass the full
                    # conservative gates below.
                    track_continuation = any(
                        _boxes_match(previous_box, box, 0.05)
                        for previous_box in self._face_boxes
                    )
                    body_context = (
                        self._low_face_has_person_context(frame, box, score)
                        if score < 0.90
                        else False
                    )
                    body_crop_rescue = False
                    if body_context and score < 0.45 and box[2] * box[3] > 900:
                        body_crop_score = self._crop_yunet_confirmation(frame, box)
                        body_crop_rescue = (
                            0.25 <= body_crop_score <= 0.35
                            or body_crop_score >= 0.45
                        )
                        # A body verifier can borrow context from a nearby
                        # person while the candidate itself belongs to a
                        # poster. Require local face evidence for this weak
                        # branch so the nearby-person shortcut cannot mask a
                        # printed face.
                        if not body_crop_rescue:
                            body_context = False
                    strong_scrfd_face = (
                        float(score) >= 0.60
                        and self._landmarks_are_plausible(box, points)
                    )
                    edge_like_candidate = (
                        box[0] <= 0.08 * width
                        or box[1] <= 0.08 * height
                        or box[0] + box[2] >= 0.92 * width
                        or box[1] + box[3] >= 0.92 * height
                    )
                    edge_profile_base = (
                        box[0] + box[2] >= 0.98 * width
                        and score >= 0.08
                        and self._landmarks_are_plausible(box, points)
                        and 1.25 <= box[3] / max(1.0, float(box[2])) <= 3.0
                    )
                    edge_pending_hits = 0
                    if edge_profile_base:
                        for item in self._pending_low_faces:
                            previous_box = item.get("box")
                            if item.get("edge") and previous_box is not None and _boxes_match(previous_box, box, 0.10):
                                edge_pending_hits = max(edge_pending_hits, int(item.get("hits", 1)))
                    edge_profile_rescue = edge_profile_base and edge_pending_hits >= 2
                    if edge_profile_base and not edge_profile_rescue:
                        edge_pending_candidates.append(
                            {"box": box, "hits": edge_pending_hits + 1, "last_frame": self._frame_index, "edge": True}
                        )
                    screen_content = (
                        self._candidate_in_screen_content(frame, box)
                        if not track_continuation and not profile_face_exception
                        else False
                    )
                    matching_scores = [
                        verify_score
                        for candidate, verify_score in zip(verify_boxes, verify_scores)
                        if _iou(box, candidate) >= 0.12
                    ]
                    # A weak YuNet overlap is not enough to validate a weak
                    # SCRFD candidate. Both models have the same false tail
                    # on vehicle windows, so require a reasonably confident
                    # second-model score before accepting the low candidate.
                    try:
                        confirm_score = max(
                            0.25,
                            min(0.90, float(os.environ.get("FACE_MOSAIC_YUNET_CONFIRM_SCORE", "0.45"))),
                        )
                    except ValueError:
                        confirm_score = 0.45
                    confirmed = any(value >= confirm_score for value in matching_scores)
                    moderate_confirmed = any(value >= max(confirm_score, 0.60) for value in matching_scores)
                    strong_confirmed = any(value >= max(confirm_score, 0.70) for value in matching_scores)
                    if (
                        screen_content
                        and score < 0.70
                        and not strong_confirmed
                        and not track_continuation
                        and not (body_context and edge_like_candidate)
                        and not edge_profile_rescue
                        and not profile_face_exception
                    ):
                        continue
                    area = box[2] * box[3]
                    touches_edge = (
                        box[0] <= edge_margin_x or box[1] <= edge_margin_y
                        or box[0] + box[2] >= width - edge_margin_x
                        or box[1] + box[3] >= height - edge_margin_y
                    )
                    if large_box and not confirmed and not profile_face_exception:
                        # A strongly body-supported, glare-obscured face can
                        # be absent from YuNet.  Let that candidate through
                        # only when it is not inside a detected display.
                        if not (
                            body_context
                            and (score >= 0.40 or (touches_edge and score >= 0.28))
                            and not screen_content
                        ) and not (strong_scrfd_face and not screen_content):
                            continue
                    has_eye_pair = len(eye_pairs.get(box_index, ())) >= 2
                    # SCRFD's low-confidence tail is particularly prone to
                    # hallucinating faces on cars, windows and billboards.
                    # A candidate below this threshold must be confirmed by a
                    # second detector or by a body context. This keeps the
                    # default privacy mask conservative on negative scenes,
                    # while an explicit opt-in remains available for users
                    # who prefer maximum recall on very distant faces.
                    allow_unconfirmed_low = os.environ.get(
                        "FACE_MOSAIC_ALLOW_UNCONFIRMED_LOW_FACES", "0"
                    ).lower() in {"1", "true", "yes"}
                    weak_without_confirmation = score < 0.60 and not confirmed and not body_context
                    # The low-score tail contains a recurring failure mode in
                    # operating-room footage.  Rounded pig/mannequin parts,
                    # equipment and reflections can produce a plausible
                    # five-point landmark layout while still scoring far
                    # below a real face.  Scene-level person context alone is
                    # too permissive because the false patch is often in the
                    # same frame as genuine people.  Keep only a confirmed or
                    # body-supported candidate below the conservative floor,
                    # with a small-face exception for genuinely distant
                    # people.
                    # A very small, low-score box is the detector's most
                    # common false-positive tail on monitor content and
                    # reflective equipment.  Keep the tiny-face recall path
                    # only when a second detector or the body verifier
                    # supports it, or when the score is already strong.  The
                    # previous 0.30-only exception masked a 17x21 patch on an
                    # endoscope display in the cleaning validation clip.
                    if (
                        area <= 900
                        and score < 0.45
                        and not strong_confirmed
                        and not body_context
                        and not profile_face_exception
                        and not track_continuation
                        and not allow_unconfirmed_low
                    ):
                        continue
                    tiny_face_exception = (
                        area <= 900
                        and score >= 0.45
                        and (confirmed or body_context or profile_face_exception)
                    )
                    if (
                        score < 0.35
                        and not strong_confirmed
                        and not confirmed
                        and not body_context
                        and not edge_profile_rescue
                        and not tiny_face_exception
                        and not track_continuation
                        and not profile_face_exception
                        and not allow_unconfirmed_low
                    ):
                        continue
                    medium_weak_without_body = (
                        score < 0.65
                        and not strong_confirmed
                        and not body_context
                        and not strong_scrfd_face
                        and area > 900
                        and not tiny_face_exception
                        and not track_continuation
                        and not profile_face_exception
                        and not allow_unconfirmed_low
                    )
                    edge_face_exception = (
                        touches_edge
                        and area <= 0.25 * width * height
                        and score >= 0.25
                        and (score < 0.75 or has_eye_pair)
                        and confirmed
                    )
                    if medium_weak_without_body and not edge_face_exception and not edge_profile_rescue and not has_eye_pair:
                        continue
                    # Large or medium candidates without body context must
                    # show a genuine pair of eyes. This rejects stable SCRFD
                    # and YuNet hallucinations on pig bodies and endoscopic
                    # tissue while preserving close-up faces.
                    if (
                        area > 900
                        and not body_context
                        and not edge_face_exception
                        and not has_eye_pair
                        # SCRFD can score a partially occluded, masked or
                        # profile face below 0.90 even when YuNet confirms the
                        # same box strongly.  Requiring Haar eye texture here
                        # drops exactly the operating-room faces we need to
                        # cover.  A strong independent YuNet confirmation is
                        # sufficient evidence and does not open the low-score
                        # pig/equipment tail because it is tied to this IoU
                        # matched candidate.
                        and not (strong_confirmed or moderate_confirmed)
                        and not strong_scrfd_face
                        and not edge_profile_rescue
                        and not track_continuation
                        and not profile_face_exception
                        and score < 0.90
                        and not allow_unconfirmed_low
                    ):
                        continue
                    if (
                        weak_without_confirmation
                        and not edge_profile_rescue
                        and not track_continuation
                        and not profile_face_exception
                        and not allow_unconfirmed_low
                    ):
                        continue
                    ambiguous = (
                        score < 0.45
                        and area >= 500
                        and not confirmed
                        and not touches_edge
                        and not body_context
                        # A previously accepted face track is already
                        # temporally confirmed. Do not make it disappear just
                        # because a single masked frame falls below the
                        # second-detector threshold.
                        and not track_continuation
                    )
                    if ambiguous:
                        hits = 1
                        for item in self._pending_low_faces:
                            previous_box = item.get("box")
                            if previous_box is not None and _boxes_match(previous_box, box, 0.10):
                                hits = int(item.get("hits", 1)) + 1
                                break
                        next_pending.append({"box": box, "hits": hits, "last_frame": self._frame_index})
                        if self._frame_index > 0 and hits < 2 and not profile_face_exception:
                            continue
                    verified.append((box, points, score))
                combined_pending = next_pending + carried_edge_pending + carried_low_pending + edge_pending_candidates
                deduped_pending: list[dict[str, object]] = []
                for item in combined_pending:
                    previous_box = item.get("box")
                    duplicate = False
                    for kept in deduped_pending:
                        kept_box = kept.get("box")
                        if previous_box is not None and kept_box is not None and item.get("edge") and kept.get("edge") and _boxes_match(previous_box, kept_box, 0.10):
                            kept["hits"] = max(int(kept.get("hits", 1)), int(item.get("hits", 1)))
                            kept["last_frame"] = max(int(kept.get("last_frame", -1)), int(item.get("last_frame", -1)))
                            duplicate = True
                            break
                    if not duplicate:
                        deduped_pending.append(item)
                self._pending_low_faces = deduped_pending
                boxes = [item[0] for item in verified]
                landmarks = [item[1] for item in verified]
                scores = [item[2] for item in verified]
                if high_recall:
                    # YuNet complements SCRFD on very small frontal faces.
                    # Only add distinct, high-confidence boxes to avoid
                    # duplicate mosaics and new false positives.
                    for box, points, score in zip(verify_boxes, verify_landmarks, verify_scores):
                        if score < 0.90 or any(_iou(box, existing) >= 0.15 for existing in boxes):
                            continue
                        boxes.append(box)
                        landmarks.append(points)
                        scores.append(score)
                if high_recall and (
                    self._face_boxes
                    or self._frame_index % 5 == 0
                    or os.environ.get("FACE_MOSAIC_ULTRA_RECALL", "0").lower() in {"1", "true", "yes"}
                ):
                    # A low-threshold SCRFD pass refreshes an already
                    # validated track when glare, a mask or an instrument
                    # makes the normal score dip below 0.25.  Only candidates
                    # that match an existing track are admitted by default.
                    # The explicit ultra-recall switch retains the old option
                    # to admit additional plausible new candidates.
                    try:
                        low_boxes, low_landmarks, low_scores = self.scrfd.detect(
                            frame, score_threshold=0.08, nms_threshold=0.35
                        )
                        track_reference = list(self._face_boxes)
                        ultra_recall = os.environ.get("FACE_MOSAIC_ULTRA_RECALL", "0").lower() in {"1", "true", "yes"}
                        # SCRFD's low-threshold tail can return several
                        # vertically shifted boxes for one face behind an
                        # instrument.  Pick the candidate with the largest
                        # overlap for each already validated track instead of
                        # adding all of them as separate privacy regions.
                        best_track_candidates: dict[int, tuple[float, float, tuple[int, int, int, int], np.ndarray | None]] = {}
                        new_candidates: list[tuple[tuple[int, int, int, int], np.ndarray | None, float]] = []
                        local_probe_budget = 8
                        for box, points, score in zip(low_boxes, low_landmarks, low_scores):
                            if not self._landmarks_are_plausible(box, points):
                                continue
                            if any(_iou(box, existing) >= 0.12 for existing in boxes):
                                continue
                            if box[2] * box[3] < 36:
                                continue
                            track_match = any(_boxes_match(existing, box, 0.05) for existing in track_reference)
                            evidence = self._eye_landmark_evidence(frame, box, points)
                            low_screen_content = self._candidate_in_screen_content(frame, box)
                            local_crop_rescue = False
                            if (
                                local_probe_budget > 0
                                and 0.10 <= float(score) <= 0.18
                                and 900 <= box[2] * box[3] <= 8000
                                and box[1] < 0.50 * height
                                and box[2] / max(1.0, float(box[3])) >= 0.90
                                and not low_screen_content
                            ):
                                local_probe_budget -= 1
                                crop_score = self._crop_yunet_confirmation(frame, box)
                                # Local upscaling can also confirm a face
                                # printed on a poster. Keep this rescue for a
                                # compact but meaningful face box, or when a
                                # body/edge signal provides independent scene
                                # evidence. The threshold preserves the
                                # 50x50 occluded face behind the robot while
                                # rejecting the 31x34 poster patch seen in
                                # the cleaning audit.
                                local_crop_rescue = (
                                    0.25 <= crop_score <= 0.35
                                    and (
                                        box[2] * box[3] >= 1800
                                        or body_context
                                        or edge_like_candidate
                                    )
                                )
                            low_temporal_rescue = False
                            low_temporal_candidate = (
                                float(score) >= 0.10
                                and 900 <= box[2] * box[3] <= 8000
                                and 0.50 <= box[2] / max(1.0, float(box[3])) <= 1.80
                                and box[1] < 0.80 * height
                                and not low_screen_content
                            )
                            if low_temporal_candidate:
                                for item in self._pending_low_faces:
                                    previous_box = item.get("box")
                                    if (
                                        item.get("low")
                                        and previous_box is not None
                                        and int(item.get("last_frame", -1)) < self._frame_index
                                        and _boxes_match(previous_box, box, 0.10)
                                    ):
                                        hits = int(item.get("hits", 1)) + 1
                                        item["hits"] = hits
                                        item["last_frame"] = self._frame_index
                                        if hits >= 2 and not item.get("crop_checked"):
                                            item["crop_checked"] = True
                                            crop_score = self._crop_yunet_confirmation(frame, box)
                                            item["crop_confirmed"] = 0.25 <= crop_score <= 0.35
                                        low_temporal_rescue = bool(item.get("crop_confirmed"))
                                        break
                                if not low_temporal_rescue and not any(
                                    item.get("low") and item.get("box") is not None and _boxes_match(item["box"], box, 0.10)
                                    for item in self._pending_low_faces
                                ):
                                    self._pending_low_faces.append(
                                        {"box": box, "hits": 1, "last_frame": self._frame_index, "low": True}
                                    )
                            edge_profile_rescue = (
                                box[0] + box[2] >= 0.98 * width
                                and score >= 0.08
                                and self._landmarks_are_plausible(box, points)
                                and 1.25 <= box[3] / max(1.0, float(box[2])) <= 3.0
                            )
                            edge_cluster_rescue = False
                            if edge_profile_rescue and box[2] <= 40 and box[2] * box[3] <= 2200:
                                edge_cluster_rescue = sum(
                                    1
                                    for other_box, other_score in zip(low_boxes, low_scores)
                                    if other_box is not box
                                    and float(other_score) >= 0.08
                                    and other_box[0] + other_box[2] >= 0.98 * width
                                    and _iou(box, other_box) >= 0.10
                                ) >= 1
                            edge_single_rescue = (
                                edge_profile_rescue
                                and float(score) >= 0.10
                                and box[2] <= 30
                                and not low_screen_content
                                and self._face_patch_color_evidence(frame, box) >= 0.03
                            )
                            edge_pending_hits = 0
                            if edge_profile_rescue:
                                for item in self._pending_low_faces:
                                    previous_box = item.get("box")
                                    if item.get("edge") and previous_box is not None and _boxes_match(previous_box, box, 0.10):
                                        edge_pending_hits = max(edge_pending_hits, int(item.get("hits", 1)))
                                if edge_pending_hits < 2:
                                    edge_pending_candidates.append(
                                        {"box": box, "hits": edge_pending_hits + 1, "last_frame": self._frame_index, "edge": True}
                                    )
                                edge_profile_rescue = edge_pending_hits >= 2
                            new_candidate = (
                                (ultra_recall and score >= 0.22 and evidence)
                                or local_crop_rescue
                                or low_temporal_rescue
                                or edge_cluster_rescue
                                or edge_single_rescue
                                or edge_profile_rescue
                            )
                            if track_match:
                                track_index = max(
                                    (index for index, existing in enumerate(track_reference) if _boxes_match(existing, box, 0.05)),
                                    key=lambda index: _iou(track_reference[index], box),
                                )
                                overlap = _iou(track_reference[track_index], box)
                                previous = best_track_candidates.get(track_index)
                                candidate = (overlap, float(score), box, points)
                                if previous is None or candidate[:2] > previous[:2]:
                                    best_track_candidates[track_index] = candidate
                            elif new_candidate:
                                new_candidates.append((box, points, float(score)))
                        for overlap, score, box, points in best_track_candidates.values():
                            if any(_boxes_match(box, existing, 0.05) for existing in boxes):
                                continue
                            boxes.append(box)
                            landmarks.append(points)
                            scores.append(score)
                        for box, points, score in new_candidates:
                            if any(_boxes_match(box, existing, 0.05) for existing in boxes):
                                continue
                            boxes.append(box)
                            landmarks.append(points)
                            scores.append(score)
                    except cv2.error:
                        pass
            if boxes:
                return self._deduplicate_face_candidates(boxes, landmarks, scores)
        if self.yunet is not None:
            # The full-resolution pass handles ordinary faces. A second,
            # smaller pass catches distant faces that disappear after a video
            # resize. Only non-overlapping, reasonably confident boxes from
            # the second pass are added, which keeps false positives bounded.
            # Keep the low-score tail for the split-close-up merge below. The
            # later geometry and eye-evidence gates still reject standalone
            # reflections and equipment.
            boxes, landmarks, scores = self._run_yunet(frame, 1280, 0.25)
            boxes, landmarks, scores = self._merge_split_face_candidates(boxes, landmarks, scores)
            filtered = []
            allow_unconfirmed_low = os.environ.get(
                "FACE_MOSAIC_ALLOW_UNCONFIRMED_LOW_FACES", "0"
            ).lower() in {"1", "true", "yes"}
            eye_pairs = self._detect_eyes(frame, boxes) if boxes else {}
            for box_index, (box, points, score) in enumerate(zip(boxes, landmarks, scores)):
                # YuNet's low-score tail can fire on distant signs and
                # building texture when SCRFD has no supporting candidate.
                # Keep a low-score standalone box only when the eye-region
                # patch has plausible face texture. High-score boxes remain
                # available for tiny or profile faces.
                body_context = self._low_face_has_person_context(frame, box, score) if score < 0.70 else False
                track_continuation = any(
                    _boxes_match(previous_box, box, 0.05)
                    for previous_box in self._face_boxes
                )
                profile_supported = self._profile_supports(box, profile_boxes)
                candidate_area = box[2] * box[3]
                candidate_touches_edge = (
                    box[0] <= edge_margin_x
                    or box[1] <= edge_margin_y
                    or box[0] + box[2] >= width - edge_margin_x
                    or box[1] + box[3] >= height - edge_margin_y
                )
                profile_face_exception = (
                    profile_supported
                    and score >= 0.28
                    and (
                        candidate_touches_edge
                        or candidate_area <= 900
                        or score >= 0.50
                        or body_context
                    )
                )
                screen_content = (
                    self._candidate_in_screen_content(frame, box)
                    if not track_continuation and not profile_face_exception
                    else False
                )
                edge_like_candidate = (
                    box[0] <= 0.08 * width
                    or box[1] <= 0.08 * height
                    or box[0] + box[2] >= 0.92 * width
                    or box[1] + box[3] >= 0.92 * height
                )
                if (
                    screen_content
                    and score < 0.70
                    and not track_continuation
                    and not (body_context and edge_like_candidate)
                    and not profile_face_exception
                ):
                    continue
                has_eye_pair = len(eye_pairs.get(box_index, ())) >= 2
                eye_distance = (
                    float(np.linalg.norm(points[1] - points[0]))
                    if points is not None and len(points) >= 2
                    else 0.0
                )
                split_eye_geometry = eye_distance >= 0.55 * max(1, box[2])
                landmark_eye_evidence = (
                    split_eye_geometry
                    and self._landmarks_are_plausible(box, points)
                    and self._eye_landmark_evidence(frame, box, points)
                )
                # YuNet's low-score standalone detections are also a common
                # source of false masks on distant traffic and architecture.
                # Keep them only with a person verifier context by default.
                # The previous eye-texture fallback is available through the
                # explicit opt-in for high-recall experiments.
                area = box[2] * box[3]
                touches_edge = (
                    box[0] <= edge_margin_x or box[1] <= edge_margin_y
                    or box[0] + box[2] >= width - edge_margin_x
                    or box[1] + box[3] >= height - edge_margin_y
                )
                edge_face_exception = (
                    touches_edge
                    and area <= 0.25 * width * height
                    and score >= 0.50
                    and (score < 0.75 or has_eye_pair)
                )
                # YuNet's landmark-texture signal is useful for ordinary
                # faces, but it also fires on the endoscope image shown on a
                # laptop.  Do not let a sub-0.45 tiny candidate through on
                # that signal alone.  A body verifier, profile cascade or an
                # established track still keeps the distant-face recall path.
                if (
                    area <= 900
                    and score < 0.45
                    and not profile_face_exception
                    and not track_continuation
                    and not allow_unconfirmed_low
                ):
                    continue
                if (
                    score < 0.70
                    and not body_context
                    and not edge_face_exception
                    and not has_eye_pair
                    and not landmark_eye_evidence
                    and not track_continuation
                    and not profile_face_exception
                    and not allow_unconfirmed_low
                ):
                    continue
                if (
                    area > 900
                    and not body_context
                    and not edge_face_exception
                    and not has_eye_pair
                    and not landmark_eye_evidence
                    and not track_continuation
                    and not profile_face_exception
                    and score < 0.90
                    and not allow_unconfirmed_low
                ):
                    continue
                filtered.append((box, points, score))
            boxes = [item[0] for item in filtered]
            landmarks = [item[1] for item in filtered]
            scores = [item[2] for item in filtered]
            if high_recall:
                extra_boxes, extra_landmarks, extra_scores = self._run_yunet(frame, 640, 0.45)
                extra_eye_pairs = self._detect_eyes(frame, extra_boxes) if extra_boxes else {}
                for box_index, (box, points, score) in enumerate(zip(extra_boxes, extra_landmarks, extra_scores)):
                    if any(_iou(box, existing) >= 0.15 for existing in boxes):
                        continue
                    body_context = self._low_face_has_person_context(frame, box, score) if score < 0.65 else False
                    track_continuation = any(
                        _boxes_match(previous_box, box, 0.05)
                        for previous_box in self._face_boxes
                    )
                    profile_supported = self._profile_supports(box, profile_boxes)
                    candidate_area = box[2] * box[3]
                    candidate_touches_edge = (
                        box[0] <= edge_margin_x
                        or box[1] <= edge_margin_y
                        or box[0] + box[2] >= width - edge_margin_x
                        or box[1] + box[3] >= height - edge_margin_y
                    )
                    profile_face_exception = (
                        profile_supported
                        and score >= 0.28
                        and (
                            candidate_touches_edge
                            or candidate_area <= 900
                            or score >= 0.50
                            or body_context
                        )
                    )
                    screen_content = (
                        self._candidate_in_screen_content(frame, box)
                        if not track_continuation and not profile_face_exception
                        else False
                    )
                    edge_like_candidate = (
                        box[0] <= 0.08 * width
                        or box[1] <= 0.08 * height
                        or box[0] + box[2] >= 0.92 * width
                        or box[1] + box[3] >= 0.92 * height
                    )
                    edge_profile_rescue = False
                    if (
                        screen_content
                        and score < 0.70
                        and not track_continuation
                        and not (body_context and edge_like_candidate)
                        and not profile_face_exception
                    ):
                        continue
                    has_eye_pair = len(extra_eye_pairs.get(box_index, ())) >= 2
                    eye_distance = (
                        float(np.linalg.norm(points[1] - points[0]))
                        if points is not None and len(points) >= 2
                        else 0.0
                    )
                    split_eye_geometry = eye_distance >= 0.55 * max(1, box[2])
                    landmark_eye_evidence = (
                        split_eye_geometry
                        and self._landmarks_are_plausible(box, points)
                        and self._eye_landmark_evidence(frame, box, points)
                    )
                    area = box[2] * box[3]
                    touches_edge = (
                        box[0] <= edge_margin_x or box[1] <= edge_margin_y
                        or box[0] + box[2] >= width - edge_margin_x
                        or box[1] + box[3] >= height - edge_margin_y
                    )
                    edge_face_exception = (
                        touches_edge
                        and area <= 0.25 * width * height
                        and score >= 0.50
                        and (score < 0.75 or has_eye_pair)
                    )
                    if (
                        score < 0.65
                        and not body_context
                        and not edge_face_exception
                        and not edge_profile_rescue
                        and not has_eye_pair
                        and not landmark_eye_evidence
                        and not track_continuation
                        and not profile_face_exception
                        and not allow_unconfirmed_low
                    ):
                        continue
                    if (
                        area > 900
                        and not body_context
                        and not edge_face_exception
                        and not has_eye_pair
                        and not landmark_eye_evidence
                        and not track_continuation
                        and not profile_face_exception
                        and score < 0.90
                        and not allow_unconfirmed_low
                    ):
                        continue
                    boxes.append(box)
                    landmarks.append(points)
                    scores.append(score)
            if boxes:
                return self._deduplicate_face_candidates(boxes, landmarks, scores)

        # If both DNN passes reject a candidate, retain a conservative profile
        # fallback only for a small or edge-touching side face, or when the
        # optional body verifier confirms it. This covers a person entering
        # from the side without allowing large background shapes to become a
        # standalone privacy mask.
        profile_fallback: list[tuple[int, int, int, int]] = []
        for profile in profile_boxes:
            if any(_iou(profile, existing) >= 0.12 for existing in boxes):
                continue
            px, py, pw, ph = profile
            area = pw * ph
            touches_edge = (
                px <= edge_margin_x or py <= edge_margin_y
                or px + pw >= width - edge_margin_x
                or py + ph >= height - edge_margin_y
            )
            # A standalone profile-cascade hit inside the image is too easy
            # to trigger on a robot joint, poster or instrument.  Keep the
            # fallback for small/edge faces, where it rescues a person
            # entering from the side, and let the DNN/body path handle larger
            # in-scene faces with stronger evidence.
            if not (touches_edge or area <= 900):
                continue
            profile_fallback.append(profile)
        if profile_fallback:
            return profile_fallback, [None] * len(profile_fallback), [0.72] * len(profile_fallback)

        # When a bundled DNN detector is available, an empty DNN result is a
        # meaningful negative.  Falling through to Haar here creates a large
        # false-positive surface on car windows, mirrors and poster faces.
        # Haar remains available for installations where both model files are
        # absent, which keeps the no-model fallback useful without overriding
        # the higher-quality detector decision.
        if self.scrfd is not None or self.yunet is not None:
            return [], [], []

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
        return clipped_boxes, [None] * len(clipped_boxes), [1.0] * len(clipped_boxes)

    def _merge_face_tracks(
        self,
        current_faces: list[tuple[int, int, int, int]],
        current_landmarks: list[np.ndarray | None],
        current_scores: list[float],
        max_missed_detections: int | None = None,
    ) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray | None], list[float], list[int]]:
        """Keep a briefly missed face covered while other faces are detected."""
        allowed_misses = self._max_missed_detections if max_missed_detections is None else max(0, max_missed_detections)
        previous = list(self._face_boxes)
        previous_landmarks = list(self._face_landmarks)
        previous_scores = list(self._face_scores)
        previous_misses = list(self._face_miss_counts)
        previous_flow_ok = list(self._face_flow_ok)
        if not previous:
            return list(current_faces), list(current_landmarks), list(current_scores), [0] * len(current_faces)
        candidates = sorted(
            ((_iou(old, new), old_index, new_index) for old_index, old in enumerate(previous) for new_index, new in enumerate(current_faces)),
            reverse=True,
        )
        matched_old: set[int] = set()
        matched_new: set[int] = set()
        pairs: dict[int, int] = {}
        for overlap, old_index, new_index in candidates:
            if not _boxes_match(previous[old_index], current_faces[new_index], 0.08) or old_index in matched_old or new_index in matched_new:
                continue
            matched_old.add(old_index)
            matched_new.add(new_index)
            pairs[old_index] = new_index

        merged_boxes: list[tuple[int, int, int, int]] = []
        merged_landmarks: list[np.ndarray | None] = []
        merged_scores: list[float] = []
        merged_misses: list[int] = []
        for old_index, old_box in enumerate(previous):
            if old_index in pairs:
                new_index = pairs[old_index]
                merged_boxes.append(_smooth_boxes([old_box], [current_faces[new_index]])[0])
                merged_landmarks.append(current_landmarks[new_index])
                merged_scores.append(current_scores[new_index] if new_index < len(current_scores) else 0.0)
                merged_misses.append(0)
                # The current detector box is authoritative. Do not append
                # the previous box again through the miss-bridge branch below
                # when the same track was matched on this frame.
                continue
            # A weak, one-frame candidate is never allowed to become a stale
            # privacy patch.  This matters for the pig/mannequin false face
            # seen in the operating-room clip.  Stronger tracks still receive
            # the short miss bridge and optical-flow validation.
            prior_score = previous_scores[old_index] if old_index < len(previous_scores) else 0.0
            # A real masked/profile face can legitimately fall into the
            # 0.25–0.45 detector range for a few frames.  Its track has
            # already been validated by an earlier frame, so do not throw it
            # away before optical flow gets a chance to bridge the miss.
            track_id = self._face_track_ids[old_index] if old_index < len(self._face_track_ids) else old_index
            effective_prior_score = self._face_track_effective_scores.get(int(track_id), prior_score)
            if max(prior_score, effective_prior_score) < 0.25:
                continue
            elif previous_misses[old_index] < allowed_misses and (not previous_flow_ok or previous_flow_ok[old_index]):
                merged_boxes.append(old_box)
                merged_landmarks.append(previous_landmarks[old_index] if old_index < len(previous_landmarks) else None)
                merged_scores.append(previous_scores[old_index] if old_index < len(previous_scores) else 0.0)
                merged_misses.append(previous_misses[old_index] + 1)
        for new_index, new_box in enumerate(current_faces):
            if new_index in matched_new:
                continue
            merged_boxes.append(new_box)
            merged_landmarks.append(current_landmarks[new_index] if new_index < len(current_landmarks) else None)
            merged_scores.append(current_scores[new_index] if new_index < len(current_scores) else 0.0)
            merged_misses.append(0)
        # A detector miss followed by a shifted re-detection can otherwise
        # leave two short-lived boxes for the same person. Keep the newest and
        # highest-confidence track when centres are close, while preserving
        # genuinely adjacent faces whose centres are farther apart.
        order = sorted(
            range(len(merged_boxes)),
            key=lambda index: (merged_misses[index] > 0, -merged_scores[index]),
        )
        kept: list[int] = []
        for index in order:
            box = merged_boxes[index]
            duplicate = False
            for kept_index in kept:
                other = merged_boxes[kept_index]
                if _tracks_are_duplicate(box, other):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(index)
        kept.sort()
        return (
            [merged_boxes[index] for index in kept],
            [merged_landmarks[index] for index in kept],
            [merged_scores[index] for index in kept],
            [merged_misses[index] for index in kept],
        )

    def _track_boxes_with_optical_flow(self, gray: np.ndarray, indices: Iterable[int] | None = None) -> list[bool]:
        """Move existing face regions between detector frames using sparse flow."""
        selected = set(range(len(self._face_boxes)) if indices is None else (int(index) for index in indices))
        flow_ok = [index not in selected for index in range(len(self._face_boxes))]
        if self._previous_gray is None or not self._face_boxes:
            return flow_ok
        for index, box in enumerate(list(self._face_boxes)):
            if index not in selected:
                continue
            x, y, w, h = box
            points = np.asarray(
                [[x + w * 0.25, y + h * 0.25], [x + w * 0.75, y + h * 0.25],
                 [x + w * 0.25, y + h * 0.75], [x + w * 0.75, y + h * 0.75]],
                dtype=np.float32,
            ).reshape(-1, 1, 2)
            def estimate_flow(flow_points: np.ndarray):
                try:
                    return cv2.calcOpticalFlowPyrLK(
                        self._previous_gray, gray, flow_points, None, winSize=(21, 21), maxLevel=2
                    )
                except cv2.error:
                    return None, None, None

            next_points, status, _error = estimate_flow(points)
            tracking_error = _error.reshape(-1) if _error is not None else np.zeros(0, dtype=np.float32)
            valid = (
                status.reshape(-1).astype(bool) & (tracking_error < 30.0)
                if status is not None and len(tracking_error) == len(status)
                else np.zeros(0, dtype=bool)
            )
            # Four fixed points can fail during a blink or a strong lighting
            # change. Retry with Shi-Tomasi corners from the face patch. The
            # fallback keeps a tracked face covered without accepting a box
            # whose entire region was replaced by an occluder.
            needs_feature_fallback = not valid.any()
            if valid.any():
                needs_feature_fallback = valid.sum() < 3 or float(np.mean(tracking_error[valid])) > 18.0
            if needs_feature_fallback:
                roi = self._previous_gray[max(0, y):max(0, y) + h, max(0, x):max(0, x) + w]
                corners = cv2.goodFeaturesToTrack(roi, maxCorners=20, qualityLevel=0.01, minDistance=max(3, min(w, h) // 12)) if roi.size else None
                if corners is not None and len(corners) >= 4:
                    points = corners.astype(np.float32) + np.asarray([[[max(0, x), max(0, y)]]], dtype=np.float32)
                    next_points, status, _error = estimate_flow(points)
                    tracking_error = _error.reshape(-1) if _error is not None else np.zeros(0, dtype=np.float32)
                    valid = (
                        status.reshape(-1).astype(bool) & (tracking_error < 30.0)
                        if status is not None and len(tracking_error) == len(status)
                        else np.zeros(0, dtype=bool)
                    )
            if next_points is None or status is None or valid.sum() < 3 or float(np.mean(tracking_error[valid])) > 18.0:
                continue
            deltas = next_points.reshape(-1, 2)[valid] - points.reshape(-1, 2)[valid]
            dx, dy = np.median(deltas, axis=0)
            if abs(float(dx)) > w * 0.75 or abs(float(dy)) > h * 0.75:
                continue
            next_box = (round(x + dx), round(y + dy), w, h)
            # A box that has mostly crossed the image edge is no longer a
            # reliable privacy target. It will be removed on this missed
            # detector frame instead of leaving a mask on the background.
            height, width = gray.shape[:2]
            visible_left = max(0, next_box[0])
            visible_top = max(0, next_box[1])
            visible_right = min(width, next_box[0] + next_box[2])
            visible_bottom = min(height, next_box[1] + next_box[3])
            visible_area = max(0, visible_right - visible_left) * max(0, visible_bottom - visible_top)
            if visible_area < 0.30 * max(1, w * h):
                continue
            self._face_boxes[index] = next_box
            flow_ok[index] = True
            landmarks = self._face_landmarks[index] if index < len(self._face_landmarks) else None
            if landmarks is not None:
                self._face_landmarks[index] = landmarks + np.asarray([dx, dy], dtype=np.float32)
        return flow_ok

    def _merge_person_tracks(self, current: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        """Keep a person mask stable through short HOG misses.

        Person boxes expire after two consecutive misses.  That bridge removes
        single-frame flicker while keeping an exiting person from leaving a
        stale mask on the background.
        """
        previous = list(self._person_boxes)
        previous_misses = list(self._person_miss_counts)
        if not previous:
            self._person_miss_counts = [0] * len(current)
            self._person_track_ids, self._next_track_id = _assign_stable_ids(
                [], [], current, self._next_track_id, minimum_iou=0.08
            )
            return list(current)
        candidates = sorted(
            ((_iou(old, new), old_i, new_i)
             for old_i, old in enumerate(previous)
             for new_i, new in enumerate(current)),
            reverse=True,
        )
        matched_old: set[int] = set()
        matched_new: set[int] = set()
        pairs: dict[int, int] = {}
        for overlap, old_i, new_i in candidates:
            if not _boxes_match(previous[old_i], current[new_i], 0.06) or old_i in matched_old or new_i in matched_new:
                continue
            matched_old.add(old_i)
            matched_new.add(new_i)
            pairs[old_i] = new_i
        merged: list[tuple[int, int, int, int]] = []
        misses: list[int] = []
        for old_i, old in enumerate(previous):
            if old_i in pairs:
                merged.append(_smooth_boxes([old], [current[pairs[old_i]]])[0])
                misses.append(0)
            elif old_i < len(previous_misses) and previous_misses[old_i] < 2:
                merged.append(old)
                misses.append(previous_misses[old_i] + 1)
        for new_i, new in enumerate(current):
            if new_i not in matched_new:
                merged.append(new)
                misses.append(0)
        old_ids = list(self._person_track_ids)
        self._person_track_ids, self._next_track_id = _assign_stable_ids(
            previous, old_ids, merged, self._next_track_id, minimum_iou=0.08
        )
        self._person_miss_counts = misses
        return merged

    def _merge_eye_boxes(
        self,
        current: dict[int, tuple[tuple[int, int, int, int], ...]],
        faces: Sequence[Sequence[int]],
    ) -> dict[int, tuple[tuple[int, int, int, int], ...]]:
        """Smooth eye fallback boxes and bridge one detector miss per face."""
        merged: dict[int, tuple[tuple[int, int, int, int], ...]] = {}
        for index in range(len(faces)):
            boxes = current.get(index, ())
            if boxes:
                merged[index] = boxes
                self._eye_miss_counts[index] = 0
                continue
            previous = self._eye_boxes.get(index, ())
            misses = self._eye_miss_counts.get(index, 0)
            if previous and misses < 1:
                merged[index] = previous
                self._eye_miss_counts[index] = misses + 1
            else:
                self._eye_miss_counts.pop(index, None)
        self._eye_miss_counts = {
            index: count for index, count in self._eye_miss_counts.items() if index < len(faces)
        }
        return merged

    def _detect_people(self, frame: np.ndarray, face_boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        # HOG is only run on a reduced frame and only at the configured interval.
        small, scale = self._detect_scale(frame, max_width=640)
        found: list[tuple[int, int, int, int]] = []
        height, width = frame.shape[:2]
        if self.person_detector is not None:
            try:
                for result in self.person_detector.infer(frame):
                    score = float(result[-1])
                    if score < 0.25:
                        continue
                    x1, y1, x2, y2 = (float(value) for value in result[:4])
                    box = _clip_box((round(x1), round(y1), round(x2 - x1), round(y2 - y1)), width, height)
                    if box is None:
                        continue
                    x, y, w, h = box
                    if h < 1.5 * max(8, w * 0.35):
                        continue
                    found.append(box)
            except (cv2.error, ValueError, TypeError):
                pass
        try:
            # The OpenCV default people detector returns useful boxes above
            # roughly 0.5.  Its low-score tail is prone to firing on cars and
            # storefronts, so keep the conservative threshold and let the
            # face-based fallback cover partially visible people.
            hog_threshold = float(os.environ.get("FACE_MOSAIC_PERSON_HOG_THRESHOLD", "0.50"))
            boxes, _weights = self.hog.detectMultiScale(
                small, hitThreshold=hog_threshold, winStride=(8, 8), padding=(8, 8), scale=1.05
            )
            if scale != 1.0:
                boxes = [(round(x / scale), round(y / scale), round(w / scale), round(h / scale)) for x, y, w, h in boxes]
            found.extend(box for raw in boxes if (box := _clip_box(raw, width, height)) is not None)
        except cv2.error:
            # Some OpenCV builds omit the optimized HOG backend. The face-based
            # fallback still provides a useful full-person anonymisation region.
            found = []

        # HOG can miss small or partially occluded bodies even when YuNet has
        # a solid face detection. Add a conservative body region for every
        # uncovered face, so full-person mode never silently leaves a detected
        # face untouched.
        height, width = frame.shape[:2]
        cleaned: list[tuple[int, int, int, int]] = []
        for person in found:
            px, py, pw, ph = person
            replace_with_face_fallback = False
            for fx, fy, fw, fh in face_boxes:
                centre_x, centre_y = fx + fw / 2, fy + fh / 2
                if px <= centre_x <= px + pw and py <= centre_y <= py + ph:
                    if pw * ph < 2.0 * fw * fh or ph < 2.0 * fh:
                        replace_with_face_fallback = True
                        break
            if not replace_with_face_fallback:
                cleaned.append(person)
        found = cleaned
        for x, y, w, h in face_boxes:
            centre_x, centre_y = x + w / 2, y + h / 2
            covered = any(
                px <= centre_x <= px + pw
                and py <= centre_y <= py + ph
                and pw * ph >= 2.0 * w * h
                and ph >= 2.0 * h
                for px, py, pw, ph in found
            )
            if covered:
                continue
            # Approximate shoulders, torso and legs around a face when HOG has
            # no reliable full-body hit.  The vertical margin is deliberately
            # generous for yoga, seated and cropped poses.  It is anchored to
            # a confirmed face, so it does not create standalone background
            # masks.
            fallback_height = float(os.environ.get("FACE_MOSAIC_PERSON_FALLBACK_HEIGHT", "6.0"))
            raw = (x - round(0.70 * w), y - round(0.05 * h), round(2.4 * w), round(fallback_height * h))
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
                roi, scaleFactor=1.08, minNeighbors=5, minSize=(max(8, w // 10), max(6, h // 14))
            )
            absolute: list[tuple[int, int, int, int]] = []
            for ex, ey, ew, eh in eyes:
                # Ignore eyebrows, cheeks and duplicate detections outside the eye band.
                if ey > upper_h * 0.72 or ey + eh < upper_h * 0.18:
                    continue
                absolute.append((x + ex, y + ey, ew, eh))
            absolute.sort(key=lambda box: box[0])
            if len(absolute) >= 2:
                left, right = absolute[0], absolute[1]
                centre_gap = abs((left[1] + left[3] / 2) - (right[1] + right[3] / 2))
                horizontal_gap = (right[0] + right[2] / 2) - (left[0] + left[2] / 2)
                if centre_gap > 0.35 * h or horizontal_gap < 0.12 * w:
                    absolute = []
            results[index] = tuple(absolute[:2])
        return results

    @staticmethod
    def _landmarks_are_plausible(face: Sequence[int], landmarks: np.ndarray | None) -> bool:
        if landmarks is None or len(landmarks) < 2:
            return False
        x, y, w, h = (float(value) for value in face)
        left_eye, right_eye = landmarks[0], landmarks[1]
        tolerance_x = 0.12 * w
        if not (x - tolerance_x <= left_eye[0] <= x + w + tolerance_x and x - tolerance_x <= right_eye[0] <= x + w + tolerance_x):
            return False
        if not (y + 0.08 * h <= left_eye[1] <= y + 0.84 * h and y + 0.08 * h <= right_eye[1] <= y + 0.84 * h):
            return False
        distance = float(np.linalg.norm(right_eye - left_eye))
        return 0.12 * w <= distance <= 1.15 * w and abs(float(right_eye[1] - left_eye[1])) <= 0.50 * h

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

    @staticmethod
    def _eye_min_face_score() -> float:
        try:
            return max(0.20, min(0.80, float(os.environ.get("FACE_MOSAIC_EYE_MIN_SCORE", "0.32"))))
        except ValueError:
            return 0.32

    def _eye_track_score(self, index: int, score: float) -> float:
        track_id = self._face_track_ids[index] if index < len(self._face_track_ids) else index
        track_id = int(track_id)
        if self._face_track_score_frame.get(track_id) == self._frame_index:
            return self._face_track_effective_scores.get(track_id, max(0.0, float(score)))
        current = max(0.0, float(score))
        previous = max(0.0, float(self._face_track_effective_scores.get(track_id, 0.0)))
        # Keep a short confidence memory so an occluded or motion-blurred eye
        # bar does not disappear when one detector update is weak.  The score
        # still decays on every frame and is removed with the track, so a face
        # leaving the image cannot leave a permanent mask behind.
        effective = max(current, previous * 0.90)
        self._face_track_effective_scores[track_id] = effective
        self._face_track_score_frame[track_id] = self._frame_index
        return effective

    @staticmethod
    def _eye_landmark_evidence(frame: np.ndarray, face: Sequence[int], landmarks: np.ndarray | None) -> bool:
        if landmarks is None or len(landmarks) < 2:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _x, _y, width, height = (int(value) for value in face)
        radius = max(2, round(min(width, height) * 0.10))
        for point in landmarks[:2]:
            cx, cy = int(round(float(point[0]))), int(round(float(point[1])))
            patch = gray[max(0, cy - radius):cy + radius + 1, max(0, cx - radius):cx + radius + 1]
            if patch.size == 0:
                continue
            dark_ratio = float((patch < 80).mean())
            variance = float(patch.var())
            if (dark_ratio >= 0.08 and variance >= 90.0) or (dark_ratio >= 0.02 and variance >= 180.0):
                return True
        return False

    def _eye_candidate_allowed(self, face: Sequence[int], score: float, evidence: bool) -> bool:
        minimum = self._eye_min_face_score()
        if score >= minimum:
            return True
        # Large low-confidence boxes are the common false-positive shape in
        # operating-room scenes, where a mannequin or equipment surface can
        # resemble a face. Small low-confidence faces remain eligible because
        # they are often real people in the background and need coverage.
        area = max(0, int(face[2])) * max(0, int(face[3]))
        return area < 1800 or evidence

    def _render_current_regions(self, output: np.ndarray, config: ProcessingConfig) -> np.ndarray:
        """Apply the already-tracked regions without invoking a detector.

        Preview playback uses this lightweight path between detector updates.
        It keeps the decoded source frames flowing while sparse optical flow
        updates the current boxes.  Export continues to use :meth:`process`,
        so the quality and detection policy of the final file are unchanged.
        """
        if config.mode is EffectMode.PERSON:
            for box in self._person_boxes:
                if not self._is_excluded(box, output.shape, config.excluded_points):
                    self._pixelate(output, box, config.block_size)
                if config.draw_boxes:
                    self._draw_box(output, box, (72, 196, 255))
            return output
        if config.mode is EffectMode.EYES:
            for index, face in enumerate(self._face_boxes):
                if self._is_excluded(face, output.shape, config.excluded_points):
                    continue
                landmarks = self._face_landmarks[index] if index < len(self._face_landmarks) else None
                score = self._face_scores[index] if index < len(self._face_scores) else 0.0
                track_score = self._eye_track_score(index, score)
                evidence = self._eye_evidence[index] if index < len(self._eye_evidence) else False
                candidate_allowed = self._eye_candidate_allowed(face, track_score, evidence)
                if candidate_allowed and self._landmarks_are_plausible(face, landmarks):
                    polygon = _eye_bar_polygon(face, landmarks)
                    cv2.fillConvexPoly(output, polygon, (255, 255, 255))
                    cv2.polylines(output, [polygon], True, (220, 220, 220), 1, cv2.LINE_AA)
                else:
                    eyes = self._eye_boxes.get(index, ())
                    if len(eyes) >= 2:
                        left = min(eye[0] for eye in eyes)
                        top = min(eye[1] for eye in eyes)
                        right = max(eye[0] + eye[2] for eye in eyes)
                        bottom = max(eye[1] + eye[3] for eye in eyes)
                        pad_x, pad_y = round((right - left) * 0.12), round((bottom - top) * 0.55)
                        x, y, w, h = left - pad_x, top - pad_y, right - left + pad_x * 2, bottom - top + pad_y * 2
                    elif candidate_allowed:
                        x, y, w, h = face
                        x, y, w, h = x + round(w * 0.12), y + round(h * 0.30), round(w * 0.76), round(h * 0.19)
                    else:
                        continue
                    clipped = _clip_box((x, y, w, h), output.shape[1], output.shape[0])
                    if clipped is not None:
                        bx, by, bw, bh = clipped
                        cv2.rectangle(output, (bx, by), (bx + bw, by + bh), (255, 255, 255), -1)
                        cv2.rectangle(output, (bx, by), (bx + bw, by + bh), (220, 220, 220), 1)
                if config.draw_boxes:
                    self._draw_box(output, face, (72, 196, 255))
            return output
        for face in self._face_boxes:
            if not self._is_excluded(face, output.shape, config.excluded_points):
                mask_box = _expand_box(face, output.shape[1], output.shape[0], margin=0.35)
                if mask_box is not None:
                    self._pixelate(output, mask_box, config.block_size)
            if config.draw_boxes:
                self._draw_box(output, face, (72, 196, 255))
        return output

    def render_tracked(
        self,
        frame: np.ndarray,
        config: ProcessingConfig,
        *,
        update_flow: bool = True,
    ) -> np.ndarray:
        """Render a frame using tracked regions and no DNN/Haar inference.

        This is deliberately a preview-only fast path.  Optical flow keeps
        the boxes moving on every decoded frame, while the next detector pass
        refreshes them and rejects stale tracks.  It avoids the visible jumps
        caused by waiting for a full detector inference before displaying the
        next source frame.  At 2x and 3x playback the caller may skip one flow
        calculation between frames.  The last confirmed region is still drawn
        on that frame, and the last flow gray image is kept until the next
        flow step so the displacement remains local and stable.
        """
        if frame is None or frame.size == 0:
            return frame
        output = frame.copy()
        # Grayscale conversion is only needed on a flow step.  Fast playback
        # deliberately leaves a few intermediate frames on the last confirmed
        # region, so avoiding that conversion keeps those frames inexpensive.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if update_flow else None
        if self._face_boxes and update_flow and gray is not None:
            self._face_flow_ok = self._track_boxes_with_optical_flow(gray)
        self._frame_index += 1
        if gray is not None:
            self._previous_gray = gray
        return self._render_current_regions(output, config)

    def privacy_regions(self, frame_shape: Sequence[int], config: ProcessingConfig) -> list[dict]:
        """Return the regions used by the current frame's privacy effect.

        The preview and final export still use :meth:`process` as their fast
        rendering path.  This companion method exposes the exact regions after
        tracking so a draft package can be corrected frame by frame in another
        tool and rendered again without running the detector a second time.
        Coordinates are pixel coordinates in the source frame.
        """
        height, width = int(frame_shape[0]), int(frame_shape[1])
        regions: list[dict] = []
        if config.mode is EffectMode.PERSON:
            for index, box in enumerate(self._person_boxes):
                if self._is_excluded(box, frame_shape, config.excluded_points):
                    continue
                clipped = _clip_box(box, width, height)
                if clipped is not None:
                    track_id = self._person_track_ids[index] if index < len(self._person_track_ids) else index
                    regions.append({"id": f"person-{track_id}", "track_id": int(track_id), "kind": "pixelate", "target": "person", "box": list(clipped)})
            return regions
        if config.mode is EffectMode.EYES:
            for index, face in enumerate(self._face_boxes):
                if self._is_excluded(face, frame_shape, config.excluded_points):
                    continue
                landmarks = self._face_landmarks[index] if index < len(self._face_landmarks) else None
                score = self._face_scores[index] if index < len(self._face_scores) else 0.0
                track_score = self._eye_track_score(index, score)
                evidence = self._eye_evidence[index] if index < len(self._eye_evidence) else False
                candidate_allowed = self._eye_candidate_allowed(face, track_score, evidence)
                if candidate_allowed and self._landmarks_are_plausible(face, landmarks):
                    polygon = _eye_bar_polygon(face, landmarks)
                    track_id = self._face_track_ids[index] if index < len(self._face_track_ids) else index
                    regions.append({"id": f"eyes-{track_id}", "track_id": int(track_id), "kind": "white_bar", "target": "eyes", "points": polygon.tolist()})
                    continue
                eyes = self._eye_boxes.get(index, ())
                if len(eyes) >= 2:
                    left = min(eye[0] for eye in eyes)
                    top = min(eye[1] for eye in eyes)
                    right = max(eye[0] + eye[2] for eye in eyes)
                    bottom = max(eye[1] + eye[3] for eye in eyes)
                    pad_x, pad_y = round((right - left) * 0.12), round((bottom - top) * 0.55)
                    box = (left - pad_x, top - pad_y, right - left + pad_x * 2, bottom - top + pad_y * 2)
                elif candidate_allowed:
                    x, y, w, h = face
                    box = (x + round(w * 0.12), y + round(h * 0.30), round(w * 0.76), round(h * 0.19))
                else:
                    continue
                clipped = _clip_box(box, width, height)
                if clipped is not None:
                    track_id = self._face_track_ids[index] if index < len(self._face_track_ids) else index
                    regions.append({"id": f"eyes-{track_id}", "track_id": int(track_id), "kind": "white_bar", "target": "eyes", "box": list(clipped)})
            return regions
        for index, face in enumerate(self._face_boxes):
            if self._is_excluded(face, frame_shape, config.excluded_points):
                continue
            mask_box = _expand_box(face, width, height, margin=0.35)
            if mask_box is not None:
                track_id = self._face_track_ids[index] if index < len(self._face_track_ids) else index
                regions.append({"id": f"face-{track_id}", "track_id": int(track_id), "kind": "pixelate", "target": "face", "box": list(mask_box)})
        return regions

    def process(self, frame: np.ndarray, config: ProcessingConfig) -> np.ndarray:
        """Return an anonymised copy of ``frame`` in BGR order."""
        if frame is None or frame.size == 0:
            return frame
        output = frame.copy()
        interval = max(1, int(config.detection_interval))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        should_detect = (
            self._frame_index % interval == 0
            or not self._face_boxes
        )
        if should_detect:
            current_faces, current_landmarks, current_scores = self._detect_faces(frame, config.high_recall)
            previous_face_boxes = list(self._face_boxes)
            previous_face_ids = list(self._face_track_ids)
            # A detector result is the authoritative position on a detection
            # frame. Keeping this merge stationary avoids accumulating a
            # second, drifting copy of every face. Optical flow is applied
            # below only to tracks that were actually missed.
            self._face_flow_ok = [True] * len(self._face_boxes)
            self._face_boxes, self._face_landmarks, self._face_scores, self._face_miss_counts = self._merge_face_tracks(
                current_faces,
                current_landmarks,
                current_scores,
                # Keep a short flow bridge for an occluded face even while
                # other faces remain visible. Flow validity removes stale
                # tracks when a target leaves or is replaced by background.
                # Keep a validated face alive through several consecutive
                # low-confidence frames.  The optical-flow validity check
                # below still removes a track when the image content no
                # longer follows the person, so this bridge targets real
                # occlusion and motion blur instead of leaving a static mask.
                max_missed_detections=6 if config.detection_interval <= 1 else max(2, interval),
            )
            self._face_track_ids, self._next_track_id = _assign_stable_ids(
                previous_face_boxes,
                previous_face_ids,
                self._face_boxes,
                self._next_track_id,
                minimum_iou=0.10,
            )
            self._face_flow_ok = [True] * len(self._face_boxes)
            missed_indices = [index for index, misses in enumerate(self._face_miss_counts) if misses > 0]
            if missed_indices:
                flow_ok = self._track_boxes_with_optical_flow(gray, missed_indices)
                # The first miss is bridged. Later misses remain only while
                # optical flow still sees the same target.
                keep = [index for index, misses in enumerate(self._face_miss_counts)
                        if misses <= 1 or flow_ok[index]]
                self._face_boxes = [self._face_boxes[index] for index in keep]
                self._face_landmarks = [self._face_landmarks[index] for index in keep]
                self._face_scores = [self._face_scores[index] for index in keep]
                self._face_miss_counts = [self._face_miss_counts[index] for index in keep]
                self._face_flow_ok = [flow_ok[index] for index in keep]
                self._face_track_ids = [self._face_track_ids[index] for index in keep]
            self._face_missed_detections = 0 if current_faces else self._face_missed_detections + 1
            if not current_faces and not self._face_boxes:
                self._face_landmarks = []
                self._face_scores = []
                self._face_miss_counts = []
                self._face_track_ids = []
            if config.mode is EffectMode.PERSON:
                self._person_boxes = self._merge_person_tracks(self._detect_people(frame, self._face_boxes))
            if config.mode is EffectMode.EYES:
                self._eye_boxes = self._merge_eye_boxes(self._detect_eyes(frame, self._face_boxes), self._face_boxes)
        else:
            self._face_flow_ok = self._track_boxes_with_optical_flow(gray)
        self._eye_evidence = []
        for index, face in enumerate(self._face_boxes):
            landmarks = self._face_landmarks[index] if index < len(self._face_landmarks) else None
            evidence = self._eye_landmark_evidence(frame, face, landmarks)
            score = self._face_scores[index] if index < len(self._face_scores) else 0.0
            if score < 0.38 and not self._low_face_has_person_context(frame, face, score):
                evidence = False
            self._eye_evidence.append(evidence)
        self._frame_index += 1
        self._previous_gray = gray

        return self._render_current_regions(output, config)




