import unittest

import numpy as np

try:
    from face_mosaic_studio.processor import EffectMode, MosaicProcessor, ProcessingConfig, _expand_box, _eye_bar_polygon
except ModuleNotFoundError:
    from processor import EffectMode, MosaicProcessor, ProcessingConfig, _expand_box, _eye_bar_polygon


class ProcessorTests(unittest.TestCase):
    def test_yunet_model_is_loaded_when_present(self):
        processor = MosaicProcessor()
        self.assertIsNotNone(processor.yunet)

    def test_scrfd_model_is_loaded_when_present(self):
        processor = MosaicProcessor()
        self.assertIsNotNone(processor.scrfd)

    def test_processor_preserves_frame_shape_and_dtype(self):
        processor = MosaicProcessor()
        frame = np.zeros((180, 240, 3), dtype=np.uint8)
        result = processor.process(frame, ProcessingConfig(mode=EffectMode.FACE))
        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(result.dtype, frame.dtype)

    def test_excluded_points_are_accepted(self):
        processor = MosaicProcessor()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        result = processor.process(
            frame,
            ProcessingConfig(mode=EffectMode.PERSON, excluded_points=((0.5, 0.5),)),
        )
        self.assertEqual(result.shape, frame.shape)

    def test_privacy_box_has_safety_margin(self):
        self.assertEqual(_expand_box((100, 100, 20, 20), 200, 200, 0.30), (94, 94, 32, 32))

    def test_compact_face_margin_is_available_for_small_faces(self):
        self.assertEqual(_expand_box((100, 100, 20, 20), 200, 200, 0.20), (96, 96, 28, 28))

    def test_eye_bar_stays_inside_small_face_scale(self):
        polygon = _eye_bar_polygon((100, 100, 20, 20), np.asarray([[105, 107], [115, 107]], dtype=np.float32))
        width = int(polygon[:, 0].max() - polygon[:, 0].min() + 1)
        height = int(polygon[:, 1].max() - polygon[:, 1].min() + 1)
        self.assertLessEqual(width, 20)
        self.assertLessEqual(height, 6)

    def test_eye_landmarks_require_face_geometry(self):
        processor = MosaicProcessor()
        valid = np.asarray([[108, 108], [116, 109]], dtype=np.float32)
        invalid = np.asarray([[101, 101], [199, 199]], dtype=np.float32)
        self.assertTrue(processor._landmarks_are_plausible((100, 100, 30, 30), valid))
        self.assertFalse(processor._landmarks_are_plausible((100, 100, 30, 30), invalid))

    def test_short_detector_miss_keeps_flow_valid_track(self):
        processor = MosaicProcessor()
        processor._face_boxes = [(40, 40, 30, 30)]
        processor._face_landmarks = [None]
        processor._face_scores = [0.8]
        processor._face_miss_counts = [0]
        processor._face_flow_ok = [True]
        boxes, _landmarks, _scores, misses = processor._merge_face_tracks([], [], [], max_missed_detections=3)
        self.assertEqual(boxes, [(40, 40, 30, 30)])
        self.assertEqual(misses, [1])

    def test_invalid_flow_track_is_removed_instead_of_lingering(self):
        processor = MosaicProcessor()
        processor._face_boxes = [(40, 40, 30, 30)]
        processor._face_landmarks = [None]
        processor._face_scores = [0.8]
        processor._face_miss_counts = [0]
        processor._face_flow_ok = [False]
        boxes, _landmarks, _scores, _misses = processor._merge_face_tracks([], [], [], max_missed_detections=3)
        self.assertEqual(boxes, [])

    def test_backend_selection_is_cpu_safe_without_cuda(self):
        processor = MosaicProcessor(backend="cpu")
        self.assertEqual(processor.backend, "cpu")

    def test_processing_config_coerces_string_mode(self):
        self.assertIs(ProcessingConfig(mode="eyes").mode, EffectMode.EYES)

    def test_eye_low_confidence_large_false_positive_is_gated(self):
        processor = MosaicProcessor()
        self.assertFalse(processor._eye_candidate_allowed((0, 0, 50, 50), 0.25, False))
        self.assertTrue(processor._eye_candidate_allowed((0, 0, 50, 50), 0.25, True))
        self.assertTrue(processor._eye_candidate_allowed((0, 0, 30, 30), 0.25, False))

    def test_model_negative_does_not_fall_through_to_haar(self):
        class EmptyScrfd:
            def detect(self, *_args, **_kwargs):
                return [], [], []

        class FakeCascade:
            def detectMultiScale(self, *_args, **_kwargs):
                return [(80, 50, 90, 90)]

        processor = MosaicProcessor()
        processor.scrfd = EmptyScrfd()
        processor.yunet = None
        processor.face_cascade = FakeCascade()
        boxes, landmarks, scores = processor._detect_faces(np.zeros((180, 240, 3), dtype=np.uint8))
        self.assertEqual(boxes, [])
        self.assertEqual(landmarks, [])
        self.assertEqual(scores, [])

    def test_medium_unconfirmed_scrfd_box_is_filtered(self):
        class FakeScrfd:
            def detect(self, *_args, **_kwargs):
                return [(100, 80, 30, 30)], [np.asarray([[105, 90], [120, 90], [112, 100], [108, 108], [118, 108]], dtype=np.float32)], [0.30]

        class FakeYuNet:
            def detect(self, _frame):
                return 1, None

        processor = MosaicProcessor()
        processor.scrfd = FakeScrfd()
        processor.yunet = FakeYuNet()
        processor._run_yunet = lambda *_args, **_kwargs: ([], [], [])
        processor._frame_index = 1
        boxes, _landmarks, _scores = processor._detect_faces(np.zeros((180, 240, 3), dtype=np.uint8))
        self.assertEqual(boxes, [])
        processor._frame_index = 2
        boxes, _landmarks, _scores = processor._detect_faces(np.zeros((180, 240, 3), dtype=np.uint8))
        # The default policy stays conservative even after temporal
        # confirmation. Low-score candidates need a person context or an
        # explicit high-recall opt-in before they can create a privacy mask.
        self.assertEqual(boxes, [])

    def test_low_score_large_patch_is_filtered_with_real_people_in_scene(self):
        class FakeScrfd:
            def detect(self, *_args, **_kwargs):
                return [(451, 285, 46, 57)], [np.asarray(
                    [[466.8, 304.3], [474.8, 310.0], [461.0, 313.0],
                     [458.3, 323.5], [464.3, 327.9]], dtype=np.float32
                )], [0.257]

        processor = MosaicProcessor()
        processor.scrfd = FakeScrfd()
        processor.yunet = object()
        processor._run_yunet = lambda *_args, **_kwargs: ([], [], [])
        processor._low_face_has_person_context = lambda *_args, **_kwargs: False
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((720, 1280, 3), dtype=np.uint8), high_recall=True
        )
        self.assertEqual(boxes, [])
        self.assertEqual(scores, [])

    def test_medium_face_candidate_needs_body_context_when_second_model_is_weak(self):
        class FakeScrfd:
            def detect(self, *_args, **_kwargs):
                return [(458, 273, 32, 37)], [np.asarray(
                    [[463.6, 286.0], [474.3, 286.9], [465.5, 294.7],
                     [464.8, 301.2], [472.1, 301.8]], dtype=np.float32
                )], [0.508]

        processor = MosaicProcessor()
        processor.scrfd = FakeScrfd()
        processor.yunet = object()
        processor._run_yunet = lambda *_args, **_kwargs: (
            [(460, 275, 29, 36)],
            [np.asarray([[468, 288], [476, 288], [470, 296], [470, 303], [476, 304]], dtype=np.float32)],
            [0.627],
        )
        processor._low_face_has_person_context = lambda *_args, **_kwargs: False
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((720, 1280, 3), dtype=np.uint8), high_recall=True
        )
        self.assertEqual(boxes, [])
        self.assertEqual(scores, [])

    def test_face_track_ids_survive_detector_reordering(self):
        # Exercise the dependency-free tracker through two synthetic track sets.
        try:
            from face_mosaic_studio.processor import _assign_stable_ids
        except ModuleNotFoundError:
            from processor import _assign_stable_ids
        first, next_id = _assign_stable_ids([], [], [(10, 10, 20, 20), (80, 10, 20, 20)], 1)
        second, _ = _assign_stable_ids(
            [(10, 10, 20, 20), (80, 10, 20, 20)],
            first,
            [(81, 11, 20, 20), (11, 9, 20, 20)],
            next_id,
        )
        self.assertEqual(second, [first[1], first[0]])

    def test_eye_fallback_bridges_one_frame_only(self):
        processor = MosaicProcessor()
        previous = {0: ((20, 20, 8, 5), (32, 20, 8, 5))}
        processor._eye_boxes = previous
        merged = processor._merge_eye_boxes({}, [(10, 10, 40, 40)])
        self.assertEqual(merged, previous)
        processor._eye_boxes = merged
        merged = processor._merge_eye_boxes({}, [(10, 10, 40, 40)])
        self.assertEqual(merged, {})

