import unittest

import numpy as np

try:
    from face_mosaic_studio.processor import EffectMode, MosaicProcessor, ProcessingConfig, _expand_box
except ModuleNotFoundError:
    from processor import EffectMode, MosaicProcessor, ProcessingConfig, _expand_box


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

