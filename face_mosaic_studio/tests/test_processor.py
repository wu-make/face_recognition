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

