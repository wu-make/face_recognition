import unittest

import numpy as np

try:
    from face_mosaic_studio.processor import EffectMode, MosaicProcessor, ProcessingConfig, _expand_box, _eye_bar_polygon, _tracks_are_duplicate
except ModuleNotFoundError:
    from processor import EffectMode, MosaicProcessor, ProcessingConfig, _expand_box, _eye_bar_polygon, _tracks_are_duplicate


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

    def test_matched_track_is_not_added_twice(self):
        processor = MosaicProcessor()
        processor._face_boxes = [(40, 40, 30, 30)]
        processor._face_landmarks = [None]
        processor._face_scores = [0.8]
        processor._face_miss_counts = [0]
        processor._face_flow_ok = [True]
        processor._face_track_ids = [1]
        processor._face_track_effective_scores = {1: 0.8}
        boxes, _landmarks, _scores, misses = processor._merge_face_tracks(
            [(42, 42, 30, 30)], [None], [0.75], max_missed_detections=3
        )
        self.assertEqual(boxes, [(41, 41, 30, 30)])
        self.assertEqual(misses, [0])

    def test_vertical_split_tracks_are_deduplicated_but_adjacent_faces_remain(self):
        self.assertTrue(_tracks_are_duplicate((779, 159, 26, 28), (787, 182, 27, 42)))
        self.assertFalse(_tracks_are_duplicate((700, 160, 30, 36), (740, 160, 30, 36)))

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

    def test_strong_yunet_confirmation_keeps_occluded_masked_face(self):
        class FakeScrfd:
            def detect(self, *_args, **_kwargs):
                return [(740, 180, 38, 36)], [np.asarray(
                    [[752, 194], [760, 194], [756, 203], [752, 210], [760, 210]], dtype=np.float32
                )], [0.44]

        processor = MosaicProcessor()
        processor.scrfd = FakeScrfd()
        processor.yunet = object()
        processor._run_yunet = lambda *_args, **_kwargs: (
            [(741, 181, 36, 35)],
            [np.asarray([[753, 195], [761, 195], [757, 204], [753, 211], [761, 211]], dtype=np.float32)],
            [0.82],
        )
        processor._low_face_has_person_context = lambda *_args, **_kwargs: False
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((360, 960, 3), dtype=np.uint8), high_recall=True
        )
        self.assertEqual(boxes, [(740, 180, 38, 36)])
        self.assertEqual(scores, [0.44])

    def test_body_supported_large_scrfd_face_survives_yunet_miss(self):
        class FakeScrfd:
            def detect(self, *_args, **_kwargs):
                return [(740, 180, 203, 227)], [np.asarray(
                    [[790, 235], [850, 235], [820, 275], [800, 325], [845, 325]], dtype=np.float32
                )], [0.47]

        processor = MosaicProcessor()
        processor.scrfd = FakeScrfd()
        processor.yunet = object()
        processor._run_yunet = lambda *_args, **_kwargs: ([], [], [])
        processor._low_face_has_person_context = lambda *_args, **_kwargs: True
        processor._candidate_in_screen_content = lambda *_args, **_kwargs: False
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((720, 1280, 3), dtype=np.uint8), high_recall=True
        )
        self.assertEqual(boxes, [(740, 180, 203, 227)])
        self.assertEqual(scores, [0.47])

    def test_validated_low_score_track_survives_longer_occlusion_bridge(self):
        processor = MosaicProcessor()
        processor._face_boxes = [(40, 40, 30, 30)]
        processor._face_landmarks = [None]
        processor._face_scores = [0.30]
        processor._face_miss_counts = [3]
        processor._face_flow_ok = [True]
        processor._face_track_ids = [1]
        boxes, _landmarks, _scores, misses = processor._merge_face_tracks(
            [], [], [], max_missed_detections=6
        )
        self.assertEqual(boxes, [(40, 40, 30, 30)])
        self.assertEqual(misses, [4])

    def test_low_threshold_refresh_deduplicates_shifted_candidates(self):
        class FakeScrfd:
            def detect(self, _frame, score_threshold=0.25, **_kwargs):
                if score_threshold > 0.10:
                    return [], [], []
                points = np.asarray(
                    [[760, 199], [772, 199], [766, 207], [760, 214], [772, 214]],
                    dtype=np.float32,
                )
                return (
                    [(767, 162, 37, 35), (767, 182, 35, 36), (752, 193, 39, 35)],
                    [points, points, points],
                    [0.247, 0.234, 0.128],
                )

        processor = MosaicProcessor()
        processor.scrfd = FakeScrfd()
        processor.yunet = object()
        processor._run_yunet = lambda *_args, **_kwargs: ([], [], [])
        processor._landmarks_are_plausible = lambda *_args, **_kwargs: True
        processor._face_boxes = [(756, 191, 38, 36)]
        processor._face_landmarks = [None]
        processor._face_scores = [0.44]
        boxes, _landmarks, _scores = processor._detect_faces(
            np.zeros((360, 960, 3), dtype=np.uint8), high_recall=True
        )
        self.assertEqual(len(boxes), 1)
        self.assertLess(abs(boxes[0][1] - 193), 4)

    def test_body_context_only_accepts_face_in_upper_half_of_person_box(self):
        processor = MosaicProcessor()
        processor._person_verifier_boxes = [(100, 40, 120, 240)]
        processor._person_verifier_frame = processor._frame_index
        frame = np.zeros((360, 360, 3), dtype=np.uint8)
        self.assertTrue(processor._low_face_has_person_context(frame, (130, 70, 35, 45)))
        self.assertFalse(processor._low_face_has_person_context(frame, (130, 245, 35, 45)))

    def test_person_keypoint_rescues_cropped_face_in_front_of_poster(self):
        processor = MosaicProcessor()
        processor._person_verifier_boxes = [(640, 120, 384, 384)]
        processor._person_verifier_keypoints = [((910.0, 300.0),)]
        processor._person_verifier_scores = [0.32]
        processor._person_verifier_frame = processor._frame_index
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertTrue(processor._low_face_has_person_context(frame, (875, 270, 42, 62), 0.44))

    def test_extreme_edge_low_score_face_is_kept_from_low_scrfd_pass(self):
        class FakeScrfd:
            def detect(self, _frame, score_threshold=0.25, **_kwargs):
                if score_threshold > 0.10:
                    return [], [], []
                points = np.asarray(
                    [[1260, 175], [1270, 176], [1263, 184], [1261, 192], [1269, 193]],
                    dtype=np.float32,
                )
                return ([(1255, 158, 25, 46)], [points], [0.10])

        processor = MosaicProcessor()
        processor.scrfd = FakeScrfd()
        processor.yunet = object()
        processor._run_yunet = lambda *_args, **_kwargs: ([], [], [])
        processor._landmarks_are_plausible = lambda *_args, **_kwargs: True
        processor._pending_low_faces = [
            {"box": (1255, 158, 25, 46), "hits": 2, "last_frame": 0, "edge": True}
        ]
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((720, 1280, 3), dtype=np.uint8), high_recall=True
        )
        self.assertEqual(len(boxes), 1)
        self.assertGreaterEqual(boxes[0][0] + boxes[0][2], 1279)
        self.assertEqual(len(scores), 1)

    def test_extreme_edge_cluster_is_kept_on_first_frame(self):
        class FakeScrfd:
            def detect(self, _frame, score_threshold=0.25, **_kwargs):
                if score_threshold > 0.10:
                    return [], [], []
                points_a = np.asarray(
                    [[1260, 175], [1270, 176], [1263, 184], [1261, 192], [1269, 193]],
                    dtype=np.float32,
                )
                points_b = np.asarray(
                    [[1257, 145], [1265, 147], [1258, 153], [1255, 159], [1262, 160]],
                    dtype=np.float32,
                )
                return ([(1255, 158, 25, 46), (1251, 130, 26, 39)], [points_a, points_b], [0.10, 0.08])

        processor = MosaicProcessor()
        processor.scrfd = FakeScrfd()
        processor.yunet = object()
        processor._run_yunet = lambda *_args, **_kwargs: ([], [], [])
        processor._landmarks_are_plausible = lambda *_args, **_kwargs: True
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((720, 1280, 3), dtype=np.uint8), high_recall=True
        )
        self.assertEqual(len(boxes), 1)
        self.assertGreaterEqual(boxes[0][0] + boxes[0][2], 1279)
        self.assertEqual(len(scores), 1)

    def test_face_privacy_region_keeps_covering_margin(self):
        processor = MosaicProcessor()
        processor._face_boxes = [(100, 100, 50, 60)]
        processor._face_scores = [0.80]
        from face_mosaic_studio.processor import EffectMode, ProcessingConfig

        regions = processor.privacy_regions(
            (400, 500, 3), ProcessingConfig(mode=EffectMode.FACE)
        )
        self.assertEqual(regions[0]["box"], [82, 79, 86, 102])

    def test_medium_yunet_patch_without_body_or_eye_pair_is_filtered(self):
        class EmptyScrfd:
            def detect(self, *_args, **_kwargs):
                return [], [], []

        processor = MosaicProcessor()
        processor.scrfd = EmptyScrfd()
        processor.yunet = object()
        processor._run_yunet = lambda *_args, **_kwargs: (
            [(180, 120, 140, 160)],
            [np.asarray([[210, 150], [270, 150], [240, 190], [215, 235], [265, 235]], dtype=np.float32)],
            [0.82],
        )
        processor._low_face_has_person_context = lambda *_args, **_kwargs: False
        processor._detect_eyes = lambda *_args, **_kwargs: {0: ()}
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((360, 480, 3), dtype=np.uint8), high_recall=False
        )
        self.assertEqual(boxes, [])
        self.assertEqual(scores, [])

    def test_tiny_low_score_patch_is_filtered_even_with_body_context(self):
        class EmptyScrfd:
            def detect(self, *_args, **_kwargs):
                return [], [], []

        processor = MosaicProcessor()
        processor.scrfd = EmptyScrfd()
        processor.yunet = object()
        processor._run_yunet = lambda *_args, **_kwargs: (
            [(240, 180, 18, 24)],
            [np.asarray([[245, 188], [252, 188], [248, 194], [245, 201], [252, 201]], dtype=np.float32)],
            [0.31],
        )
        processor._low_face_has_person_context = lambda *_args, **_kwargs: True
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((360, 640, 3), dtype=np.uint8), high_recall=False
        )
        self.assertEqual(boxes, [])
        self.assertEqual(scores, [])

    def test_screen_content_contour_suppresses_face_shaped_patch(self):
        frame = np.full((360, 480, 3), 180, dtype=np.uint8)
        # A simple monitor/poster bezel. The candidate is deliberately inside
        # the rectangle, while the control candidate is outside it.
        import cv2
        cv2.rectangle(frame, (200, 110), (450, 320), (20, 20, 20), 8)
        cv2.rectangle(frame, (210, 120), (440, 310), (100, 100, 100), -1)
        self.assertTrue(MosaicProcessor._candidate_in_screen_content(frame, (270, 170, 80, 100)))
        self.assertFalse(MosaicProcessor._candidate_in_screen_content(frame, (80, 80, 80, 100)))

    def test_screen_candidate_is_rejected_without_track_context(self):
        class EmptyScrfd:
            def detect(self, *_args, **_kwargs):
                return [], [], []

        processor = MosaicProcessor()
        processor.scrfd = EmptyScrfd()
        processor.yunet = object()
        face = (240, 160, 160, 180)
        processor._run_yunet = lambda *_args, **_kwargs: (
            [face],
            [np.asarray([[280, 210], [350, 210], [315, 250], [285, 290], [345, 290]], dtype=np.float32)],
            [0.68],
        )
        processor._candidate_in_screen_content = lambda *_args, **_kwargs: True
        processor._low_face_has_person_context = lambda *_args, **_kwargs: False
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((360, 480, 3), dtype=np.uint8), high_recall=False
        )
        self.assertEqual(boxes, [])
        self.assertEqual(scores, [])

    def test_edge_face_color_evidence_rejects_back_of_head_patch(self):
        warm = np.zeros((40, 30, 3), dtype=np.uint8)
        warm[:, :] = (80, 100, 150)
        neutral = np.zeros((40, 30, 3), dtype=np.uint8)
        neutral[:, :] = (150, 150, 150)
        self.assertGreaterEqual(
            MosaicProcessor._face_patch_color_evidence(warm, (0, 0, 30, 40)),
            0.03,
        )
        self.assertLess(
            MosaicProcessor._face_patch_color_evidence(neutral, (0, 0, 30, 40)),
            0.03,
        )

    def test_close_up_face_with_two_eye_pair_is_kept_without_body(self):
        class EmptyScrfd:
            def detect(self, *_args, **_kwargs):
                return [], [], []

        processor = MosaicProcessor()
        processor.scrfd = EmptyScrfd()
        processor.yunet = object()
        face = (120, 80, 240, 280)
        processor._run_yunet = lambda *_args, **_kwargs: (
            [face],
            [np.asarray([[180, 170], [300, 170], [240, 220], [185, 290], [295, 290]], dtype=np.float32)],
            [0.79],
        )
        processor._low_face_has_person_context = lambda *_args, **_kwargs: False
        processor._detect_eyes = lambda *_args, **_kwargs: {0: ((170, 160, 30, 20), (285, 160, 30, 20))}
        boxes, _landmarks, scores = processor._detect_faces(
            np.zeros((480, 640, 3), dtype=np.uint8), high_recall=False
        )
        self.assertEqual(boxes, [face])
        self.assertEqual(scores, [0.79])

    def test_split_close_up_face_candidates_merge_into_one_eye_target(self):
        processor = MosaicProcessor()
        boxes = [(80, 100, 500, 570), (470, 85, 445, 535)]
        landmarks = [
            np.asarray([[215, 350], [500, 350], [360, 540], [230, 640], [475, 640]], dtype=np.float32),
            np.asarray([[615, 370], [825, 370], [745, 530], [635, 595], [825, 595]], dtype=np.float32),
        ]
        merged, merged_landmarks, merged_scores = processor._merge_split_face_candidates(
            boxes, landmarks, [0.48, 0.36]
        )
        self.assertEqual(len(merged), 1)
        self.assertGreaterEqual(merged[0][2], 800)
        self.assertEqual(len(merged_landmarks[0]), 5)
        self.assertEqual(merged_scores, [0.48])

    def test_duplicate_face_candidates_are_removed_before_tracking(self):
        processor = MosaicProcessor()
        boxes, landmarks, scores = processor._deduplicate_face_candidates(
            [(100, 80, 200, 240), (105, 85, 198, 238)],
            [None, None],
            [0.60, 0.82],
        )
        self.assertEqual(boxes, [(105, 85, 198, 238)])
        self.assertEqual(landmarks, [None])
        self.assertEqual(scores, [0.82])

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

