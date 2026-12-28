import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from face_mosaic_studio.draft import (
    _alpha_overlay_frame,
    _build_fcpxml,
    _editable_patch_bounds,
    _media_duration_seconds,
    _opaque_patch_frame,
    render_mask,
    render_regions,
)


class DraftTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffprobe"), "ffprobe is required for media-duration probing")
    def test_media_duration_seconds_reads_video_clock(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "clock.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
            if not writer.isOpened():
                self.skipTest("OpenCV MP4 writer is unavailable")
            for _ in range(10):
                writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
            writer.release()
            duration = _media_duration_seconds(path)
            self.assertIsNotNone(duration)
            self.assertAlmostEqual(float(duration), 1.0, delta=0.08)

    def test_pixelate_region_changes_only_target(self):
        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        frame[:, :] = (20, 40, 60)
        frame[10:20, 10:20] = (255, 255, 255)
        result = render_regions(frame, [{"kind": "pixelate", "box": [8, 8, 16, 16]}], block_size=6)
        self.assertEqual(result.shape, frame.shape)
        self.assertTrue(np.any(result[8:24, 8:24] != frame[8:24, 8:24]))
        self.assertTrue(np.array_equal(result[0:5], frame[0:5]))

    def test_white_bar_and_mask_are_editable_regions(self):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        region = {"kind": "white_bar", "points": [[10, 10], [30, 10], [30, 15], [10, 15]]}
        result = render_regions(frame, [region])
        mask = render_mask(frame.shape, [region])
        self.assertEqual(tuple(result[12, 20]), (255, 255, 255))
        self.assertEqual(tuple(mask[12, 20]), (255, 255, 255))
        self.assertEqual(tuple(mask[0, 0]), (0, 0, 0))

    def test_fcpxml_contains_original_and_preview_assets(self):
        xml = _build_fcpxml("original.mp4", 1280, 720, 30, 2.0, ["face-0.mov"])
        self.assertIn("original.mp4", xml)
        self.assertIn("mosaic_preview.mp4", xml)
        self.assertIn("editable_overlays/face-0.mov", xml)

    def test_fcpxml_places_opaque_patch_at_source_origin(self):
        xml = _build_fcpxml(
            "original.mp4",
            1280,
            720,
            30,
            2.0,
            [{"file": "media/editable_overlays/face-0.mov", "canvas_origin": [100, 120], "canvas_size": [80, 60]}],
        )
        self.assertIn('width="80" height="60"', xml)
        self.assertIn("adjust-transform", xml)
        self.assertIn('src="file:///media/editable_overlays/face-0.mov"', xml)

    def test_opaque_patch_keeps_source_pixels_outside_effect(self):
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        frame[:, :] = (20, 40, 60)
        for row in range(20, 35):
            for column in range(30, 45):
                frame[row, column] = (row * 5 % 256, column * 7 % 256, (row + column) * 9 % 256)
        region = {"kind": "pixelate", "box": [28, 18, 20, 20]}
        crop = _editable_patch_bounds({0: region}, (80, 60), margin=4)
        self.assertEqual(crop, (24, 14, 28, 28))
        patch = _opaque_patch_frame(frame, region, crop, block_size=6)
        self.assertEqual(patch.shape, (28, 28, 3))
        self.assertTrue(np.array_equal(patch[0, 0], frame[14, 24]))
        self.assertTrue(np.any(patch != frame[14:42, 24:52]))

    def test_editable_overlay_has_alpha_outside_one_region(self):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        frame[10:20, 10:20] = (20, 80, 160)
        overlay = _alpha_overlay_frame(frame, {"id": "face-0", "kind": "pixelate", "box": [8, 8, 16, 16]})
        self.assertEqual(overlay.shape, (32, 48, 4))
        self.assertEqual(int(overlay[0, 0, 3]), 0)
        self.assertEqual(int(overlay[12, 12, 3]), 255)
        self.assertTrue(np.any(overlay[8:24, 8:24, :3] != 0))



if __name__ == "__main__":
    unittest.main()
