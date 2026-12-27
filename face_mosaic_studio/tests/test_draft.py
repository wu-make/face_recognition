import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from face_mosaic_studio.draft import _alpha_overlay_frame, _build_fcpxml, render_mask, render_regions


class DraftTests(unittest.TestCase):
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
