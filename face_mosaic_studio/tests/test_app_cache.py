import unittest

import numpy as np

try:
    from face_mosaic_studio.app import PreviewFrameCache
except ModuleNotFoundError:
    from app import PreviewFrameCache


class PreviewCacheTests(unittest.TestCase):
    def test_cache_is_bounded_and_returns_copy(self):
        cache = PreviewFrameCache(capacity=2)
        first = np.full((4, 4, 3), 1, dtype=np.uint8)
        cache.put((0,), first)
        returned = cache.get((0,))
        self.assertIsNotNone(returned)
        returned[0, 0] = 99
        self.assertEqual(int(cache.get((0,))[0, 0, 0]), 1)
        cache.put((1,), first)
        cache.put((2,), first)
        self.assertIsNone(cache.get((0,)))


if __name__ == "__main__":
    unittest.main()
