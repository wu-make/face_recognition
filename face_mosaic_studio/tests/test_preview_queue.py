import queue
import threading
import unittest

import numpy as np

try:
    from face_mosaic_studio.app import PreviewPacket, PreviewWorker, playback_frame_index
except ModuleNotFoundError:
    from app import PreviewPacket, PreviewWorker, playback_frame_index


class PreviewQueueTests(unittest.TestCase):
    def test_seek_packets_keep_order_instead_of_replacing_latest(self):
        worker = object.__new__(PreviewWorker)
        worker.output_queue = queue.Queue(maxsize=4)
        worker.stop_event = threading.Event()
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        for index in range(4):
            worker._put_latest(PreviewPacket(frame, index, is_seek=True))

        self.assertEqual([worker.output_queue.get_nowait().index for _ in range(4)], [0, 1, 2, 3])


class PlaybackClockTests(unittest.TestCase):
    def test_wall_clock_uses_source_fps_and_speed(self):
        self.assertEqual(playback_frame_index(0, 1.0, 30.0, 1.0), 30)
        self.assertEqual(playback_frame_index(0, 1.0, 30.0, 2.0), 60)
        self.assertEqual(playback_frame_index(120, 0.5, 30.0, 2.0), 150)

    def test_wall_clock_clamps_speed_and_never_moves_backwards(self):
        self.assertEqual(playback_frame_index(10, -1.0, 30.0, 3.0), 10)
        self.assertEqual(playback_frame_index(10, 1.0, 30.0, 9.0), 100)


if __name__ == "__main__":
    unittest.main()
