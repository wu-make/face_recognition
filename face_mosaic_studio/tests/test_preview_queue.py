import queue
import threading
import unittest

import numpy as np

try:
    from face_mosaic_studio.app import PreviewPacket, PreviewWorker
except ModuleNotFoundError:
    from app import PreviewPacket, PreviewWorker


class PreviewQueueTests(unittest.TestCase):
    def test_seek_packets_keep_order_instead_of_replacing_latest(self):
        worker = object.__new__(PreviewWorker)
        worker.output_queue = queue.Queue(maxsize=4)
        worker.stop_event = threading.Event()
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        for index in range(4):
            worker._put_latest(PreviewPacket(frame, index, is_seek=True))

        self.assertEqual([worker.output_queue.get_nowait().index for _ in range(4)], [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
