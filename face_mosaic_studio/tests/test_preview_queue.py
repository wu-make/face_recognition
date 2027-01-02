import queue
import threading
import unittest
from collections import deque

import numpy as np

try:
    from face_mosaic_studio.app import (
        PreviewPacket,
        PreviewWorker,
        playback_frame_due_seconds,
        playback_frame_index,
        preview_needs_detector,
    )
except ModuleNotFoundError:
    from app import PreviewPacket, PreviewWorker, playback_frame_due_seconds, playback_frame_index, preview_needs_detector


class PreviewQueueTests(unittest.TestCase):
    def test_seek_packets_keep_order_instead_of_replacing_latest(self):
        worker = object.__new__(PreviewWorker)
        worker.output_queue = queue.Queue(maxsize=4)
        worker.stop_event = threading.Event()
        worker.seek_lock = threading.Lock()
        worker.seek_generation = 0
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        for index in range(4):
            worker._put_latest(PreviewPacket(frame, index, is_seek=True))

        self.assertEqual([worker.output_queue.get_nowait().index for _ in range(4)], [0, 1, 2, 3])

    def test_cancelled_inflight_seek_packet_cannot_repaint(self):
        worker = object.__new__(PreviewWorker)
        worker.output_queue = queue.Queue(maxsize=4)
        worker.stop_event = threading.Event()
        worker.seek_lock = threading.Lock()
        worker.seek_generation = 2
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        worker._put_latest(PreviewPacket(frame, 10, is_seek=True, generation=1))

        self.assertTrue(worker.output_queue.empty())

    def test_replacement_seek_clears_stale_packets_and_has_generation(self):
        worker = object.__new__(PreviewWorker)
        worker.output_queue = queue.Queue(maxsize=4)
        worker.seek_lock = threading.Lock()
        worker.seek_targets = deque()
        worker.max_seek_backlog = 16
        worker.seek_generation = 0
        worker.output_queue.put(PreviewPacket(np.zeros((2, 2, 3), dtype=np.uint8), 3))

        first = worker.request_seek(30)
        second = worker.request_seek(90, replace_pending=True)

        self.assertEqual(first, 1)
        self.assertEqual(second, 2)
        self.assertTrue(worker.output_queue.empty())
        self.assertEqual(worker._take_seek(), (90, 2, True, False))

    def test_fast_preview_seek_is_marked_for_drag_rendering(self):
        worker = object.__new__(PreviewWorker)
        worker.output_queue = queue.Queue(maxsize=4)
        worker.seek_lock = threading.Lock()
        worker.seek_targets = deque()
        worker.max_seek_backlog = 16
        worker.seek_generation = 0

        generation = worker.request_seek(120, replace_pending=True, fast_preview=True)

        self.assertEqual(generation, 1)
        self.assertEqual(worker._take_seek(), (120, 1, True, True))

    def test_one_drag_reuses_generation_and_keeps_intermediate_positions(self):
        worker = object.__new__(PreviewWorker)
        worker.output_queue = queue.Queue(maxsize=8)
        worker.seek_lock = threading.Lock()
        worker.seek_targets = deque()
        worker.max_seek_backlog = 16
        worker.seek_generation = 0
        worker.drag_generation = None

        drag_generation = worker.begin_drag_preview()
        self.assertEqual(drag_generation, 1)
        self.assertEqual(worker.request_seek(10, fast_preview=True), drag_generation)
        self.assertEqual(worker.request_seek(20, fast_preview=True), drag_generation)
        self.assertEqual(worker.request_seek(30, fast_preview=True), drag_generation)
        self.assertEqual(
            [worker._take_seek(), worker._take_seek(), worker._take_seek()],
            [(10, 1, False, True), (20, 1, False, True), (30, 1, False, True)],
        )

    def test_release_starts_new_authoritative_generation(self):
        worker = object.__new__(PreviewWorker)
        worker.output_queue = queue.Queue(maxsize=8)
        worker.seek_lock = threading.Lock()
        worker.seek_targets = deque()
        worker.max_seek_backlog = 16
        worker.seek_generation = 0
        worker.drag_generation = None

        worker.begin_drag_preview()
        worker.request_seek(10, fast_preview=True)
        release_generation = worker.request_seek(90, replace_pending=True, fast_preview=False)

        self.assertEqual(release_generation, 2)
        self.assertIsNone(worker.drag_generation)
        self.assertEqual(worker._take_seek(), (90, 2, True, False))


class PlaybackClockTests(unittest.TestCase):
    def test_next_frame_due_uses_source_fps_times_speed(self):
        self.assertAlmostEqual(playback_frame_due_seconds(0, 1, 30.0, 1.0), 1 / 30)
        self.assertAlmostEqual(playback_frame_due_seconds(0, 1, 30.0, 2.0), 1 / 60)
        self.assertAlmostEqual(playback_frame_due_seconds(120, 120, 30.0, 3.0), 0.0)

    def test_wall_clock_uses_source_fps_and_speed(self):
        self.assertEqual(playback_frame_index(0, 1.0, 30.0, 1.0), 30)
        self.assertEqual(playback_frame_index(0, 1.0, 30.0, 2.0), 60)
        self.assertEqual(playback_frame_index(120, 0.5, 30.0, 2.0), 150)

    def test_wall_clock_clamps_speed_and_never_moves_backwards(self):
        self.assertEqual(playback_frame_index(10, -1.0, 30.0, 3.0), 10)
        self.assertEqual(playback_frame_index(10, 1.0, 30.0, 9.0), 100)

    def test_detector_cadence_does_not_force_dnn_for_every_fast_frame(self):
        self.assertFalse(preview_needs_detector(1, 15, 1.0, True, False))
        self.assertFalse(preview_needs_detector(1, 15, 2.0, True, False))
        self.assertTrue(preview_needs_detector(15, 15, 1.0, True, False))
        self.assertTrue(preview_needs_detector(1, 15, 1.0, False, False))
        self.assertTrue(preview_needs_detector(100, 15, 2.0, True, True))


if __name__ == "__main__":
    unittest.main()
