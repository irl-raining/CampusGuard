"""Live camera: no growing delay, correct times, reconnecting (no GPU, no real camera).
Run from the repo root:  python -m unittest discover tests"""
import os
import sys
import threading
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import live_camera  # noqa: E402
from campusguard_core import FightDetector, Settings  # noqa: E402
from live_camera import CameraError, LiveCamera, parse_address  # noqa: E402


class FakeCapture:
    """Sends pictures at a steady speed; breaks once after `fail_after` pictures."""
    fps, fail_after, opened = 50, None, 0

    def __init__(self):
        type(self).opened += 1
        self.n = 0

    def read(self):
        self.n += 1
        if self.opened == 1 and self.fail_after and self.n > self.fail_after:
            return False, None
        time.sleep(1 / self.fps)
        return True, np.full((4, 4, 3), self.n % 250, np.uint8)

    def release(self):
        pass


class Live(unittest.TestCase):
    def camera(self, **kw):
        fake = type("Fake", (FakeCapture,), kw)
        p = mock.patch.object(live_camera, "_open", lambda address: fake())
        p.start()
        self.addCleanup(p.stop)
        cam = LiveCamera(0).open(measure_s=0.3)
        self.addCleanup(cam.close)
        return cam, fake

    def test_slow_detection_does_not_fall_behind(self):
        cam, _ = self.camera()
        delays, numbers, start = [], [], time.monotonic()
        for idx, _, received in cam.frames():
            delays.append(time.monotonic() - received)
            numbers.append(idx)
            if time.monotonic() - start > 2:
                break
            time.sleep(0.15)                          # detection much slower than the camera
        self.assertLess(max(delays), 0.1)
        self.assertEqual(numbers, sorted(set(numbers)))
        self.assertAlmostEqual(numbers[-1] / cam.fps, 2, delta=0.3)      # numbers follow the clock

    def test_connects_again(self):
        cam, fake = self.camera(fail_after=30)
        stop = threading.Event()
        threading.Timer(2.5, stop.set).start()
        n = [idx for idx, _, _ in cam.frames(stop)]
        self.assertEqual(fake.opened, 2)
        self.assertGreater(n[-1], 1.5 * cam.fps)

    def test_no_camera(self):
        with mock.patch.object(live_camera, "_open", lambda a: mock.Mock(read=lambda: (False, None))):
            with self.assertRaises(CameraError):
                LiveCamera(0).open(timeout_s=0.3)

    def test_addresses(self):
        self.assertEqual(parse_address(" 0 "), 0)
        self.assertEqual(parse_address("rtsp://user:pw@10.0.0.5:554/s1"), "rtsp://user:pw@10.0.0.5:554/s1")
        for bad in ("", "C:/secret.mp4", "file:///x", "http://", "concat:a|b"):
            with self.assertRaises(CameraError):
                parse_address(bad)


class FightWindow(unittest.TestCase):
    def run_detector(self, numbers, fps=20):
        calls = []
        d = FightDetector(lambda f: calls.append(len(f)) or 0.9, fps, Settings(), 4.0)
        img = np.zeros((90, 160, 3), np.uint8)
        started = [i for i in numbers if d.update(img, i, [(10, 10, 40, 80), (30, 10, 60, 80)])[2]]
        return started, d

    def test_skipped_pictures_keep_the_timing(self):
        every, _ = self.run_detector(range(200))
        third, d = self.run_detector(range(0, 200, 3))
        self.assertAlmostEqual(every[0], third[0], delta=6)
        self.assertEqual(len(d.buf), d.buf.maxlen)

    def test_lost_connection_starts_again(self):
        started, d = self.run_detector(list(range(60)) + list(range(400, 410)))
        self.assertEqual((len(started), len(d.buf), d.active), (1, 10, False))


if __name__ == "__main__":
    unittest.main()
