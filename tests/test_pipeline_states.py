"""Session states of the dashboard worker, with a fake engine (no GPU).
Run from the repo root:  python -m unittest discover tests"""
import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from backend import pipeline  # noqa: E402


def engine(frames, crash=False, wait=None):
    class Fake:
        fps = 30.0

        def __init__(self, *a):
            pass

        def run(self, source, stop_event=None, zones=None):
            for i in range(frames):
                if stop_event.is_set():
                    return
                yield SimpleNamespace(events=[], t=i / 30, fight_prob=0.0, received=None, frame=np.zeros((8, 8, 3), np.uint8))
                if wait:
                    wait.set()
                    stop_event.wait(5)
            if crash:
                raise RuntimeError("CUDA out of memory")
    return Fake


class States(unittest.TestCase):
    def run_it(self, fake, models=lambda: None, opens=True, stop_when=None):
        cap = mock.Mock(isOpened=lambda: opens)
        with mock.patch.object(pipeline, "CampusGuard", fake), mock.patch.object(pipeline, "get_models", models), \
                mock.patch.object(pipeline.cv2, "VideoCapture", return_value=cap), \
                mock.patch.object(pipeline.traceback, "print_exc"), mock.patch("builtins.print"):
            p = pipeline.CampusGuardPipeline("x.mp4")
            self.assertEqual(p.state, "initializing")
            p.start()
            if stop_when:
                stop_when.wait(5)
                self.assertEqual(p.state, "running")
                p.stop()
            p._thread.join(5)
        return p

    def assertFailed(self, p, text):
        self.assertEqual(p.state, "failed")
        self.assertIn(text, p.error)
        self.assertEqual([a["type"] for a in p.alerts], ["error"])

    def test_completed(self):
        p = self.run_it(engine(3))
        self.assertEqual((p.state, p.error, p.processed_frames), ("completed", None, 3))

    def test_models_missing(self):
        def broken():
            raise FileNotFoundError("fight model not found")
        self.assertFailed(self.run_it(engine(3), models=broken), "fight model not found")

    def test_crash_after_some_frames_is_not_completed(self):
        self.assertFailed(self.run_it(engine(3, crash=True)), "CUDA out of memory")

    def test_video_does_not_open(self):
        self.assertFailed(self.run_it(engine(3), opens=False), "could not be opened")

    def test_no_frames(self):
        self.assertFailed(self.run_it(engine(0)), "No pictures")

    def test_stopped(self):
        started = threading.Event()
        self.assertEqual(self.run_it(engine(100, wait=started), stop_when=started).state, "stopped")


if __name__ == "__main__":
    unittest.main()
