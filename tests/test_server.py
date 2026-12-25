"""Starting and stopping from the dashboard, with a fake pipeline (no GPU).
Run from the repo root:  python -m unittest discover tests"""
import os
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from backend import app as server  # noqa: E402


class FakePipeline:
    made = []

    def __init__(self, *a, stop_event, **k):
        self.stop_event, self.thread = stop_event, None
        self.made.append(self)

    def start(self):
        time.sleep(0.05)                      # gives a second request time to get in between
        self.thread = threading.Thread(target=self.stop_event.wait, args=(10,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(2)

    def is_running(self):
        return self.thread is not None and self.thread.is_alive()


class StartStop(unittest.TestCase):
    def setUp(self):
        FakePipeline.made = []
        for p in (mock.patch.object(server, "CampusGuardPipeline", FakePipeline),
                  mock.patch.dict(server._uploads, {"v": {"filename": "v.mp4", "path": "v.mp4"}}),
                  mock.patch.object(server._zones, "cameras", lambda: [server.DEFAULT_CAMERA]),
                  mock.patch.object(server._zones, "zones", lambda camera: [])):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(server.stop_active_session)

    def running(self):
        return sum(p.is_running() for p in FakePipeline.made)

    def test_starts_at_the_same_moment_leave_one_running(self):
        threads = [threading.Thread(target=server.start_pipeline, args=("v",)) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((len(FakePipeline.made), self.running()), (3, 1))
        server.stop_pipeline()
        self.assertEqual(self.running(), 0)

    def test_stop_during_a_start_stops_it(self):
        t = threading.Thread(target=server.start_pipeline, args=("v",))
        t.start()
        time.sleep(0.02)
        server.stop_pipeline()
        t.join()
        self.assertEqual(self.running(), 0)


if __name__ == "__main__":
    unittest.main()
