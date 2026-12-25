"""Incident reports with synthetic frames (no GPU).
Run from the repo root:  python -m unittest discover tests"""
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from backend.incidents import Busy, IncidentRecorder, IncidentStore  # noqa: E402
from backend.report_pdf import build_pdf  # noqa: E402
from campusguard_core import Event, FrameResult  # noqa: E402

FPS = 10
A, B, FAR = (100, 60, 160, 220), (150, 60, 210, 220), (280, 60, 310, 150)


def frame(i, people=None, events=(), active=()):
    people = people or {}
    img = np.full((240, 320, 3), i % 200, np.uint8)
    return FrameResult(idx=i, t=i / FPS, frame=img, clean=img.copy(), events=list(events), active=set(active),
                       person_boxes=list(people.values()), person_ids=list(people))


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = IncidentStore(tmp.name)

    def record(self, seconds, events, people=lambda t: {1: A, 2: B, 3: FAR}, active=lambda t: (), **kw):
        """events: {second: Event}"""
        r = IncidentRecorder(self.store, "Gate", "x.mp4", FPS, **kw)
        for i in range(int(seconds * FPS)):
            t = i / FPS
            r.add(frame(i, people(t), [events[t]] if t in events else [], active(t)))
        r.close()
        r.wait()
        return [self.store.get(x["id"]) for x in reversed(self.store.list())]


FALL, FIGHT = Event("FALL", "", 1.0, 1), Event("FIGHT", "", 0.9)


class Recording(Base):
    def test_no_alert_no_report(self):
        self.assertEqual(self.record(20, {5.0: Event("BAG", "", 1.0), 6.0: Event("ZONE", "", track_id=1)}), [])

    def test_two_minutes_before_thirty_seconds_after(self):
        r, = self.record(200, {150.0: FALL})
        self.assertAlmostEqual(r["data"]["incident_at_s"], 120, delta=0.2)
        self.assertAlmostEqual(r["data"]["clip_s"], 150, delta=0.3)
        cap = cv2.VideoCapture(os.path.join(self.store.folder(r["id"]), "clip.mp4"))
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        self.assertAlmostEqual(n, 150, delta=1)

    def test_related_alerts_join_one_report(self):
        r, = self.record(80, {10.0: FIGHT, 25.0: FALL})
        self.assertEqual((r["kind"], r["status"], len(r["data"]["snapshots"])), ("FIGHT", "draft", 2))
        self.assertAlmostEqual(r["data"]["clip_s"], 55, delta=0.3)

    def test_later_alert_is_a_new_report(self):
        self.assertEqual([r["number"] for r in self.record(120, {10.0: FALL, 90.0: FALL})], ["INC-0001", "INC-0002"])

    def test_long_fight_keeps_recording_up_to_the_limit(self):
        fight = lambda t: ("FIGHT",) if t >= 5 else ()                      # noqa: E731
        r = self.record(150, {5.0: FIGHT}, active=fight, max_s=60)[0]
        self.assertAlmostEqual(r["data"]["clip_s"], 65, delta=0.3)

    def test_video_ends_right_after_the_alert(self):
        r, = self.record(10.2, {10.0: FALL}, active=lambda t: ("FALL",) if t >= 10 else ())
        self.assertEqual(r["status"], "draft")
        self.assertTrue(r["data"]["clip"])

    def test_roles(self):
        people = self.record(20, {10.0: FIGHT})[0]["data"]["people"]
        self.assertEqual(sorted((p["label"], p["role"]) for p in people),
                         [("Nearby 1", "nearby"), ("Person A", "involved"), ("Person B", "involved")])

    def test_faller_is_named_even_in_a_crowd(self):
        crowd = {i: (20 * i, 60, 20 * i + 60, 220) for i in range(10)}
        d = self.record(20, {10.0: FIGHT, 11.0: Event("FALL", "", 1.0, 9)}, people=lambda t: crowd)[0]["data"]
        self.assertIn("Fall alert: Person A", [e["text"] for e in d["timeline"]])
        self.assertLessEqual(sum(p["role"] == "involved" for p in d["people"]), 5)

    def test_failed_clip_still_gives_a_draft(self):
        with mock.patch.object(IncidentRecorder, "_clip", side_effect=OSError("disk full")), \
                mock.patch("backend.incidents.traceback.print_exc"):
            r, = self.record(20, {10.0: FALL})
        self.assertEqual(r["status"], "draft")
        self.assertIn("problem", r["data"])


class Review(Base):
    def test_false_alarm_leaves_one_anonymous_line(self):
        r, = self.record(20, {10.0: FALL})
        self.store.set_notes(r["id"], "SECRETNOTE")
        self.store.false_alarm(r["id"])
        self.assertIsNone(self.store.get(r["id"]))
        self.assertEqual(os.listdir(self.store.files), [])
        self.assertEqual(self.store.summary(), {"waiting": 0, "recording": 0, "confirmed": 0, "false_alarms": 1})
        with open(os.path.join(self.store.root, "incidents.db"), "rb") as f:
            blob = f.read()
        self.assertNotIn(b"SECRETNOTE", blob)
        self.assertNotIn(r["id"].encode(), blob)

    def test_recording_cannot_be_reviewed(self):
        iid = self.store.create("FALL", "Gate", datetime.now())
        for action in (self.store.confirm, self.store.false_alarm):
            with self.assertRaises(Busy):
                action(iid)

    def test_crash_recovery(self):
        iid = self.store.create("FIGHT", "Gate", datetime.now())
        IncidentStore(self.store.root).recover()
        self.assertEqual(self.store.get(iid)["status"], "draft")

    def test_thirty_days(self):
        now = datetime.now()
        ids = [self.store.create("FALL", "Gate", now - timedelta(days=d)) for d in (29, 31, 31)]
        self.store.recover()
        self.store.confirm(ids[2])
        self.assertEqual(self.store.purge(now), 2)
        self.assertEqual([r["id"] for r in self.store.list()], [ids[0]])

    def test_file_in_use_keeps_the_report(self):
        r, = self.record(20, {10.0: FALL})
        with mock.patch("backend.incidents.shutil.rmtree", side_effect=PermissionError), \
                mock.patch("backend.incidents.time.sleep"), self.assertRaises(Busy):
            self.store.false_alarm(r["id"])
        self.assertIsNotNone(self.store.get(r["id"]))
        self.assertEqual(self.store.summary()["false_alarms"], 0)

    def test_report_deleted_by_somebody_else(self):
        r, = self.record(20, {10.0: FALL})
        self.store.false_alarm(r["id"])
        self.store.confirm(r["id"])                                       # both do nothing
        self.store.false_alarm(r["id"])
        self.assertIsNone(self.store.get(r["id"]))
        self.assertEqual(self.store.summary()["false_alarms"], 1)

    def test_pdf(self):
        r, = self.record(20, {10.0: FIGHT, 11.0: FALL})
        self.store.confirm(r["id"])
        self.store.set_notes(r["id"], "Paid $5 {x}\n" + "long note " * 400)
        self.assertTrue(build_pdf(self.store.get(r["id"]), self.store.folder(r["id"])).startswith(b"%PDF"))
        iid = self.store.create("FIGHT", "Gate", datetime.now())          # recovered, almost empty report
        self.store.recover()
        self.store.confirm(iid)
        self.assertTrue(build_pdf(self.store.get(iid), self.store.folder(iid)).startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
