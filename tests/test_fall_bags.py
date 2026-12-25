"""Fall ID switches and unattended-bag rules, on synthetic boxes (no GPU, no video).
Run from the repo root:  python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from campusguard_core import BagWatcher, FallEvent, Settings  # noqa: E402

FPS = 20


# --------------------------------------------------------------- falls
def fall_boxes():
    """3 s standing (200 px tall), ~0.5 s falling, then lying."""
    boxes = [(100, 100, 160, 300)] * 60
    for k in np.linspace(0, 1, 10):
        h, w = 200 - 140 * k, 60 + 130 * k
        boxes.append((100, 300 - h, 100 + w, 300))
    return boxes + [(100, 240, 290, 300)] * 40


def run_fall(id_at, visible=lambda i: True):
    det, alerts = FallEvent(fps=FPS), 0
    for i, box in enumerate(fall_boxes()):
        ids = [id_at(i)] if visible(i) else []
        if hasattr(det, "begin_frame"):
            det.begin_frame(i, ids)
        for tid in ids:
            alerts += det.update_signals(tid, box, np.nan, i)[1]
        det.prune(i)
    return alerts


class FallIdSwitch(unittest.TestCase):
    def test_same_id(self):
        self.assertEqual(run_fall(lambda i: 1), 1)

    def test_id_changes_from_one_frame_to_the_next(self):
        for switch in (65, 66, 67, 68, 69, 70):
            self.assertEqual(run_fall(lambda i: 1 if i < switch else 2), 1, f"switch at frame {switch}")

    def test_id_changes_after_a_missing_frame(self):
        self.assertEqual(run_fall(lambda i: 1 if i < 67 else 2, lambda i: i != 67), 1)

    def test_neighbour_does_not_inherit_a_fall(self):
        """Person 1 falls and stays tracked; person 2 appears standing next to them."""
        det, alerts = FallEvent(fps=FPS), []
        for i, box in enumerate(fall_boxes()):
            people = [(1, box)] + ([(2, (180, 100, 240, 300))] if i >= 67 else [])
            det.begin_frame(i, [t for t, _ in people])
            alerts += [t for t, b in people if det.update_signals(t, b, np.nan, i)[1]]
            det.prune(i)
        self.assertEqual(alerts, [1])


# --------------------------------------------------------------- bags
PERSON_H = 200


def person(x):
    return (x - 30, 100, x + 30, 100 + PERSON_H)


def bag(x=1000.0):
    return (x - 20, 260, x + 20, 300)


def run_bag(seconds, people_at, bag_at=lambda t: bag()):
    """people_at(t) -> {track id: x}; returns alert times"""
    w, out = BagWatcher(FPS, Settings()), []
    for i in range(0, int(seconds * FPS), 2):
        t = i / FPS
        ppl, b = people_at(t), bag_at(t)
        res = w.update(i, [b] if b else [], [person(x) for x in ppl.values()], list(ppl))
        out += [t for r in res if r[4]]
    return out


NEAR, FAR = 1050, 3000


class Bags(unittest.TestCase):
    def test_left_alone_alerts_once_after_timer(self):
        a = run_bag(40, lambda t: {1: NEAR if t < 5 else FAR})
        self.assertEqual(len(a), 1)
        self.assertAlmostEqual(a[0], 13, delta=0.5)

    def test_owner_stays(self):
        self.assertEqual(run_bag(60, lambda t: {1: NEAR}), [])

    def test_slowly_moving_bag_is_not_stationary(self):
        self.assertEqual(run_bag(30, lambda t: {}, lambda t: bag(1000 + 20 * t)), [])

    def test_passers_by_do_not_reset_the_timer(self):
        """Owner leaves at 5 s, then a different person walks past every 4 s."""
        def ppl(t):
            p = {1: NEAR if t < 5 else FAR}
            k, phase = divmod(t - 6, 4)
            if t >= 6 and phase < 1.5:
                p[100 + int(k)] = 700 + 400 * phase
            return p
        a = run_bag(30, ppl)
        self.assertEqual(len(a), 1)
        self.assertLess(a[0], 14)

    def test_owner_returns_in_time(self):
        self.assertEqual(run_bag(17, lambda t: {1: FAR if 5 <= t < 10 else NEAR}), [])

    def test_owner_returns_with_a_new_track_id(self):
        self.assertEqual(run_bag(25, lambda t: {1: NEAR} if t < 5 else ({7: NEAR} if t >= 8 else {})), [])

    def test_left_again_alerts_again(self):
        self.assertEqual(len(run_bag(50, lambda t: {1: FAR if 5 <= t < 20 or t >= 25 else NEAR})), 2)

    def test_box_jitter_and_flicker_keep_the_timer(self):
        rng = np.random.default_rng(0)
        a = run_bag(30, lambda t: {}, lambda t: None if 3 < t % 5 < 4 else bag(1000 + rng.uniform(-6, 6)))
        self.assertEqual(len(a), 1)
        self.assertLess(a[0], 10)

    def test_short_occlusion_keeps_the_timer(self):
        """A passer-by hides half the bag for 0.4 s: its box shifts, the bag did not move."""
        a = run_bag(20, lambda t: {}, lambda t: bag(1015) if t % 3 > 2.6 else bag())
        self.assertEqual(len(a), 1)
        self.assertLess(a[0], 10)

    def test_two_bags_have_their_own_timers(self):
        w, alerts = BagWatcher(FPS, Settings()), []
        for i in range(0, 20 * FPS, 2):
            res = w.update(i, [bag(1000), bag(3000)], [person(1050)], [1])
            alerts += [r[1][0] for r in res if r[4]]
        self.assertEqual(alerts, [2980.0])


if __name__ == "__main__":
    unittest.main()
