"""Restricted-zone logic. Run from the repo root:  python -m unittest discover tests"""
import os
import sys
import tempfile
import unittest
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modules", "zones"))
from zones import Zone, ZoneStore, ZoneWatcher  # noqa: E402

FPS, SIZE = 10, (1000, 1000)
NOON = datetime(2026, 1, 1, 12, 0)
SQUARE = [[.5, .5], [1, .5], [1, 1], [.5, 1]]


def box(x, feet_y, h=200):
    return (x - 40, feet_y - h, x + 40, feet_y)


def zone(**kw):
    return Zone(**{"name": "Lab", "camera": "Camera 01", "points": SQUARE, **kw})


def play(frames, now=NOON, z=None):
    """frames: list of [(track id, box)]; returns [(frame, track id)] of alerts"""
    w, out = ZoneWatcher([z or zone()], FPS), []
    for i, people in enumerate(frames):
        out += [(i, tid) for _, tid in w.update(i, people, SIZE, now)[0]]
    return out


IN, OUT = box(750, 800), box(200, 800)


class Watcher(unittest.TestCase):
    def test_alerts_once_after_one_second(self):
        self.assertEqual(play([[(1, IN)]] * 100), [(10, 1)])

    def test_outside_is_silent(self):
        self.assertEqual(play([[(1, OUT)]] * 100), [])

    def test_body_overlaps_but_feet_outside(self):
        self.assertEqual(play([[(1, box(750, 480, 300))]] * 100), [])
        self.assertEqual(play([[(1, (300, 300, 620, 900))]] * 100), [])

    def test_clipping_the_corner_is_silent(self):
        self.assertEqual(play([[(1, IN)]] * 6 + [[(1, OUT)]] * 50), [])

    def test_repeated_short_steps_do_not_add_up(self):
        self.assertEqual(play(([[(1, IN)]] * 6 + [[(1, OUT)]] * 6) * 5), [])

    def test_reentry_alerts_again(self):
        self.assertEqual(len(play([[(1, IN)]] * 20 + [[(1, OUT)]] * 30 + [[(1, IN)]] * 20)), 2)

    def test_brief_detection_gap_is_one_entry(self):
        self.assertEqual(len(play([[(1, IN)]] * 20 + [[]] * 10 + [[(1, IN)]] * 20)), 1)

    def test_new_track_id_same_place_is_one_entry(self):
        self.assertEqual(len(play([[(1, IN)]] * 20 + [[]] * 5 + [[(9, IN)]] * 30)), 1)

    def test_second_person_alerts_too(self):
        both = [[(1, IN)]] * 20 + [[(1, IN), (2, box(780, 820))]] * 20
        self.assertEqual([t for _, t in play(both)], [1, 2])

    def test_hours(self):
        night = zone(start="22:00", end="06:00")
        for hour, n in ((23, 1), (3, 1), (12, 0), (6, 0), (22, 1)):
            self.assertEqual(len(play([[(1, IN)]] * 30, NOON.replace(hour=hour), night)), n, hour)
        self.assertTrue(zone(start="09:00", end="17:00").active_at(NOON))


class Validation(unittest.TestCase):
    def test_bad_zones_are_refused(self):
        for kw in ({"points": SQUARE[:2]}, {"points": [[.1, .1], [.1, .1], [.1, .1]]}, {"points": [[0, 0], [2, 0], [1, 1]]},
                   {"points": [[float("nan"), 0], [1, 0], [1, 1]]}, {"start": "9am"}, {"end": "24:00"},
                   {"name": "  "}, {"name": "x" * 41}):
            with self.assertRaises(ValueError, msg=kw):
                zone(**kw)

    def test_store_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            s = ZoneStore(os.path.join(d, "zones.json"))
            self.assertEqual(s.cameras(), ["Camera 01"])
            s.add_camera("Server Room")
            self.assertEqual(s.add_camera("server room"), "Server Room")
            z = s.add_zone(zone(camera="Server Room", name="सर्वर"))
            again = ZoneStore(s.path)
            self.assertEqual(again.zones("Server Room"), [z])
            self.assertEqual(again.zones("Camera 01"), [])
            with self.assertRaises(ValueError):
                s.add_zone(zone(camera="Nowhere"))
            self.assertTrue(s.delete_zone(z.id))
            self.assertFalse(s.delete_zone(z.id))


if __name__ == "__main__":
    unittest.main()
