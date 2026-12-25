"""Event scoring. Run from the repo root:  python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evaluate_events import false_alarms, match  # noqa: E402


def ev(start, end):
    return {"type": "FALL", "start": start, "end": end}


class Matching(unittest.TestCase):
    def test_one_alert_counts_for_one_event(self):
        self.assertEqual(len(match([10.5], [ev(10, 11), ev(11, 12)])), 1)

    def test_two_alerts_two_overlapping_events(self):
        self.assertEqual(match([10.5, 12], [ev(10, 11), ev(11, 12)]), {0: 0, 1: 1})

    def test_finds_as_many_as_possible(self):
        """The alert at 5 fits both events, the one at 9 only the long one."""
        self.assertEqual(len(match([5, 9], [ev(2, 12), ev(3, 4)])), 2)

    def test_repeats_are_not_false_alarms(self):
        self.assertEqual(false_alarms([10.5, 12, 30], [ev(10, 11)]), [2])

    def test_whole_clip_label(self):
        self.assertEqual(match([3, 7], [ev(None, None)]), {0: 0})
        self.assertEqual(false_alarms([3, 7], [ev(None, None)]), [])


if __name__ == "__main__":
    unittest.main()
