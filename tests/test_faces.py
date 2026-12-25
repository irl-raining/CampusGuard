"""Choosing the clearest face. Run from the repo root:  python -m unittest discover tests"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from backend.faces import best_faces, face_from_head  # noqa: E402


def head(eye=40.0, turn=0.0, conf=0.9, cx=300, cy=200):
    """turn 0 = facing the camera, 1 = nose level with one eye"""
    return np.array([[cx + turn * eye / 2, cy + 25, conf], [cx - eye / 2, cy, conf], [cx + eye / 2, cy, conf],
                     [cx - eye, cy + 5, conf], [cx + eye, cy + 5, conf]])


NOISE = np.random.default_rng(0).integers(0, 255, (400, 600, 3), np.uint8)
BLUR = cv2.GaussianBlur(NOISE, (0, 0), 9)


class Faces(unittest.TestCase):
    def test_hidden_or_tiny_face_is_not_a_face(self):
        self.assertIsNone(face_from_head(None))
        self.assertIsNone(face_from_head(head(conf=0.2)))          # seen from behind
        tiny = [[300, 202, .9], [298, 200, .9], [302, 200, .9], [296, 201, .9], [304, 201, .9]]
        self.assertIsNone(face_from_head(np.array(tiny)))

    def test_side_view_counts_but_is_not_clear(self):
        side = head()
        side[2, 2] = side[4, 2] = 0.1                              # right eye and ear hidden
        got = best_faces([(0.0, 0, side)], lambda i: NOISE)
        self.assertEqual([f["clear"] for f in got], [False])

    def test_cut_off_face_loses(self):
        got = best_faces([(0.0, 0, head(eye=55, cy=2)), (5.0, 0, head(eye=40))], lambda i: NOISE)
        self.assertEqual(got[0]["t"], 5.0)

    def test_facing_the_camera_scores_higher(self):
        self.assertGreater(face_from_head(head())[3], face_from_head(head(turn=0.8))[3])

    def test_sharp_face_wins_over_blurred(self):
        pictures = {0: BLUR, 1: NOISE}
        got = best_faces([(0.0, 0, head()), (5.0, 1, head())], pictures.get)
        self.assertEqual([f["t"] for f in got], [5.0, 0.0])

    def test_larger_face_wins(self):
        got = best_faces([(0.0, 0, head(eye=14)), (5.0, 0, head(eye=40))], lambda i: NOISE)
        self.assertEqual(got[0]["t"], 5.0)
        self.assertEqual([f["clear"] for f in got], [True, False])

    def test_faces_come_from_different_moments(self):
        got = best_faces([(i / 10, 0, head()) for i in range(40)], lambda i: NOISE)
        times = sorted(f["t"] for f in got)
        self.assertEqual(len(times), 3)
        self.assertGreaterEqual(min(np.diff(times)), 0.7)

    def test_face_at_the_picture_edge(self):
        self.assertEqual(len(best_faces([(0.0, 0, head(cx=590, cy=5))], lambda i: NOISE)), 1)


if __name__ == "__main__":
    unittest.main()
