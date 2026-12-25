"""
CampusGuard Vision - picking each person's clearest face for an incident report.

Uses the head points of the pose model (nose, eyes, ears), so every face belongs to a tracked
person and no extra model is needed. This only CUTS OUT faces after an incident. It does not
compare them with anybody: there is no face recognition here.
"""

import cv2
import numpy as np

MIN_CONF = 0.5           # head points must be seen this surely
MIN_WIDTH = 22           # px; smaller faces show nothing useful
CLEAR_WIDTH = 56         # px; from here on a face is called clear (if also sharp and turned to the camera)


def face_from_head(head):
    """head: 5 x (x, y, confidence) = nose, left eye, right eye, left ear, right ear.
    returns (cx, cy, width, frontal 0..1) or None if the face is not visible"""
    if head is None:
        return None
    nose, le, re, la, ra = head
    if nose[2] < MIN_CONF:
        return None
    if min(le[2], re[2]) < MIN_CONF:                     # side view: nose, one eye and the ear on that side
        for e, a in ((le, la), (re, ra)):
            if min(e[2], a[2]) >= MIN_CONF:
                width = 1.5 * float(np.hypot(nose[0] - a[0], nose[1] - a[1]))
                return ((nose[0] + a[0]) / 2, (nose[1] + a[1]) / 2, width, 0.0) if width >= MIN_WIDTH else None
        return None
    eye = np.hypot(le[0] - re[0], le[1] - re[1])
    ears = np.hypot(la[0] - ra[0], la[1] - ra[1]) if min(la[2], ra[2]) >= MIN_CONF else 0.0
    eyes_to_nose = np.hypot(nose[0] - (le[0] + re[0]) / 2, nose[1] - (le[1] + re[1]) / 2)
    width = max(2.3 * eye, ears, 2.0 * eyes_to_nose)     # eye distance alone shrinks when the head turns
    if width < MIN_WIDTH:
        return None
    # facing the camera: the nose is in the middle between the eyes, seen along the eye line
    axis = ((re[0] - le[0]) / max(eye, 1e-6), (re[1] - le[1]) / max(eye, 1e-6))
    along = ((nose[0] - le[0]) * axis[0] + (nose[1] - le[1]) * axis[1]) / max(eye, 1e-6)
    frontal = float(np.clip(1 - 1.6 * abs(along - 0.5), 0, 1)) * float(np.clip(2.3 * eye / width, 0, 1))
    return (le[0] + re[0] + nose[0]) / 3, (le[1] + re[1] + nose[1]) / 3, float(width), frontal


def crop_face(img, face):
    cx, cy, w, _ = face
    r = 0.95 * w                                          # hair and chin included
    x1, y1 = int(max(0, cx - r)), int(max(0, cy - 1.1 * r))
    return img[y1:int(max(0, cy + 1.1 * r)), x1:int(max(0, cx + r))]


def sharpness(crop):
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA)
    contrast = max(float(g.std()), 8.0)                   # dark pictures are not "blurred"
    return float(cv2.Laplacian(g, cv2.CV_64F).var()) / contrast ** 2


def best_faces(frames, load, count=3, gap_s=0.7, tries=14):
    """frames: [(t, index, head)] of one person; load(index) -> picture.
    returns up to `count` faces from different moments, best first: [{t, img, width, clear}]"""
    found = []
    for t, i, head in frames:
        f = face_from_head(head)
        if f:
            found.append((min(f[2], 140) * (0.35 + 0.65 * f[3]), t, i, f))
    found.sort(key=lambda x: -x[0])
    # the sharpness check needs the picture: only for the best candidates, not all from one moment
    chosen = []
    for c in found:
        if sum(abs(c[1] - o[1]) < gap_s / 2 for o in chosen) < 2:
            chosen.append(c)
        if len(chosen) == tries:
            break
    scored = []
    for score, t, i, f in chosen:
        crop = crop_face(load(i), f)
        if min(crop.shape[:2]) < MIN_WIDTH:
            continue
        s = sharpness(crop)
        whole = crop.shape[0] * crop.shape[1] / (1.9 * f[2] * 2.09 * f[2])     # less than 1: cut off by the picture edge
        scored.append((score * min(1.0, 0.4 + s) * min(1.0, whole) ** 2, t, crop, f, s if whole > 0.85 else 0.0))
    scored.sort(key=lambda x: -x[0])
    out = []
    for _, t, crop, f, s in scored:
        if len(out) < count and all(abs(t - o["t"]) >= gap_s for o in out):
            out.append({"t": t, "img": crop, "width": f[2], "clear": f[2] >= CLEAR_WIDTH and f[3] >= 0.5 and s >= 0.1})
    return out
