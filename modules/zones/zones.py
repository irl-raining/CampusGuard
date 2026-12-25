"""
CampusGuard Vision - restricted zones.

A zone is a polygon on one camera's view plus the hours it is active. A person is "inside"
when their feet point (bottom centre of the person box) is in the polygon.

Points are stored as fractions of the frame (0..1), so a zone works at any resolution.
No faces and no identity here: only person boxes and short-lived track IDs.
"""

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime

import cv2
import numpy as np

DEFAULT_CAMERA = "Camera 01"
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def clean_name(value, what):
    name = " ".join(str(value or "").split())
    if not name:
        raise ValueError(f"{what} is required")
    if len(name) > 40:
        raise ValueError(f"{what} is too long (40 characters at most)")
    return name


@dataclass
class Zone:
    name: str
    camera: str
    points: list                 # [[x, y], ...] fractions of the frame
    start: str = "00:00"         # active from ... (same start and end = all day)
    end: str = "00:00"           # ... until (may pass midnight, e.g. 22:00 - 06:00)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def __post_init__(self):
        self.name = clean_name(self.name, "Zone name")
        self.camera = clean_name(self.camera, "Camera name")
        for t in (self.start, self.end):
            if not _HHMM.match(str(t)):
                raise ValueError("Hours must look like 22:00")
        try:
            pts = [[float(x), float(y)] for x, y in self.points]
        except (TypeError, ValueError):
            raise ValueError("Zone points are not valid")
        if not 3 <= len(pts) <= 50:
            raise ValueError("A zone needs between 3 and 50 points")
        if not all(0 <= v <= 1 for p in pts for v in p):
            raise ValueError("Zone points must be inside the picture")
        if cv2.contourArea(np.array(pts, np.float32)) < 0.0005:
            raise ValueError("The zone is too small")
        self.points = pts

    def active_at(self, now: datetime):
        t = now.strftime("%H:%M")
        if self.start == self.end:
            return True
        if self.start < self.end:
            return self.start <= t < self.end
        return t >= self.start or t < self.end

    def pixels(self, W, H):
        return np.array([[x * W, y * H] for x, y in self.points], np.float32)


# =============================================================== storage
class ZoneStore:
    """Cameras and their zones in one small JSON file."""

    def __init__(self, path):
        self.path, self._lock = str(path), threading.Lock()

    def _read(self):
        if not os.path.exists(self.path):
            return {"cameras": [DEFAULT_CAMERA], "zones": []}
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def _write(self, data):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)            # never leaves a half-written file

    def cameras(self):
        with self._lock:
            return self._read()["cameras"]

    def add_camera(self, name):
        name = clean_name(name, "Camera name")
        with self._lock:
            data = self._read()
            for c in data["cameras"]:
                if c.lower() == name.lower():
                    return c
            data["cameras"].append(name)
            self._write(data)
        return name

    def zones(self, camera):
        with self._lock:
            return [Zone(**z) for z in self._read()["zones"] if z["camera"] == camera]

    def add_zone(self, zone: Zone):
        with self._lock:
            data = self._read()
            if zone.camera not in data["cameras"]:
                raise ValueError(f"Unknown camera: {zone.camera}")
            data["zones"].append(asdict(zone))
            self._write(data)
        return zone

    def delete_zone(self, zone_id):
        with self._lock:
            data = self._read()
            left = [z for z in data["zones"] if z["id"] != zone_id]
            if len(left) == len(data["zones"]):
                return False
            data["zones"] = left
            self._write(data)
        return True


# =============================================================== detection
class ZoneWatcher:
    """One alert per person per entry.

    enter_s  time inside before the alert (ignores someone clipping the edge)
    exit_s   time outside, or not visible, before the visit counts as over
    If the tracker gives a person inside the zone a new ID, the new ID takes over the old
    visit (same place, moments later), so the same entry does not alert twice."""

    def __init__(self, zones, fps, enter_s=1.0, exit_s=2.0):
        self.zones, self.fps = list(zones), fps
        self.enter, self.exit = max(1, int(enter_s * fps)), max(1, int(exit_s * fps))
        self.visits = {}         # (zone id, track id) -> visit
        self._px, self._size = {}, None

    def _polygons(self, size):
        if size != self._size:
            self._size, self._px = size, {z.id: z.pixels(*size) for z in self.zones}
        return self._px

    def _take_over(self, zone_id, idx, feet, height, present):
        best, best_d = None, 0.6 * height
        for (zid, tid), v in self.visits.items():
            if zid == zone_id and tid not in present and v["last_in"] < idx:
                d = float(np.hypot(feet[0] - v["feet"][0], feet[1] - v["feet"][1]))
                if d <= best_d:
                    best, best_d = (zid, tid), d
        return self.visits.pop(best) if best else None

    def update(self, idx, people, size, now):
        """people: [(track id, (x1, y1, x2, y2))]
        returns (new alerts [(zone, track id)], track ids alerted and inside, active zone ids)"""
        polys, alerts, intruders, active = self._polygons(size), [], set(), set()
        present = {tid for tid, _ in people}
        for z in self.zones:
            if not z.active_at(now):
                for k in [k for k in self.visits if k[0] == z.id]:
                    del self.visits[k]
                continue
            active.add(z.id)
            for tid, (x1, y1, x2, y2) in people:
                feet = ((x1 + x2) / 2.0, float(y2))
                if cv2.pointPolygonTest(polys[z.id], feet, False) < 0:
                    continue
                key = (z.id, tid)
                v = self.visits.get(key)
                if v is None:
                    v = self._take_over(z.id, idx, feet, y2 - y1, present) or {"since": idx, "alerted": False}
                    self.visits[key] = v
                v["last_in"], v["feet"] = idx, feet
                if not v["alerted"] and idx - v["since"] >= self.enter:
                    v["alerted"] = True
                    alerts.append((z, tid))
                if v["alerted"]:
                    intruders.add(tid)
            for k in [k for k, v in self.visits.items() if k[0] == z.id]:
                v = self.visits[k]
                # before the alert, a short step outside restarts the count
                limit = self.exit if v["alerted"] else max(1, self.enter // 3)
                if idx - v["last_in"] > limit:
                    del self.visits[k]
        return alerts, intruders, active

    def draw(self, frame, active, breached, color, off_color=(150, 150, 150)):
        polys = self._polygons((frame.shape[1], frame.shape[0]))
        th = max(2, frame.shape[1] // 640)
        for z in self.zones:
            on = z.id in active
            pts, col = polys[z.id].astype(np.int32), color if on else off_color
            if z.id in breached:                     # light fill only while someone is inside
                x, y, w, h = cv2.boundingRect(pts)
                roi = frame[y:y + h, x:x + w]
                tint = roi.copy()
                cv2.fillPoly(tint, [pts - (x, y)], col)
                roi[:] = cv2.addWeighted(roi, 0.75, tint, 0.25, 0)
            cv2.polylines(frame, [pts], True, col, th)
            label = (z.name if z.name.isascii() else "ZONE") + ("" if on else " (off)")
            fs = max(0.45, frame.shape[1] / 1600)
            x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
            cv2.putText(frame, label, (x + 4, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th)
