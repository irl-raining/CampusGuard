"""
CampusGuard Vision - incident reports.

IncidentRecorder  keeps the last 2 minutes of (compressed) video in memory. When a fall or fight
                  alert fires it goes on for 30 s and then writes a DRAFT report in the background:
                  clip, snapshots, timeline and pictures of the people involved / nearby.
IncidentStore     the reports: one SQLite row + one folder per incident.

A guard confirms a draft or marks it as a false alarm. A false alarm deletes everything except one
anonymous line (time, camera, type). All reports are deleted after RETENTION_DAYS.

Each person's clearest faces are cut out (backend/faces.py) but not compared with anybody: every
person is called "Unknown". "Possibly involved" is worked out from distance only.
"""

import json
import os
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
from collections import Counter, deque
from contextlib import contextmanager
from datetime import datetime, timedelta
from functools import lru_cache

import cv2
import numpy as np

from backend.faces import best_faces
from campusguard_core import RED, YELLOW, close_pairs

RETENTION_DAYS = 30
KINDS = {"FALL": "Fall", "FIGHT": "Fight"}          # alerts that create a report


class Busy(Exception):
    """The report cannot be changed right now."""


# =============================================================== storage
class IncidentStore:
    def __init__(self, root):
        self.root = str(root)
        self.files = os.path.join(self.root, "files")
        os.makedirs(self.files, exist_ok=True)
        self._lock = threading.RLock()
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS incidents(
                num INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, status TEXT NOT NULL,
                kind TEXT NOT NULL, camera TEXT NOT NULL, created_at TEXT NOT NULL,
                reviewed_at TEXT, notes TEXT NOT NULL DEFAULT '', data TEXT NOT NULL DEFAULT '{}')""")
            db.execute("CREATE TABLE IF NOT EXISTS false_alarms(at TEXT, camera TEXT, kind TEXT)")

    @contextmanager
    def _db(self):
        with self._lock:
            db = sqlite3.connect(os.path.join(self.root, "incidents.db"))
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA secure_delete=ON")        # overwrite deleted rows on disk
            try:
                with db:
                    yield db
            finally:
                db.close()

    def folder(self, iid):
        return os.path.join(self.files, iid)

    @staticmethod
    def _row(r):
        d = dict(r)
        d["data"] = json.loads(d["data"])
        d["number"] = f"INC-{d.pop('num'):04d}"
        d["delete_on"] = (datetime.fromisoformat(d["created_at"]) + timedelta(days=RETENTION_DAYS)).isoformat()
        return d

    # ---- written by the recorder
    def create(self, kind, camera, created_at: datetime):
        iid = uuid.uuid4().hex
        with self._db() as db:
            db.execute("INSERT INTO incidents(id, status, kind, camera, created_at) VALUES(?,?,?,?,?)",
                       (iid, "recording", kind, camera, created_at.isoformat(timespec="seconds")))
        return iid

    def finish(self, iid, kind, data):
        with self._db() as db:
            db.execute("UPDATE incidents SET status='draft', kind=?, data=? WHERE id=? AND status='recording'",
                       (kind, json.dumps(data), iid))

    def recover(self):
        """After a crash: reports still 'recording' become drafts, so no incident disappears silently."""
        with self._db() as db:
            db.execute("UPDATE incidents SET status='draft', data=? WHERE status='recording'",
                       (json.dumps({"problem": "CampusGuard stopped before this report was complete."}),))

    # ---- used by the reports page
    def list(self):
        with self._db() as db:
            rows = db.execute("SELECT * FROM incidents ORDER BY num DESC").fetchall()
        return [{k: r[k] for k in ("id", "number", "status", "kind", "camera", "created_at")} |
                {"thumb": (r["data"].get("snapshots") or [{}])[0].get("file")} for r in map(self._row, rows)]

    def get(self, iid):
        with self._db() as db:
            r = db.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
        return self._row(r) if r else None

    def summary(self):
        with self._db() as db:
            c = Counter(r[0] for r in db.execute("SELECT status FROM incidents"))
            fa = db.execute("SELECT COUNT(*) FROM false_alarms").fetchone()[0]
        return {"waiting": c["draft"], "recording": c["recording"], "confirmed": c["confirmed"], "false_alarms": fa}

    def set_notes(self, iid, notes):
        with self._db() as db:
            db.execute("UPDATE incidents SET notes=? WHERE id=?", (notes, iid))

    def confirm(self, iid):
        with self._db() as db:
            n = db.execute("UPDATE incidents SET status='confirmed', reviewed_at=? WHERE id=? AND status='draft'",
                           (datetime.now().isoformat(timespec="seconds"), iid)).rowcount
        r = None if n else self.get(iid)
        if r and r["status"] == "recording":
            raise Busy("This incident is still being recorded.")

    def _delete(self, iid):
        """Files first: a row must not disappear while its pictures are still on disk.
        returns False if somebody else already deleted the report"""
        path = self.folder(iid)
        for attempt in range(8):
            try:
                if os.path.exists(path):
                    shutil.rmtree(path)
                break
            except OSError:                              # Windows: the clip is still being played
                if attempt == 7:
                    raise Busy("The clip is in use. Close it and try again.")
                time.sleep(0.25)
        with self._db() as db:
            return db.execute("DELETE FROM incidents WHERE id=?", (iid,)).rowcount > 0

    def false_alarm(self, iid):
        r = self.get(iid)
        if r is None:
            return
        if r["status"] == "recording":
            raise Busy("This incident is still being recorded.")
        if self._delete(iid):
            with self._db() as db:
                db.execute("INSERT INTO false_alarms VALUES(?,?,?)", (r["created_at"], r["camera"], r["kind"]))

    def purge(self, now=None):
        """Delete reports older than RETENTION_DAYS, reviewed or not."""
        limit = ((now or datetime.now()) - timedelta(days=RETENTION_DAYS)).isoformat()
        with self._db() as db:
            old = [r[0] for r in db.execute("SELECT id FROM incidents WHERE created_at<? AND status!='recording'", (limit,))]
        done = 0
        for iid in old:
            try:
                self._delete(iid)
                done += 1
            except Busy:
                pass                                     # next hourly run
        return done


# =============================================================== recording
class _Incident:
    def __init__(self, iid, t, frames):
        self.id, self.t0, self.end, self.last_active = iid, t, t, t
        self.frames, self.events, self.shots = frames, [], []


class IncidentRecorder:
    """Call add() for every engine frame and close() at the end. Memory: about 60-250 MB."""

    CLIP_FPS, MAX_SHOTS = 10, 6
    MAX_W, CLIP_W = 1920, 1280       # frames are kept larger than the clip needs: faces are small
    TOUCH = 0.6              # touching distance: centres within this * mean person height

    def __init__(self, store, camera, source, fps, started_at=None, pre_s=120.0, post_s=30.0, max_s=300.0):
        self.store, self.camera, self.source = store, camera, source
        self.started_at = started_at or datetime.now()
        self.step, self.last_idx = max(1, int(round(fps / self.CLIP_FPS))), -1
        self.clip_fps = fps / self.step
        self.pre, self.post, self.max = pre_s, post_s, max_s
        self.buffer, self.current, self.writers = deque(), None, []

    @staticmethod
    def _jpg(img, max_w, q):
        k = min(1.0, max_w / img.shape[1])
        if k < 1:
            img = cv2.resize(img, (0, 0), fx=k, fy=k, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes(), k

    def add(self, fr):
        events = [e for e in fr.events if e.kind in KINDS]
        cur = self.current
        due, self.last_idx = fr.idx // self.step != self.last_idx // self.step, fr.idx    # live: numbers can be skipped
        if due:
            jpg, k = self._jpg(fr.clean, self.MAX_W, 85)
            heads = {tid: h * (k, k, 1) for tid, h in zip(fr.person_ids, fr.person_heads) if h is not None}
            item = (fr.t, jpg, dict(zip(fr.person_ids, [tuple(v * k for v in b) for b in fr.person_boxes])), heads)
            self.buffer.append(item)
            while fr.t - self.buffer[0][0] > self.pre:
                self.buffer.popleft()
            if cur:
                cur.frames.append(item)
        for e in events:
            if cur is None:
                iid = self.store.create(e.kind, self.camera, datetime.now())
                cur = self.current = _Incident(iid, fr.t, list(self.buffer))
            cur.events.append({"t": fr.t, "kind": e.kind, "confidence": e.confidence, "track": e.track_id})
            cur.last_active = fr.t
            if len(cur.shots) < self.MAX_SHOTS:
                cur.shots.append((fr.t, e.kind, self._jpg(fr.frame, self.MAX_W, 88)[0]))
        if cur:
            if fr.active & set(KINDS):
                cur.last_active = fr.t
            cur.end = min(cur.last_active + self.post, cur.t0 + self.max)
            if fr.t >= cur.end:
                self._finish()

    def _finish(self):
        inc, self.current = self.current, None
        th = threading.Thread(target=self._write, args=(inc,), daemon=True)
        self.writers.append(th)
        th.start()

    def close(self):
        """The video ended or was stopped: finish an open incident with what there is."""
        if self.current:
            self._finish()
        self.buffer.clear()

    def wait(self, timeout=60):
        for th in self.writers:
            th.join(timeout)

    # ---- everything below runs in the background thread
    def _people(self, inc):
        """[(track id, 'involved' | 'nearby')]
        involved = everybody who fell + the (at most 4) people who were longest within touching
        distance of somebody before a fight alert."""
        fell, fought = Counter(), Counter()
        for e in inc.events:
            if e["kind"] == "FALL":
                fell[e["track"]] += 1
                continue
            window = [p for t, _, p, _ in inc.frames if e["t"] - 5 <= t <= e["t"]]
            close = Counter()
            for p in window:
                ids = list(p)
                close.update({ids[i] for pair in close_pairs([p[k] for k in ids], self.TOUCH) for i in pair})
            for tid, n in close.items():
                if n >= 0.2 * len(window):
                    fought[tid] = max(fought[tid], n)
        involved = list(fell) + [tid for tid, _ in fought.most_common(4) if tid not in fell]
        seen = Counter(tid for t, _, p, _ in inc.frames if inc.t0 - 5 <= t <= inc.last_active + 2 for tid in p)
        nearby = [tid for tid, n in seen.most_common() if n >= 5 and tid not in involved]
        return [(tid, "involved") for tid in involved] + [(tid, "nearby") for tid in nearby[:12]]

    def _write(self, inc):
        data = {"source": self.source, "video_time_s": round(inc.t0, 1)}
        kinds = Counter(e["kind"] for e in inc.events)
        kind = "FIGHT" if kinds["FIGHT"] else "FALL"
        try:
            folder = self.store.folder(inc.id)
            os.makedirs(folder, exist_ok=True)
            data |= self._report(inc, folder, kinds)
        except Exception:
            traceback.print_exc()
            data["problem"] = "Part of this report could not be saved."
        self.store.finish(inc.id, kind, data)

    def _report(self, inc, folder, kinds):
        start = inc.frames[0][0]
        rel = lambda t: round(t - start, 1)                              # noqa: E731  position in the clip
        people = self._people(inc)
        names, n = {}, Counter()
        for tid, role in people:
            n[role] += 1
            names[tid] = f"Person {chr(64 + n[role])}" if role == "involved" else f"Nearby {n[role]}"
        roles = dict(people)

        # ---- one clear picture per person: the largest view that is not cut off by the frame edge
        best, first_seen, last_seen, heads = {}, {}, {}, {}
        size = cv2.imdecode(np.frombuffer(inc.frames[0][1], np.uint8), 1).shape
        for i, (t, _, boxes, hd) in enumerate(inc.frames):
            for tid, (x1, y1, x2, y2) in boxes.items():
                if tid not in names:
                    continue
                first_seen.setdefault(tid, t)
                last_seen[tid] = t
                if tid in hd:
                    heads.setdefault(tid, []).append((t, i, hd[tid]))
                cut = x1 <= 2 or y1 <= 2 or x2 >= size[1] - 2
                area = (x2 - x1) * (y2 - y1) * (0.3 if cut else 1)
                if tid not in best or area > best[tid][0]:
                    best[tid] = (area, i, (x1, y1, x2, y2))
        load = lru_cache(maxsize=12)(lambda i: cv2.imdecode(np.frombuffer(inc.frames[i][1], np.uint8), 1))
        out = []
        for tid, role in people:
            p = {"label": names[tid], "role": role, "name": "Unknown", "faces": []}
            if tid in first_seen:
                p["from"], p["to"] = rel(first_seen[tid]), rel(last_seen[tid])
            for j, f in enumerate(best_faces(heads.get(tid, []), load)):
                p["faces"].append({"file": f"face{len(out)}_{j}.jpg", "t": rel(f["t"]), "clear": bool(f["clear"]),
                                   "width": int(f["width"])})
                self._save(folder, p["faces"][-1]["file"], self._jpg(f["img"], 600, 95)[0])
            if tid in best:
                _, i, (x1, y1, x2, y2) = best[tid]
                img = load(i)
                px, py = 0.1 * (x2 - x1), 0.05 * (y2 - y1)
                crop = img[int(max(0, y1 - py)):int(y2 + py), int(max(0, x1 - px)):int(x2 + px)]
                if crop.size:
                    p["file"] = f"person{len(out)}.jpg"
                    p["seen_at"] = rel(inc.frames[i][0])
                    self._save(folder, p["file"], self._jpg(crop, 600, 90)[0])
            out.append(p)

        shots = []
        for i, (t, kind, jpg) in enumerate(inc.shots):
            shots.append({"file": f"snapshot{i}.jpg", "t": rel(t), "kind": kind})
            self._save(folder, shots[-1]["file"], jpg)

        # ---- timeline
        line = [(tid_t, f"{names[tid]} first seen") for tid, tid_t in first_seen.items() if roles[tid] == "involved"]
        for e in inc.events:
            conf = f" (score {e['confidence']:.2f})" if e["confidence"] is not None and e["kind"] == "FIGHT" else ""
            who = f": {names[e['track']]}" if e["kind"] == "FALL" and e["track"] in names else ""
            line.append((e["t"], f"{KINDS[e['kind']]} alert{conf}{who}"))
        last = inc.frames[-1][0]
        if inc.last_active < last - 0.5:
            line += [(inc.last_active, "Alert ended"), (last, "Recording ended")]
        else:
            line.append((last, "Recording ended while the alert was still active"))
        line = [{"t": 0.0, "text": "Clip starts"}] + [{"t": rel(t), "text": s} for t, s in sorted(line)]

        parts = [f"{c} {KINDS[k].lower()} alert{'s' if c > 1 else ''}" for k, c in kinds.items() if c]
        summary = f"{' and '.join(parts)} on {self.camera}. "
        summary += (f"{n['involved']} {'person was' if n['involved'] == 1 else 'people were'} possibly involved"
                    if n["involved"] else "The people involved could not be worked out")
        summary += f" and {n['nearby']} {'was' if n['nearby'] == 1 else 'were'} nearby." if n["nearby"] else "."
        clip = self._clip(inc, folder, names, roles, size)
        return {"summary": summary, "alert_s": round(inc.last_active - inc.t0, 1), "incident_at_s": rel(inc.t0),
                "clip_s": rel(inc.frames[-1][0]), "clip": clip, "snapshots": shots, "people": out, "timeline": line}

    @staticmethod
    def _save(folder, name, blob):
        with open(os.path.join(folder, name), "wb") as f:
            f.write(blob)

    def _clip(self, inc, folder, names, roles, size):
        """H.264 through Windows Media Foundation (plays in every browser)."""
        k = max(min(1.0, self.CLIP_W / size[1]), 480 / min(size[:2]))    # small videos: readable labels
        W, H = (int(round(v * k)) // 2 * 2 for v in (size[1], size[0]))
        path = os.path.join(folder, "clip.mp4")
        w = cv2.VideoWriter(path, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), self.clip_fps, (W, H))
        if not w.isOpened():
            w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), self.clip_fps, (W, H))
        if not w.isOpened():
            raise RuntimeError("no H.264 video encoder available")
        start, written = inc.frames[0][0], 0
        for t, jpg, boxes, _ in inc.frames:
            img = cv2.resize(cv2.imdecode(np.frombuffer(jpg, np.uint8), 1), (W, H))
            for tid, b in boxes.items():
                if tid in names:
                    x1, y1, x2, y2 = (int(v * k) for v in b)
                    col = RED if roles[tid] == "involved" else YELLOW
                    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(img, names[tid], (x1, max(y1 - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            while written <= round((t - start) * self.clip_fps):     # skipped pictures: keep the clip at real speed
                w.write(img)
                written += 1
        w.release()
        return "clip.mp4"
