"""CampusGuard Vision - reading a live camera without falling behind.

A background thread reads every picture the camera sends and keeps only the newest one. Detection
always takes that one, so when it is slower than the camera it skips pictures and the delay cannot
build up. Pictures are numbered by the clock (time since the start x fps), so every "within one
second" rule of the detectors stays correct when some are skipped.

If the connection is lost it keeps trying to reconnect.
"""

import re
import threading
import time

import cv2

MAX_FPS = 25.0           # more pictures per second than this do not help the detectors
STALE_S = 5.0            # no new picture for this long = connection lost


class CameraError(Exception):
    """The camera cannot be used; the message is for the guard."""


def parse_address(value):
    """A webcam number (int) or a network camera address (str)."""
    value = str(value).strip()
    if re.fullmatch(r"\d{1,2}", value):
        return int(value)
    if re.fullmatch(r"(rtsps?|https?)://[^\s/]+\S*", value, re.IGNORECASE):
        return value
    raise CameraError("Enter a camera address that starts with rtsp:// or http://")


def _open(address):
    if isinstance(address, int):
        cap = cv2.VideoCapture(address, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))     # 720p at 30 fps over USB
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap
    return cv2.VideoCapture(address, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                                                      cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])


def take_picture(address):
    """One picture, to check the camera and to draw restricted areas on."""
    cap = _open(address)
    try:
        frame = None
        for _ in range(10):                  # the first pictures of a webcam are often dark
            ok, f = cap.read()
            if not ok:
                break
            frame = f
    finally:
        cap.release()
    if frame is None:
        raise CameraError("No picture from this camera. Check the address and that the camera is on.")
    return frame


class LiveCamera:
    def __init__(self, address, max_fps=MAX_FPS):
        self.address, self.max_fps = address, max_fps
        self.fps = max_fps
        self._new = threading.Condition()
        self._latest = None                  # (time received, picture)
        self._received = 0
        self._closed = threading.Event()
        self._thread = None

    @property
    def connected(self):
        latest = self._latest
        return latest is not None and time.monotonic() - latest[0] < STALE_S

    def open(self, stop_event=None, measure_s=1.5, timeout_s=15.0):
        """Starts reading and measures how many pictures per second really arrive."""
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        stopped = stop_event.is_set if stop_event else lambda: False
        deadline = time.monotonic() + timeout_s
        while self._latest is None:
            if stopped():
                return self
            if time.monotonic() > deadline:
                self.close()
                raise CameraError("No picture from this camera. Check the address and that the camera is on.")
            time.sleep(0.02)
        n, t = self._received, time.monotonic()
        while time.monotonic() - t < measure_s and not stopped():
            time.sleep(0.02)
        measured = (self._received - n) / max(time.monotonic() - t, 1e-6)
        self.fps = min(self.max_fps, max(5.0, measured))
        return self

    def close(self):
        self._closed.set()
        if self._thread:
            self._thread.join(3)

    def _read(self):
        while not self._closed.is_set():
            cap = _open(self.address)
            while not self._closed.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                with self._new:
                    self._latest = (time.monotonic(), frame)
                    self._received += 1
                    self._new.notify_all()
            cap.release()
            self._closed.wait(1.0)           # before connecting again

    def frames(self, stop_event=None):
        """Yields (number, picture, time received), always the newest picture, until stopped."""
        start, last_idx, last_time = time.monotonic(), -1, None
        while not self._closed.is_set() and not (stop_event and stop_event.is_set()):
            with self._new:
                if self._latest is None or self._latest[0] == last_time:
                    self._new.wait(0.5)
                    continue
                received, frame = self._latest
            last_time = received
            idx = max(0, int((received - start) * self.fps))
            if idx <= last_idx:              # the camera is faster than needed
                continue
            last_idx = idx
            yield idx, frame, received
