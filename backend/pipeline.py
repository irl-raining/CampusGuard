"""CampusGuard Vision - runs the detection engine for the dashboard.

Works in a background thread: annotated frames go to frame_queue (video stream), alerts go to
alert_queue (WebSocket) and, if a recorder is given, frames go to the incident recorder.

state is initializing -> running -> completed | stopped | failed; error holds the reason when it
failed. Models take a while to load, so they are loaded once and shared by later sessions.
"""

import os
import sys
import threading
import time
import traceback
import queue as queue_module
from collections import deque
from datetime import datetime, timezone

import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from campusguard_core import Settings, load_models, CampusGuard  # noqa: E402
from live_camera import CameraError, LiveCamera  # noqa: E402

SETTINGS = Settings.preset("v3").update(use_bags=False)      # experimental, and it costs speed
_MAX_STREAM_WIDTH = 1920            # presentation only, applied after detection/annotation
_models = None
_models_lock = threading.Lock()


def get_models():
    global _models
    with _models_lock:
        if _models is None:
            print("[Pipeline] Loading models...", flush=True)
            _models = load_models(SETTINGS)
            print(f"[Pipeline] Models ready on {_models.device} "
                  f"(fight window {_models.fight_window_s:.2f}s)", flush=True)
        return _models


class CampusGuardPipeline:
    def __init__(self, video_path, frame_queue=None, alert_queue=None, stop_event=None, zones=None,
                 make_recorder=None, live=False):
        self.zones = zones or []
        self.make_recorder = make_recorder      # fps -> IncidentRecorder, or None for no reports
        self.live = live                        # video_path is a camera: webcam number or address
        self.camera, self.delay = None, None    # live: the open camera, seconds from picture to result
        self.video_path = video_path if live else str(video_path)
        self.frame_queue = frame_queue or queue_module.Queue(maxsize=4)
        self.alert_queue = alert_queue or queue_module.Queue()
        self._stop_event = stop_event or threading.Event()
        self._thread = None
        self.processed_frames = 0
        self.alerts = []
        self.fight_history = deque(maxlen=240)      # (video time, probability) of the last checks, for the chart
        self.state, self.error = "initializing", None

    def _emit_alert(self, alert_type, detail, confidence=None, video_t=None):
        alert = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": alert_type,
            "detail": detail,
            "confidence": round(float(confidence), 4) if confidence is not None else None,
            "video_time_s": round(float(video_t), 2) if video_t is not None else None,
        }
        self.alerts.append(alert)
        try:
            self.alert_queue.put_nowait(alert)
        except queue_module.Full:
            pass

    def _push_frame(self, frame):
        H, W = frame.shape[:2]
        if W > _MAX_STREAM_WIDTH:
            r = _MAX_STREAM_WIDTH / W
            frame = cv2.resize(frame, (0, 0), fx=r, fy=r, interpolation=cv2.INTER_AREA)
        try:
            self.frame_queue.put_nowait(frame)
        except queue_module.Full:
            try:
                self.frame_queue.get_nowait()
                self.frame_queue.put_nowait(frame)
            except queue_module.Empty:
                pass

    def _fail(self, reason):
        print(f"[Pipeline] Failed: {reason}", flush=True)
        self.error = reason
        self._emit_alert("error", reason)
        self.state = "failed"

    def _record(self, recorder, step):
        """A problem with a report must never stop detection."""
        try:
            step(recorder)
        except Exception:
            traceback.print_exc()

    def _run(self):
        recorder = None
        try:
            if not self.live:
                cap = cv2.VideoCapture(self.video_path)    # before the models: they take a while to load
                if not cap.isOpened():
                    self._fail("This video could not be opened.")
                    return
                cap.release()
            models = get_models()
            source = self.video_path
            if self.live:
                source = self.camera = LiveCamera(self.video_path).open(self._stop_event)
            # an address can contain the camera's password: never printed
            print(f"[Pipeline] Processing {'a live camera at %.0f fps' % source.fps if self.live else source}", flush=True)
            engine = CampusGuard(models, SETTINGS)
            for fr in engine.run(source, stop_event=self._stop_event, zones=self.zones):
                for ev in fr.events:
                    self._emit_alert(ev.kind.lower(), ev.detail, ev.confidence, fr.t)
                self.processed_frames += 1
                if not self.fight_history or fr.fight_prob != self.fight_history[-1][1]:
                    self.fight_history.append((round(fr.t, 2), fr.fight_prob))
                self.state = "running"
                self._push_frame(fr.frame)
                if fr.received:
                    self.delay = time.monotonic() - fr.received
                if self.make_recorder:
                    recorder = recorder or self.make_recorder(engine.fps)
                    self._record(recorder, lambda r: r.add(fr))
            if self._stop_event.is_set():
                self.state = "stopped"
            elif self.processed_frames == 0:
                self._fail("No pictures could be read from this video.")
            else:
                self.state = "completed"
            print(f"[Pipeline] {self.state}: processed {self.processed_frames} frames.", flush=True)
        except CameraError as e:
            self._fail(str(e))
        except Exception as e:
            traceback.print_exc()
            self._fail(f"Detection stopped: {e}")
        finally:
            if self.camera:
                self.camera.close()
            if recorder:
                self._record(recorder, lambda r: r.close())

    def start(self):
        self._stop_event.clear()
        self.processed_frames = 0
        self.state, self.error = "initializing", None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2)

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()
