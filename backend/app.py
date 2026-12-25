"""CampusGuard Vision - dashboard server (FastAPI).

  POST /upload              store a video and return its id
  POST /start/{video_id}    start detection on it in a background thread
  POST /stop                stop detection without waiting for it to finish
  GET  /stream/{video_id}   annotated frames as an MJPEG stream
  WS   /ws/alerts           fall, fight, bag and restricted-area alerts as they happen
  /cameras, /zones          restricted areas of each camera
  /incidents                reports: list, notes, confirm, false alarm, PDF

One video is processed at a time. There is no login, so the server should only listen on
127.0.0.1. Detection itself is in campusguard_core.py.
"""

import os
import json
import time
import uuid
import asyncio
import threading
import queue as queue_module
from datetime import datetime, timezone
from pathlib import Path
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.incidents import RETENTION_DAYS, Busy, IncidentRecorder, IncidentStore
from backend.pipeline import CampusGuardPipeline
from backend.report_pdf import build_pdf
from campusguard_core import ZONES_FILE
from live_camera import CameraError, parse_address, take_picture
from zones import DEFAULT_CAMERA, Zone, ZoneStore

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 500 * 1024 * 1024

_zones = ZoneStore(ZONES_FILE)
_incidents = IncidentStore(BASE_DIR / "data" / "incidents")
_recorders: list = []        # recorders that may still be writing a report
_event_loop = None
_uploads: dict = {}          # video_id -> {"filename", "path"}; a live camera also has "still"
_active: dict | None = None  # current processing session
_active_lock = threading.Lock()
_session_lock = threading.Lock()   # one start or stop at a time, so two videos never run together
_ws_connections: list = []
_ws_lock = threading.Lock()


def clean_up_old_files():
    """Reports and uploaded videos are kept for RETENTION_DAYS."""
    reports = _incidents.purge()
    with _active_lock:
        in_use = _active["video_id"] if _active else None
    limit, videos = time.time() - RETENTION_DAYS * 86400, 0
    for p in UPLOAD_DIR.iterdir():
        if p.is_file() and p.stem != in_use and p.stat().st_mtime < limit:
            try:
                p.unlink()
                _uploads.pop(p.stem, None)
                videos += 1
            except OSError:
                pass                         # in use: next run
    if reports or videos:
        print(f"[Server] Deleted after {RETENTION_DAYS} days: {reports} reports, {videos} videos", flush=True)


async def _hourly_clean_up():
    while True:
        try:
            await asyncio.to_thread(clean_up_old_files)
        except Exception as e:
            print(f"[Server] Clean-up failed: {e}", flush=True)
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(app):
    global _event_loop
    _event_loop = asyncio.get_running_loop()
    _incidents.recover()
    cleaner = asyncio.create_task(_hourly_clean_up())
    yield
    cleaner.cancel()
    stop_active_session(blocking=False)
    for r in list(_recorders):               # let reports that are being written finish
        await asyncio.to_thread(r.wait, 20)


app = FastAPI(title="CampusGuard Vision", lifespan=lifespan)


def _broadcast_alert(alert: dict):
    if _event_loop is None:
        return
    payload = json.dumps(alert)
    with _ws_lock:
        conns = list(_ws_connections)
    for ws in conns:
        try:
            fut = asyncio.run_coroutine_threadsafe(ws.send_text(payload), _event_loop)
            fut.result(timeout=3)
        except Exception:
            with _ws_lock:
                if ws in _ws_connections:
                    _ws_connections.remove(ws)


def _flush_alerts(alert_queue, pipeline, stop_event, flush_stop):
    """Daemon thread: drain alert_queue -> push to all WebSocket clients."""
    while True:
        if flush_stop.is_set():
            break
        try:
            alert = alert_queue.get(timeout=0.5)
        except queue_module.Empty:
            if not pipeline.is_running() and alert_queue.empty():
                break
            continue
        _broadcast_alert(alert)
    # drain whatever remains after the pipeline stopped
    while True:
        try:
            alert = alert_queue.get_nowait()
        except queue_module.Empty:
            break
        _broadcast_alert(alert)


def stop_active_session(blocking=True):
    """Stop+clear the current processing session. Returns list of stopped video_ids."""
    global _active
    with _active_lock:
        session = _active
        _active = None
    if session is None:
        return []
    video_id = session.get("video_id")
    session["stop_event"].set()
    session["flush_stop"].set()
    # unblock the stream generator immediately
    fq = session.get("frame_queue")
    if fq is not None:
        try:
            while True:
                fq.get_nowait()
        except queue_module.Empty:
            pass
    stopped = []
    pipeline = session.get("pipeline")
    if pipeline is not None and pipeline.is_running():
        pipeline.stop()  # sets stop_event + bounded join(timeout=2)
        stopped.append(video_id)
    if blocking:
        ft = session.get("flush_thread")
        if ft and ft.is_alive():
            ft.join(timeout=3)
    return stopped


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    video_id = uuid.uuid4().hex
    ext = Path(file.filename).suffix or ".mp4"
    saved_path = UPLOAD_DIR / f"{video_id}{ext}"

    total = 0
    with saved_path.open("wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                out.close()
                saved_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Uploaded file too large")
            out.write(chunk)

    cap = cv2.VideoCapture(str(saved_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    readable = cap.read()[0]
    cap.release()
    if not readable:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="This file is not a video that can be read. Try MP4 or AVI.")
    _uploads[video_id] = {"filename": file.filename, "path": saved_path, "frames": frames}
    size_mb = round(os.path.getsize(saved_path) / (1024 * 1024), 2)
    print(f"[Server] Uploaded {file.filename} -> id={video_id} ({size_mb} MB)", flush=True)
    return JSONResponse({"video_id": video_id, "filename": file.filename, "size_mb": size_mb,
                         "frames": frames, "fps": round(fps, 2),
                         "duration_s": round(frames / fps, 2) if fps else None,
                         "resolution": f"{width}x{height}"})


class LiveIn(BaseModel):
    address: str = Field(max_length=500)


@app.post("/live")
def connect_camera(body: LiveIn):
    """Checks a live camera. It is then started like an uploaded video."""
    stop_active_session()                    # a webcam can only be opened once
    try:
        address = parse_address(body.address)
        picture = take_picture(address)
    except CameraError as e:
        raise HTTPException(status_code=400, detail=str(e))
    video_id = uuid.uuid4().hex
    _uploads[video_id] = {"filename": "Live camera", "path": address, "frames": 0,
                          "still": cv2.imencode(".jpg", picture)[1].tobytes()}
    return {"video_id": video_id, "resolution": f"{picture.shape[1]}x{picture.shape[0]}"}


@app.post("/start/{video_id}")
def start_pipeline(video_id: str, camera: str = DEFAULT_CAMERA):
    global _active
    upload = _uploads.get(video_id)
    if upload is None:
        raise HTTPException(status_code=404, detail=f"No upload found for video_id={video_id}")
    if camera not in _zones.cameras():
        raise HTTPException(status_code=404, detail=f"Unknown camera: {camera}")
    zones = _zones.zones(camera)

    with _session_lock:
        # New session: stop+clear any previous session cleanly (no stale queues/state).
        stop_active_session(blocking=True)

        frame_queue = queue_module.Queue(maxsize=4)
        alert_queue = queue_module.Queue()
        stop_event = threading.Event()
        flush_stop = threading.Event()

        def make_recorder(fps):
            r = IncidentRecorder(_incidents, camera, upload["filename"], fps)
            _recorders[:] = [x for x in _recorders if any(t.is_alive() for t in x.writers)] + [r]
            return r

        pipeline = CampusGuardPipeline(
            upload["path"], frame_queue=frame_queue, alert_queue=alert_queue, stop_event=stop_event,
            zones=zones,
            make_recorder=make_recorder, live="still" in upload,
        )
        pipeline.start()

        flush_thread = threading.Thread(
            target=_flush_alerts,
            args=(alert_queue, pipeline, stop_event, flush_stop),
            daemon=True,
        )
        flush_thread.start()

        with _active_lock:
            _active = {
                "video_id": video_id,
                "pipeline": pipeline,
                "frame_queue": frame_queue,
                "alert_queue": alert_queue,
                "stop_event": stop_event,
                "flush_stop": flush_stop,
                "flush_thread": flush_thread,
                "started_at": datetime.now(timezone.utc),
            }
    print(f"[Server] Started pipeline for {video_id}", flush=True)
    return JSONResponse({"video_id": video_id, "status": "started", "camera": camera, "zones": len(zones)})


# ------------------------------------------------------------------ cameras + restricted zones
class CameraIn(BaseModel):
    name: str


class ZoneIn(BaseModel):
    name: str
    camera: str
    points: list[list[float]]
    start: str = "00:00"
    end: str = "00:00"


@app.get("/cameras")
def list_cameras():
    return _zones.cameras()


@app.post("/cameras")
def add_camera(cam: CameraIn):
    try:
        return {"name": _zones.add_camera(cam.name)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/zones")
def list_zones(camera: str):
    return _zones.zones(camera)


@app.post("/zones")
def add_zone(z: ZoneIn):
    try:
        return _zones.add_zone(Zone(**z.model_dump()))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/zones/{zone_id}")
def delete_zone(zone_id: str):
    if not _zones.delete_zone(zone_id):
        raise HTTPException(status_code=404, detail="Zone not found")
    return {"deleted": zone_id}


@app.get("/still/{video_id}")
def still(video_id: str):
    """One frame of an uploaded video, to draw zones on."""
    upload = _uploads.get(video_id)
    if upload is None:
        raise HTTPException(status_code=404, detail="No upload found")
    if "still" in upload:
        return Response(upload["still"], media_type="image/jpeg")
    cap = cv2.VideoCapture(str(upload["path"]))
    frame = None
    for _ in range(15):                      # skip the first frames: often black or blurred
        ok, f = cap.read()
        if not ok:
            break
        frame = f
    cap.release()
    if frame is None:
        raise HTTPException(status_code=422, detail="Could not read a picture from this video")
    _, buf = cv2.imencode(".jpg", frame)
    return Response(buf.tobytes(), media_type="image/jpeg")


@app.post("/stop")
def stop_pipeline():
    # signals the worker and returns without waiting for its alerts to be sent
    with _session_lock:
        stopped = stop_active_session(blocking=False)
    print(f"[Server] Stop acknowledged for: {stopped}", flush=True)
    return JSONResponse({"stopped": stopped})


# ------------------------------------------------------------------ incident reports
class NotesIn(BaseModel):
    notes: str = Field(max_length=4000)


def _incident(iid):
    r = _incidents.get(iid)
    if r is None:
        raise HTTPException(status_code=404, detail="This report no longer exists.")
    return r


@app.get("/incidents")
def list_incidents():
    return _incidents.list()


@app.get("/incidents/summary")
def incidents_summary():
    return _incidents.summary()


@app.get("/incidents/{iid}")
def get_incident(iid: str):
    return _incident(iid)


@app.put("/incidents/{iid}/notes")
def set_notes(iid: str, body: NotesIn):
    _incident(iid)
    _incidents.set_notes(iid, body.notes)
    return {"saved": True}


@app.post("/incidents/{iid}/confirm")
def confirm_incident(iid: str):
    _incident(iid)
    try:
        _incidents.confirm(iid)
    except Busy as e:
        raise HTTPException(status_code=409, detail=str(e))
    return _incident(iid)


@app.post("/incidents/{iid}/false-alarm")
def false_alarm(iid: str):
    """Deletes the report with all its pictures and video."""
    _incident(iid)
    try:
        _incidents.false_alarm(iid)
    except Busy as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"deleted": True}


@app.get("/incidents/{iid}/file/{name}")
def incident_file(iid: str, name: str, download: bool = False):
    r = _incident(iid)
    d = r["data"]
    people = d.get("people", [])
    known = {d.get("clip")} | {x.get("file") for x in d.get("snapshots", []) + people}
    known |= {f["file"] for p in people for f in p.get("faces", [])}
    path = os.path.join(_incidents.folder(iid), name)
    if name not in known or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="File not found")
    if download and r["status"] != "confirmed":
        raise HTTPException(status_code=409, detail="Only confirmed reports can be exported.")
    return FileResponse(path, filename=f"{r['number']}-{name}" if download else None,
                        headers={"Cache-Control": "no-store"})     # nothing stays in the browser after deletion


@app.get("/incidents/{iid}/pdf")
def incident_pdf(iid: str):
    r = _incident(iid)
    if r["status"] != "confirmed":
        raise HTTPException(status_code=409, detail="Only confirmed reports can be exported.")
    return Response(build_pdf(r, _incidents.folder(iid)), media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="{r["number"]}.pdf"', "Cache-Control": "no-store"})


@app.get("/debug/status")
def debug_status():
    with _active_lock:
        s = _active
    if s is None:
        return JSONResponse({"active": False})
    p = s["pipeline"]
    upload = _uploads.get(s["video_id"], {})
    return JSONResponse({
        "active": True,
        "video_id": s["video_id"],
        "running": p.is_running(),
        "state": p.state,
        "error": p.error,
        "processed_frames": p.processed_frames,
        "total_frames": upload.get("frames", 0),
        "queued_alerts": list(p.alerts),
        "fight_history": list(p.fight_history),
        "live": p.live,
        "connected": p.camera.connected if p.camera else None,
        "delay_s": round(p.delay, 3) if p.delay is not None else None,
    })


@app.get("/info")
def info():
    """Static facts for the dashboard header: hardware + the detection stack in use."""
    from backend.pipeline import SETTINGS
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        gpu = "CPU"
    return JSONResponse({
        "gpu": gpu.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", ""),
        "pose_model": SETTINGS.pose_model,
        "imgsz": SETTINGS.imgsz,
        "fall_logic": SETTINGS.fall_logic,
        "fight_model": SETTINGS.fight_model,
        "fight_input": SETTINGS.fight_input,
        "fight_gate": SETTINGS.fight_gate,
        "bags": SETTINGS.use_bags,
    })


@app.get("/stream/{video_id}")
def stream_mjpeg(video_id: str):
    with _active_lock:
        session = _active
    if session is None or session["video_id"] != video_id:
        raise HTTPException(status_code=404, detail=f"No active session for {video_id}")

    pipeline = session["pipeline"]
    frame_queue = session["frame_queue"]

    def _generate():
        try:
            while True:
                if not pipeline.is_running() and frame_queue.empty():
                    break
                try:
                    frame = frame_queue.get(timeout=0.5)
                except queue_module.Empty:
                    continue
                ok, buf = cv2.imencode(".jpg", frame)
                if not ok:
                    continue
                data = buf.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                )
        except GeneratorExit:
            pass

    return StreamingResponse(
        _generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/alerts")
async def websocket_alerts(ws: WebSocket):
    await ws.accept()
    with _ws_lock:
        _ws_connections.append(ws)
    print(f"[Server] WS client connected ({len(_ws_connections)} total)", flush=True)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        with _ws_lock:
            if ws in _ws_connections:
                _ws_connections.remove(ws)
        try:
            await ws.close()
        except Exception:
            pass
        print(f"[Server] WS client disconnected ({len(_ws_connections)} remaining)", flush=True)


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="static_frontend")
