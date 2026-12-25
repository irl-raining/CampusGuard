const $ = (id) => document.getElementById(id);

/* ===== State ===== */
let videoId = null;
let videoMeta = null;          // {frames, fps, duration_s, resolution} from /upload
let ws = null;
let alertCount = 0;
let sessionStart = null;
let statusTimer = null;
let lastPoll = null;           // {t, frames} for FPS
let soundOn = false;
let audioCtx = null;
let session = "idle";          // idle | loading | live | done | failed
let failReason = "";
let liveSource = false;        // a live camera instead of a video file
let cameraLost = false;
let alarm = null;              // the alert in the headline until the guard has seen it
const counts = { fall: 0, fight: 0, zone: 0 };

/* ===== DOM references ===== */
const videoFeed      = $("videoFeed");
const placeholder    = $("videoPlaceholder");
const videoInput     = $("videoInput");
const filename       = $("filename");
const startBtn       = $("startBtn");
const stopBtn        = $("stopBtn");
const alertList      = $("alertList");
const toast          = $("toast");
const stage          = $("videoStage");

/* ===== Alert type mapping ===== */
const moduleMap = { fall: "fall", fight: "fight", bag: "bags", zone: "zone", error: "error" };
const titleMap = {
  fall: "Fall", fight: "Fight", bags: "Unattended bag", zone: "Restricted area", error: "Monitoring stopped", tracker: "Alert",
};
const headlineMap = {
  fall: "Fall detected", fight: "Fight detected", bags: "Unattended bag", zone: "Restricted area", tracker: "Alert",
};
const kpiEl = { fall: $("kpiFall"), fight: $("kpiFight"), zone: $("kpiZone") };

/* ===== Utility ===== */
function showToast(message) {
  toast.textContent = message;
  toast.style.display = "block";
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => (toast.style.display = "none"), 2800);
}

function setConnection(kind, state) {
  const dot = $(`${kind}Dot`);
  const label = $(`${kind}State`);
  if (!dot || !label) return;
  label.textContent = state;
  dot.classList.toggle("connected", state === "CONNECTED" || state === "LIVE");
  dot.classList.toggle("error", state === "DISCONNECTED" || state === "ERROR");
}

function setSession(state) {
  session = state;
  /* restricted areas and camera are fixed while a video is being monitored */
  const busy = state === "live" || state === "loading";
  $("zonesBtn").disabled = $("cameraSelect").disabled = busy;
  showStatus();
}

/* The headline: an unseen alert first, otherwise what the system is doing. */
function showStatus() {
  document.querySelector(".controls").classList.toggle("live-source", liveSource);
  $("delay").hidden = session !== "live";
  $("placeholderTitle").textContent = liveSource ? "Camera connected" : "No video yet";
  $("placeholderText").textContent = liveSource ? "Press Start monitoring to see the live picture."
    : "Choose a video or drop one here, or connect a camera, then press Start monitoring.";
  const camera = $("cameraSelect").value || "the camera";
  const any = document.querySelector(".alert-card:not(.error)");
  let title, sub;
  if (alarm) {
    title = headlineMap[alarm.module];
    sub = [camera, alarm.time && `at ${alarm.time}`, alarm.detail].filter(Boolean).join(", ");
  } else if (session === "live" && cameraLost) {
    [title, sub] = ["Camera lost", "Trying to connect again"];
  } else {
    [title, sub] = {
      idle: ["Ready", videoId || videoInput.files.length ? `Press Start monitoring${liveSource ? " to watch the live camera" : ""}` : "Choose a video to begin"],
      loading: ["Starting", liveSource ? "Connecting to the camera" : "Loading the detection models"],
      live: any ? ["Monitoring", `Watching ${camera}`] : ["All clear", `Watching ${camera}`],
      done: ["Finished", any ? "The incidents are listed on the right" : "No incidents in this video"],
      failed: ["Monitoring stopped", failReason],
    }[session];
  }
  $("headline").textContent = title;
  $("headlineSub").textContent = sub;
  $("statusActions").hidden = !alarm;
  $("reviewBtn").hidden = !alarm || !["fall", "fight"].includes(alarm.module);   /* only these create a report */
  document.body.className = [alarm ? "alarm" : session, document.body.classList.contains("zone-editing") && "zone-editing"].filter(Boolean).join(" ");
}
function clearAlarm() { alarm = null; showStatus(); }
$("seenBtn").addEventListener("click", clearAlarm);
$("reviewBtn").addEventListener("click", clearAlarm);

const pad = (n) => String(n).padStart(2, "0");
const clockStr = (d) => d.toLocaleTimeString("en-GB", { hour12: false });
function fmtVideoTime(s) {
  if (s === null || s === undefined) return null;
  return `${pad(Math.floor(s / 60))}:${(s % 60).toFixed(1).padStart(4, "0")}`;
}
function escapeHtml(value) {
  return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#039;");
}

/* ===== Sound (off by default) ===== */
function beep(module) {
  if (!soundOn) return;
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const freq = { fall: 880, fight: 660, bags: 520, zone: 740 }[module] || 440;
    [0, 0.18].forEach((delay) => {
      const o = audioCtx.createOscillator();
      const g = audioCtx.createGain();
      o.type = "square";
      o.frequency.value = freq;
      g.gain.setValueAtTime(0.0001, audioCtx.currentTime + delay);
      g.gain.exponentialRampToValueAtTime(0.12, audioCtx.currentTime + delay + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + delay + 0.14);
      o.connect(g).connect(audioCtx.destination);
      o.start(audioCtx.currentTime + delay);
      o.stop(audioCtx.currentTime + delay + 0.16);
    });
  } catch { /* audio not available */ }
}
$("soundBtn").addEventListener("click", () => {
  soundOn = !soundOn;
  $("soundBtn").textContent = soundOn ? "Sound on" : "Sound off";
  if (soundOn) beep("bags");
});

/* ===== Session Reset ===== */
function resetSession() {
  alertList.innerHTML = '<p class="empty-alerts">Nothing yet. Incidents appear here as they happen.</p>';
  for (const k of Object.keys(counts)) {
    counts[k] = 0;
    kpiEl[k].textContent = "0";
    kpiEl[k].parentElement.classList.remove("has", "bump");
  }
  document.querySelectorAll(".progress u").forEach((mark) => mark.remove());
  alarm = null;
  setProgress(0);
  showProbability([]);
  showStatus();
}

/* ===== Alert Display ===== */
/* Tracking numbers change when somebody is hidden for a moment, so they are not shown here.
   A restricted area alert ("Server room: person ID:3 inside") keeps the name of the area. */
function describe(module, detail) {
  if (module === "fall" || module === "fight") return "";
  return module === "zone" ? detail.replace(/: person ID:\d+ inside$/, "") : detail;
}

function addAlert(payload) {
  const module = moduleMap[payload?.type] || "tracker";
  const detail = describe(module, payload?.detail || "");
  const vt = liveSource ? clockStr(new Date(payload.timestamp)) : fmtVideoTime(payload.video_time_s);
  alertList.querySelector(".empty-alerts")?.remove();

  const card = document.createElement("div");
  card.className = `alert-card ${module} fresh`;
  card.innerHTML = `
    <span class="alert-time">${vt || ""}</span>
    <span class="alert-type">${escapeHtml(titleMap[module])}</span>
    <span class="alert-conf">${module === "fight" && payload.confidence != null ? Number(payload.confidence).toFixed(2) : ""}</span>
    ${detail ? `<span class="alert-detail">${escapeHtml(detail)}</span>` : ""}`;
  alertList.prepend(card);
  setTimeout(() => card.classList.remove("fresh"), 4000);

  if (counts[module] !== undefined) {
    kpiEl[module].textContent = ++counts[module];
    const box = kpiEl[module].parentElement;
    box.classList.add("has", "bump");
    setTimeout(() => box.classList.remove("bump"), 1800);
  }
  if (!liveSource && vt && videoMeta?.duration_s) {
    const mark = document.createElement("u");
    mark.className = module;
    mark.style.left = `${Math.min(100, (100 * payload.video_time_s) / videoMeta.duration_s)}%`;
    $("progress").append(mark);
  }
  /* a fall or fight nobody has seen yet is not replaced by a smaller alert */
  const urgent = (m) => m === "fall" || m === "fight";
  if (module !== "error" && !(alarm && urgent(alarm.module) && !urgent(module))) alarm = { module, detail, time: vt };
  showStatus();
  beep(module);
}

/* ===== Fight probability ===== */
function showProbability(points) {              /* [[video time, probability], ...] */
  const now = points.length ? points[points.length - 1][1] : 0;
  $("probValue").textContent = now.toFixed(2);
  $("probValue").classList.toggle("high", now >= 0.5);
  const y = (p) => (76 - p * 72).toFixed(1);
  const x = (i) => ((300 * i) / Math.max(1, points.length - 1)).toFixed(1);
  const line = points.map(([, p], i) => `${x(i)},${y(p)}`).join(" ");
  const color = now >= 0.5 ? "var(--fall)" : "var(--accent)";
  $("probChart").innerHTML =
    (points.length > 1 ? `<polygon points="0,80 ${line} 300,80" fill="${color}" opacity=".2"/>
      <polyline points="${line}" fill="none" stroke="${color}" stroke-width="2.5" vector-effect="non-scaling-stroke"/>` : "") +
    `<line x1="0" x2="300" y1="${y(0.5)}" y2="${y(0.5)}" stroke="var(--muted)" stroke-dasharray="4 4" vector-effect="non-scaling-stroke"/>`;
}

/* ===== WebSocket ===== */
function connectWebSocket() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${scheme}://${location.host}/ws/alerts`);
  ws.onopen = () => setConnection("ws", "CONNECTED");
  ws.onmessage = (event) => {
    try { addAlert(JSON.parse(event.data)); } catch (e) { console.error("[WS] parse error:", e); }
  };
  ws.onclose = () => { setConnection("ws", "ERROR"); setTimeout(connectWebSocket, 1800); };
  ws.onerror = () => setConnection("ws", "ERROR");
}

/* ===== Progress / status polling ===== */
function setProgress(p) {
  const v = Math.max(0, Math.min(100, p));
  $("progressBar").style.width = `${v}%`;
  $("progressText").textContent = `${Math.round(v)}%`;
}

function startPolling() {
  clearInterval(statusTimer);
  lastPoll = null;
  let missed = 0;
  const forVideo = videoId;
  const timer = statusTimer = setInterval(async () => {
    try {
      const s = await (await fetch("/debug/status")).json();
      if (timer !== statusTimer) return;                    /* a newer session took over */
      missed = 0;
      if (!s.active || s.video_id !== forVideo) { failSession("Monitoring was stopped or replaced by another session."); return; }
      const now = performance.now();
      if (lastPoll && s.processed_frames >= lastPoll.frames) {
        const fps = (s.processed_frames - lastPoll.frames) / ((now - lastPoll.t) / 1000);
        if (s.running) $("fpsValue").textContent = fps.toFixed(0);
      }
      lastPoll = { t: now, frames: s.processed_frames };
      if (s.processed_frames > 0 && session === "loading") {
        setSession("live");
        setConnection("stream", "LIVE");
      }
      showProbability(s.fight_history || []);
      if (s.live) {
        if (s.delay_s !== null) $("delayValue").textContent = `${Math.max(0.1, s.delay_s).toFixed(1)} s`;
        if (session === "live" && cameraLost !== !s.connected) { cameraLost = !s.connected; showStatus(); }
      }
      if (s.total_frames) setProgress((100 * s.processed_frames) / s.total_frames);
      if (s.state === "failed") failSession(s.error || "Detection stopped unexpectedly.");
      else if (s.state === "completed") finishSession();
      else if (s.state === "stopped") failSession("Monitoring was stopped.");
    } catch {
      /* one missed answer can be a busy server; several in a row mean it is gone */
      if (timer === statusTimer && ++missed >= 5) failSession("Lost connection to the CampusGuard server.");
    }
  }, 1000);
}

function endPolling() {
  clearInterval(statusTimer);
  statusTimer = null;
}

/* Something went wrong: say so, keep the alerts, and allow another start. */
function failSession(reason) {
  const hadPicture = session === "live";
  endPolling();
  failReason = reason;
  setSession("failed");
  setConnection("stream", "ERROR");
  $("fpsValue").textContent = "0";
  sessionStart = null;
  if (!hadPicture) {                       /* nothing was shown yet: no empty black picture */
    videoFeed.removeAttribute("src");
    videoFeed.style.display = "none";
    placeholder.style.display = "grid";
  }
  if (!document.querySelector(".alert-card.error")) {
    addAlert({ type: "error", detail: reason, timestamp: new Date().toISOString() });
  }
}

function finishSession() {
  endPolling();
  setProgress(100);
  setSession("done");
  setConnection("stream", "DISCONNECTED");
  $("fpsValue").textContent = "0";
  sessionStart = null;   /* last frame stays on screen; no end overlay */
}

/* ===== API Calls ===== */
async function uploadVideo() {
  const file = videoInput.files?.[0];
  if (!file) { showToast("Choose a video first."); return; }
  const form = new FormData();
  form.append("file", file);
  startBtn.disabled = true;
  filename.textContent = `Uploading ${file.name}…`;
  try {
    const res = await fetch("/upload", { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Upload failed (${res.status})`);
    videoId = data.video_id ?? data.id;
    setLoaded(file.name, data);
    showToast("Video uploaded. Ready to monitor.");
  } catch (err) {
    showToast(err.message);
    filename.textContent = file.name;
  } finally {
    startBtn.disabled = false;
  }
}

function setLoaded(name, meta) {
  videoMeta = meta || null;
  filename.textContent = name;
  if (meta && meta.duration_s) {
    filename.textContent = `${name}, ${meta.duration_s.toFixed(0)} s`;
    filename.title = `${meta.resolution}, ${meta.fps} fps, ${meta.size_mb} MB`;
  }
}

async function startMonitoring() {
  if (draft.length) { showToast("Save the area first, or close the panel to discard it."); return; }
  if (!videoId) {
    await uploadVideo();
    if (!videoId) return;
  }
  closeZoneEditor();
  endPolling();
  resetSession();                          /* before starting, so an early error alert is kept */
  try {
    const camera = encodeURIComponent($("cameraSelect").value);
    const res = await fetch(`/start/${encodeURIComponent(videoId)}?camera=${camera}`, { method: "POST" });
    if (!res.ok) throw new Error(`Start failed (${res.status})`);
    setSession("loading");
    sessionStart = Date.now();
    videoFeed.src = `/stream/${encodeURIComponent(videoId)}?t=${Date.now()}`;
    videoFeed.style.display = "block";
    placeholder.style.display = "none";
    setConnection("stream", "CONNECTED");
    startPolling();
    showToast("Monitoring started.");
  } catch (err) {
    showToast(err.message);
    setConnection("stream", "ERROR");
  }
}

async function stopMonitoring() {
  const wasPolling = statusTimer !== null;
  endPolling();                            /* first: a stop we asked for is not a failure */
  try {
    const res = await fetch("/stop", { method: "POST" });
    if (!res.ok) throw new Error(`Stop failed (${res.status})`);
    videoFeed.removeAttribute("src");
    videoFeed.style.display = "none";
    placeholder.style.display = "grid";
    setConnection("stream", "DISCONNECTED");
    alarm = null;
    setSession("idle");
    $("fpsValue").textContent = "0";
    sessionStart = null;
    showToast("Monitoring stopped.");
  } catch (err) {
    if (wasPolling) startPolling();
    showToast(err.message);
  }
}

/* ===== Live camera ===== */
const cameraDialog = $("cameraDialog");
$("cameraBtn").addEventListener("click", () => cameraDialog.showModal());
$("cameraCancel").addEventListener("click", () => cameraDialog.close());
$("webcamBtn").addEventListener("click", () => connectCamera("0"));
$("cameraForm").addEventListener("submit", (e) => { e.preventDefault(); connectCamera($("cameraAddress").value.trim()); });

async function connectCamera(address) {
  if (!address) { $("cameraAddress").focus(); return; }
  const buttons = [$("cameraConnect"), $("webcamBtn")];
  buttons.forEach((b) => (b.disabled = true));
  $("cameraConnect").textContent = "Connecting…";
  if (statusTimer) await stopMonitoring();
  try {
    const res = await fetch("/live", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ address }) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Connection failed (${res.status})`);
    closeZoneEditor();
    videoInput.value = "";
    videoId = data.video_id;
    videoMeta = null;
    liveSource = true;
    cameraLost = false;
    filename.textContent = "Live camera";
    filename.title = data.resolution;
    cameraDialog.close();
    resetSession();
    setSession("idle");
    showToast("Camera connected.");
  } catch (err) {
    showDialogError(err.message);
  } finally {
    buttons.forEach((b) => (b.disabled = false));
    $("cameraConnect").textContent = "Connect";
  }
}
function showDialogError(message) {            /* a toast would be hidden behind the dialog */
  $("cameraAddress").setCustomValidity(message);
  $("cameraAddress").reportValidity();
}
const clearDialogError = () => $("cameraAddress").setCustomValidity("");
$("cameraAddress").addEventListener("input", clearDialogError);
$("cameraConnect").addEventListener("click", clearDialogError);      /* the same address can be tried again */

/* ===== File selection: button + drag & drop ===== */
videoInput.addEventListener("change", () => {
  const file = videoInput.files?.[0];
  videoId = null;
  liveSource = false;
  closeZoneEditor();
  if (file) {
    filename.textContent = file.name;
  } else {
    filename.textContent = "No video selected";
  }
  showStatus();
});

["dragenter", "dragover"].forEach((ev) => stage.addEventListener(ev, (e) => {
  e.preventDefault();
  stage.classList.add("dragging");
}));
["dragleave", "drop"].forEach((ev) => stage.addEventListener(ev, (e) => {
  e.preventDefault();
  if (ev === "dragleave" && stage.contains(e.relatedTarget)) return;
  stage.classList.remove("dragging");
}));
stage.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  if (!file.type.startsWith("video/") && !/\.(mp4|avi|mov|mkv)$/i.test(file.name)) {
    showToast("That is not a video file.");
    return;
  }
  const dt = new DataTransfer();
  dt.items.add(file);
  videoInput.files = dt.files;
  videoInput.dispatchEvent(new Event("change"));
  uploadVideo();
});

$("chooseBtn").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); videoInput.click(); } });
startBtn.addEventListener("click", startMonitoring);
stopBtn.addEventListener("click", stopMonitoring);

/* ===== Clock, session timer ===== */
setInterval(() => {
  $("clock").textContent = clockStr(new Date());
  if (sessionStart) {
    const s = Math.floor((Date.now() - sessionStart) / 1000);
    $("sessionTimer").textContent = `${pad(Math.floor(s / 60))}:${pad(s % 60)}`;
  }
}, 500);

/* number of reports a guard still has to review */
async function loadReportCount() {
  try {
    const s = await (await fetch("/incidents/summary")).json();
    $("reportsWaiting").textContent = s.waiting;
    $("reportsWaiting").hidden = !s.waiting;
  } catch { /* server not reachable */ }
}
loadReportCount();
setInterval(loadReportCount, 4000);

resetSession();
setSession("idle");
connectWebSocket();
