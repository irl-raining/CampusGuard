/* Restricted zones: camera choice, drawing zones on a still picture, zone list.
   Uses $, showToast, escapeHtml, uploadVideo and videoId from app.js. */
const cameraSelect = $("cameraSelect");
const zoneCanvas = $("zoneCanvas");
const zoneStill = $("zoneStill");
const NEW_CAMERA = "__new__";
let zones = [];
let draft = [];            // points being drawn, as fractions of the picture
let draftClosed = false;
let currentCamera = "";

async function api(url, options = {}) {
  if (options.body) options.headers = { "Content-Type": "application/json" };
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${res.status})`);
  return data;
}

/* ===== Cameras ===== */
async function loadCameras(selected) {
  const names = await api("/cameras");
  cameraSelect.innerHTML = names.map((n) => `<option value="${escapeHtml(n)}">${escapeHtml(n)}</option>`).join("") +
    `<option value="${NEW_CAMERA}">+ Add camera…</option>`;
  currentCamera = names.includes(selected) ? selected : names[0];
  cameraSelect.value = currentCamera;
  await loadZones();
  showStatus();
}

async function useCamera(name) {
  try {
    localStorage.setItem("camera", name);
    clearDraft();
    await loadCameras(name);
  } catch (err) { showToast(err.message); }
}
function showCameraInput(show) {
  $("cameraNew").hidden = !show;
  cameraSelect.hidden = show;
  $("cameraNew").value = "";
  if (show) $("cameraNew").focus();
}
cameraSelect.addEventListener("change", () => {
  if (cameraSelect.value !== NEW_CAMERA) { useCamera(cameraSelect.value); return; }
  cameraSelect.value = currentCamera;       /* unchanged until a name is entered */
  showCameraInput(true);
});
$("cameraNew").addEventListener("keydown", async (e) => {
  if (e.key === "Escape") showCameraInput(false);
  if (e.key !== "Enter" || !$("cameraNew").value.trim()) return;
  try {
    const cam = await api("/cameras", { method: "POST", body: JSON.stringify({ name: $("cameraNew").value }) });
    showCameraInput(false);
    await useCamera(cam.name);
  } catch (err) { showToast(err.message); }
});
$("cameraNew").addEventListener("blur", () => showCameraInput(false));

/* ===== Zone list ===== */
async function loadZones() {
  zones = await api(`/zones?camera=${encodeURIComponent(currentCamera)}`);
  $("zoneCount").textContent = zones.length;
  $("zoneList").innerHTML = zones.length
    ? zones.map((z) => `<div class="zone-item"><div><b>${escapeHtml(z.name)}</b>
        <small>${z.start === z.end ? "All day" : `${z.start} – ${z.end}`}</small></div>
        <button class="btn small" data-id="${escapeHtml(z.id)}">Delete</button></div>`).join("")
    : `<p class="zone-empty">No restricted areas for ${escapeHtml(currentCamera)} yet.</p>`;
  drawZones();
}

$("zoneList").addEventListener("click", async (e) => {
  const zone = zones.find((z) => z.id === e.target.dataset.id);
  if (!zone || !confirm(`Delete the area "${zone.name}"?`)) return;
  try {
    await api(`/zones/${encodeURIComponent(zone.id)}`, { method: "DELETE" });
    await loadZones();
  } catch (err) { showToast(err.message); }
});

/* ===== Editor ===== */
async function openZoneEditor() {
  if (!videoId) await uploadVideo();       /* shows "Choose a video first." when there is none */
  if (!videoId) return;
  clearDraft();
  zoneStill.src = `/still/${encodeURIComponent(videoId)}`;
  document.body.classList.add("zone-editing");
}
function closeZoneEditor() {
  document.body.classList.remove("zone-editing");
  clearDraft();
}
function clearDraft() {
  draft = [];
  draftClosed = false;
  drawZones();
}

$("zonesBtn").addEventListener("click", () =>
  document.body.classList.contains("zone-editing") ? closeZoneEditor() : openZoneEditor());
$("zoneClose").addEventListener("click", closeZoneEditor);
zoneStill.addEventListener("load", drawZones);
zoneStill.addEventListener("error", () => {
  if (document.body.classList.contains("zone-editing")) { closeZoneEditor(); showToast("Could not read a picture from this video."); }
});
new ResizeObserver(drawZones).observe($("zoneEditor"));

/* where the picture sits inside the canvas (it is letterboxed) */
function pictureRect() {
  const W = zoneCanvas.clientWidth, H = zoneCanvas.clientHeight;
  const k = Math.min(W / zoneStill.naturalWidth, H / zoneStill.naturalHeight);
  const w = zoneStill.naturalWidth * k, h = zoneStill.naturalHeight * k;
  return { x: (W - w) / 2, y: (H - h) / 2, w, h };
}

function drawZones() {
  $("zoneHint").textContent = draftClosed ? "Area closed. Name it and save."
    : draft.length < 3 ? "Click the floor area on the picture, corner by corner."
    : "Click the first point to close the area, or keep adding corners.";
  $("zoneUndo").disabled = !draft.length;
  if (!document.body.classList.contains("zone-editing") || !zoneStill.naturalWidth) return;
  const dpr = window.devicePixelRatio || 1;
  zoneCanvas.width = zoneCanvas.clientWidth * dpr;
  zoneCanvas.height = zoneCanvas.clientHeight * dpr;
  const ctx = zoneCanvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const r = pictureRect();
  const path = (pts, closed) => {
    ctx.beginPath();
    pts.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](r.x + x * r.w, r.y + y * r.h));
    if (closed) ctx.closePath();
  };
  ctx.lineWidth = 2;
  ctx.font = "600 15px 'Segoe UI', sans-serif";
  for (const z of zones) {
    path(z.points, true);
    ctx.strokeStyle = "#f2c14e"; ctx.fillStyle = "rgba(242, 193, 78, .18)";
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#fff";
    ctx.fillText(z.name, r.x + Math.min(...z.points.map((p) => p[0])) * r.w + 4,
                 Math.max(14, r.y + Math.min(...z.points.map((p) => p[1])) * r.h - 6));
  }
  if (!draft.length) return;
  path(draft, draftClosed);
  ctx.strokeStyle = "#ff6b1a"; ctx.fillStyle = "rgba(255, 107, 26, .2)";
  if (draftClosed) ctx.fill();
  ctx.stroke();
  draft.forEach(([x, y], i) => {
    ctx.beginPath();
    ctx.arc(r.x + x * r.w, r.y + y * r.h, i === 0 && !draftClosed ? 7 : 4, 0, 7);
    ctx.fillStyle = "#ff6b1a"; ctx.fill();
  });
}

zoneCanvas.addEventListener("click", (e) => {
  if (draftClosed || !zoneStill.naturalWidth) return;
  const r = pictureRect();
  const px = e.offsetX - r.x, py = e.offsetY - r.y;
  if (draft.length >= 3 && Math.hypot(px - draft[0][0] * r.w, py - draft[0][1] * r.h) < 14) {
    draftClosed = true;
  } else {
    const clamp = (v) => Math.min(1, Math.max(0, v));     /* clicks beside the picture snap to its edge */
    draft.push([clamp(px / r.w), clamp(py / r.h)]);
  }
  drawZones();
});
$("zoneUndo").addEventListener("click", () => {
  if (draftClosed) draftClosed = false; else draft.pop();
  drawZones();
});

$("zoneAllDay").addEventListener("change", () => $("zoneHours").classList.toggle("show", !$("zoneAllDay").checked));
$("zoneForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (draft.length < 3) { showToast("Mark at least 3 corners on the picture."); return; }
  if (!$("zoneName").value.trim()) { showToast("Give the area a name."); $("zoneName").focus(); return; }
  const allDay = $("zoneAllDay").checked;
  if (!allDay && $("zoneStart").value === $("zoneEnd").value) { showToast("Start and end must be different."); return; }
  try {
    await api("/zones", { method: "POST", body: JSON.stringify({
      name: $("zoneName").value, camera: currentCamera, points: draft,
      start: allDay ? "00:00" : $("zoneStart").value, end: allDay ? "00:00" : $("zoneEnd").value }) });
    $("zoneName").value = "";
    clearDraft();
    await loadZones();
    showToast("Area saved.");
  } catch (err) { showToast(err.message); }
});

loadCameras(localStorage.getItem("camera")).catch((err) => showToast(err.message));
