/* Incident reports: list, review (confirm / false alarm), notes, export. */
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;").replaceAll("'", "&#039;");
const pad = (n) => String(n).padStart(2, "0");
const clock = (s) => `${pad(Math.floor(s / 60))}:${pad(Math.floor(s % 60))}`;
const when = (iso) => new Date(iso).toLocaleString("en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
const KIND = { FIGHT: "Fight", FALL: "Fall" };
const STATUS = { recording: "Recording", draft: "Needs review", confirmed: "Confirmed" };
let wantLatest = location.hash === "#latest";       /* opened from an alert: show that one, not the oldest draft */
let openId = null, openStatus = null, listKey = "";

function toast(msg) {
  $("toast").textContent = msg;
  $("toast").style.display = "block";
  clearTimeout(toast.t);
  toast.t = setTimeout(() => ($("toast").style.display = "none"), 3200);
}
async function api(url, method = "GET", body) {
  const res = await fetch(url, { method, ...(body && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${res.status})`);
  return data;
}
const fileUrl = (id, name) => `/incidents/${id}/file/${encodeURIComponent(name)}`;

/* ===== List ===== */
async function refresh() {
  try {
    const [items, sum] = await Promise.all([api("/incidents"), api("/incidents/summary")]);
    $("counts").innerHTML = `<span><b>${sum.waiting}</b> to review</span><span><b>${sum.confirmed}</b> confirmed</span>` +
      `<span><b>${sum.false_alarms}</b> false alarms</span>`;
    const key = JSON.stringify([items, openId]);
    if (key !== listKey) { listKey = key; renderList(items); }
    const current = items.find((i) => i.id === openId);
    if (openId && !current) closeDetail("This report was deleted.");
    else if (current && current.status !== openStatus) open(openId);       /* recording finished */
    else if (!openId && items.length) {
      const first = wantLatest ? items[0] : items.find((i) => i.status === "draft") || items[0];
      wantLatest = false;
      open(first.id);
    }
    else if (!openId) closeDetail("No incidents yet. A fall or fight creates a report here automatically.");
  } catch { /* server not reachable: keep what is on screen */ }
}
function renderList(items) {
  $("list").innerHTML = items.map((i) => `
    <button class="report-item ${i.status}${i.id === openId ? " open" : ""}" data-id="${i.id}">
      ${i.thumb ? `<img src="${fileUrl(i.id, i.thumb)}" alt="" loading="lazy" />` : '<span class="no-thumb"></span>'}
      <span><b>${KIND[i.kind]}</b> <small>${i.number}</small><br>
        <small>${esc(i.camera)}, ${when(i.created_at)}</small><br>
        <em>${STATUS[i.status]}</em></span>
    </button>`).join("") || '<p class="report-empty">No reports</p>';
}
$("list").addEventListener("click", (e) => {
  const item = e.target.closest(".report-item");
  if (item && item.dataset.id !== openId) open(item.dataset.id);
});

/* ===== Detail ===== */
function closeDetail(message) {
  openId = openStatus = null;
  $("detail").innerHTML = `<p class="report-empty">${esc(message)}</p>`;
}
async function open(id) {
  let r;
  try { r = await api(`/incidents/${id}`); } catch (err) { toast(err.message); return; }
  openId = id;
  openStatus = r.status;
  document.querySelectorAll(".report-item").forEach((el) => el.classList.toggle("open", el.dataset.id === id));
  const d = r.data, done = r.status === "confirmed";
  if (r.status === "recording") {
    $("detail").innerHTML = `<p class="report-empty">${KIND[r.kind]} on ${esc(r.camera)}. Still recording: the report appears here by itself.</p>`;
    return;
  }
  const people = (role) => (d.people || []).filter((p) => p.role === role);
  const cards = (role) => people(role).map((p) => {
    const faces = p.faces || [];
    const best = faces[0];
    return `<article class="person-card">
      ${best ? `<img class="face" src="${fileUrl(id, best.file)}" alt="Face of ${esc(p.label)}" />`
             : '<div class="face none">Face not visible</div>'}
      <div class="person-info"><b>${esc(p.name || "Unknown")}</b> <small>${esc(p.label)}</small>
        ${p.from !== undefined ? `<p>Seen ${clock(p.from)} to ${clock(p.to)}</p>` : ""}
        ${best && !faces.some((f) => f.clear) ? '<p class="unclear">Face is small or not clear</p>' : ""}
        <div class="more-faces">${faces.slice(1).map((f) => `<img src="${fileUrl(id, f.file)}" alt="Another view of the face" />`).join("")}</div>
      </div>
      ${p.file ? `<img class="body" src="${fileUrl(id, p.file)}" alt="${esc(p.label)}" />` : ""}
    </article>`;
  }).join("");
  $("detail").innerHTML = `
    <div class="report-head">
      <div><h1>${KIND[r.kind]} <small>${r.number}</small></h1>
        <p>${esc(r.camera)}, ${when(r.created_at)}. ${done ? `Confirmed ${when(r.reviewed_at)}.` : ""} Deleted automatically on ${new Date(r.delete_on).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" })}.</p></div>
      <div class="report-actions">
        ${done ? `<a class="btn small primary" href="/incidents/${id}/pdf">Export PDF</a>
                  ${d.clip ? `<a class="btn small" href="${fileUrl(id, d.clip)}?download=true">Save clip</a>` : ""}`
               : '<button class="btn small primary" id="confirmBtn">Confirm incident</button>'}
        <button class="btn small danger" id="falseBtn">False alarm</button>
      </div>
    </div>
    ${d.problem ? `<p class="report-problem">${esc(d.problem)}</p>` : ""}
    <p class="report-summary">${esc(d.summary || "")}</p>
    <div class="report-cols">
      <div>${d.clip ? `<video id="clip" controls controlslist="nodownload" muted playsinline src="${fileUrl(id, d.clip)}"></video>` : ""}</div>
      <div><h2>Timeline</h2><ol class="report-timeline">${(d.timeline || []).map((e) =>
        `<li><button data-t="${Number(e.t)}">${clock(e.t)}</button> ${esc(e.text)}</li>`).join("")}</ol></div>
    </div>
    ${people("involved").length ? `<h2>Possibly involved</h2><div class="report-people">${cards("involved")}</div>` : ""}
    ${people("nearby").length ? `<h2>Nearby</h2><div class="report-people nearby">${cards("nearby")}</div>` : ""}
    <p class="report-hint">Faces are not matched with anybody yet. Possibly involved is based on distance only. When people overlap, one person can appear twice, be missed, or have a picture of somebody else. Check the clip.</p>
    ${(d.snapshots || []).length ? `<h2>Snapshots</h2><div class="report-shots">${d.snapshots.map((s) =>
      `<figure><img src="${fileUrl(id, s.file)}" alt="${KIND[s.kind]} alert" /><figcaption>${KIND[s.kind]} alert at ${clock(s.t)}</figcaption></figure>`).join("")}</div>` : ""}
    <h2><label for="notes">Guard's notes</label></h2>
    <textarea id="notes" maxlength="4000" rows="4" placeholder="What happened, who was informed, what was done">${esc(r.notes)}</textarea>
    <button class="btn small" id="saveNotes">Save notes</button>`;
  $("detail").scrollTop = 0;

  const clip = $("clip");
  if (clip) {
    clip.addEventListener("loadedmetadata", () => { clip.currentTime = Math.max(0, (d.incident_at_s || 0) - 5); }, { once: true });
    $("detail").querySelector(".report-timeline").addEventListener("click", (e) => {
      if (e.target.dataset.t !== undefined) { clip.currentTime = Number(e.target.dataset.t); clip.play(); }
    });
  }
  const notes = $("notes");
  const saveNotes = async () => {
    if (notes.value !== r.notes) { await api(`/incidents/${id}/notes`, "PUT", { notes: notes.value }); r.notes = notes.value; }
  };
  const run = (btn, work) => btn?.addEventListener("click", async () => {
    btn.disabled = true;
    try { await work(btn); } catch (err) { toast(err.message); }
    btn.disabled = false;
  });
  run($("saveNotes"), async () => { await saveNotes(); toast("Notes saved."); });
  run($("confirmBtn"), async () => {
    await saveNotes();
    await api(`/incidents/${id}/confirm`, "POST");
    toast("Incident confirmed. You can export it now.");
    await open(id);
    refresh();
  });
  /* second click deletes, so one slip cannot */
  run($("falseBtn"), async (btn) => {
    if (!btn.dataset.sure) {
      btn.dataset.sure = "1";
      btn.textContent = "Delete report and video?";
      setTimeout(() => { delete btn.dataset.sure; btn.textContent = "False alarm"; }, 4000);
      return;
    }
    if (clip) { clip.pause(); clip.removeAttribute("src"); clip.load(); }    /* release the file */
    try { await api(`/incidents/${id}/false-alarm`, "POST"); } catch (err) { await open(id); throw err; }
    openId = null;
    toast("False alarm: report and video deleted.");
    refresh();
  });
}
/* a PDF that needs unsaved notes: save them first */
$("detail").addEventListener("click", async (e) => {
  const link = e.target.closest('a[href$="/pdf"]');
  if (!link || link.dataset.ready) return;
  e.preventDefault();
  try {
    await api(`/incidents/${openId}/notes`, "PUT", { notes: $("notes").value });
    link.dataset.ready = "1"; link.click(); delete link.dataset.ready;
  } catch (err) { toast(err.message); }
});

refresh();
setInterval(refresh, 4000);
