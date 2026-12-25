"""Turns a confirmed incident report into a PDF, drawn with matplotlib."""

import io
import os
import textwrap
from datetime import datetime

import cv2
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

GREEN, INK, GREY = "#0F5132", "#1c2430", "#66707f"
FONT = {"family": ["DejaVu Sans", "Nirmala UI", "Segoe UI"]}
A4 = (8.27, 11.69)


def when(iso):
    return datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M:%S")


def clock(s):
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


def build_pdf(inc, folder):
    d, pages = inc["data"], []

    def text(fig, x, y, s, size=9.5, color=INK, **kw):
        fig.text(x, y, s, fontsize=size, color=color, va="top", parse_math=False, **FONT, **kw)

    def page(title):
        fig = Figure(figsize=A4)
        text(fig, .08, .955, "CampusGuard Vision", 9, GREY)
        text(fig, .92, .955, inc["number"], 9, GREY, ha="right")
        text(fig, .08, .93, title, 17, GREEN, weight="bold")
        pages.append(fig)
        return fig

    def picture(fig, box, name):
        img = cv2.imread(os.path.join(folder, name))
        if img is None:
            return
        ax = fig.add_axes(box)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.axis("off")

    def lines(s, width):
        return [w for part in s.splitlines() for w in (textwrap.wrap(part, width) or [""])]

    fig, y = page(f"Incident report: {inc['kind'].capitalize()}"), .885
    for k, v in [("Report", inc["number"]), ("Camera", inc["camera"]), ("Detected", when(inc["created_at"])),
                 ("Confirmed by guard", when(inc["reviewed_at"])), ("Video", d.get("source", "-")),
                 ("Position in video", clock(d.get("video_time_s", 0))),
                 ("Alert lasted", f"{d.get('alert_s', 0):.0f} s")]:
        text(fig, .08, y, k, color=GREY)
        for w in lines(str(v), 62):
            text(fig, .32, y, w)
            y -= .021
    y -= .012

    def section(title, rows):
        nonlocal fig, y
        if y < .16:
            fig, y = page(title), .885
        else:
            text(fig, .08, y, title, 11.5, GREEN, weight="bold")
            y -= .028
        for left, right in rows:
            for i, w in enumerate(lines(right, 76 if left else 92)):
                if y < .08:
                    fig, y = page(title + " (continued)"), .885
                if left and i == 0:
                    text(fig, .08, y, left, color=GREY)
                text(fig, .2 if left else .08, y, w)
                y -= .02
        y -= .016

    section("Summary", [("", d.get("summary") or d.get("problem", "-"))])
    if d.get("problem") and d.get("summary"):
        section("Problem", [("", d["problem"])])
    section("Timeline (position in the clip)", [(clock(e["t"]), e["text"]) for e in d.get("timeline", [])])
    section("Guard's notes", [("", inc["notes"].strip() or "None")])

    shots = [s for s in d.get("snapshots", [])]
    for i in range(0, len(shots), 2):
        fig = page("Snapshots")
        for j, s in enumerate(shots[i:i + 2]):
            top = .87 - j * .42
            text(fig, .08, top, f"{s['kind'].capitalize()} alert at {clock(s['t'])}", color=GREY)
            picture(fig, [.08, top - .39, .84, .365], s["file"])
    people = d.get("people", [])
    for i in range(0, len(people), 4):
        fig = page("People")
        for j, p in enumerate(people[i:i + 4]):
            top = .875 - j * .205
            text(fig, .08, top, p["label"], 10.5, weight="bold")
            rows = ["Possibly involved" if p["role"] == "involved" else "Nearby", f"Name: {p.get('name', 'Unknown')}"]
            if "from" in p:
                rows.append(f"Seen {clock(p['from'])} to {clock(p['to'])}")
            faces = p.get("faces", [])
            rows.append("Face is small or not clear" if not any(f["clear"] for f in faces) else "")
            for n, row in enumerate(r for r in rows if r):
                text(fig, .08, top - .024 - n * .018, row, 8.5, GREY)
            if p.get("file"):
                picture(fig, [.33, top - .175, .16, .17], p["file"])
            for n, f in enumerate(faces[:3]):
                picture(fig, [.51 + n * .14, top - .12, .13, .115], f["file"])
                text(fig, .51 + n * .14, top - .125, clock(f["t"]), 7, GREY)

    for i, fig in enumerate(pages):
        text(fig, .08, .045, "Created automatically and confirmed by a guard. Faces are not matched with anybody. \"Possibly involved\" is based on distance only.\n"
             "When people overlap, one person can appear twice, be missed, or have a picture of somebody else.", 7, GREY)
        text(fig, .92, .045, f"{i + 1} / {len(pages)}", 7, GREY, ha="right")
    buf = io.BytesIO()
    with PdfPages(buf, metadata={"Title": f"{inc['number']} incident report", "Creator": "CampusGuard Vision"}) as pdf:
        for fig in pages:
            pdf.savefig(fig)
    return buf.getvalue()
