# CampusGuard Vision

Privacy-preserving AI safety monitoring for campus CCTV.
Team **Cypher**

CampusGuard Vision watches live cameras or recorded CCTV footage and raises alerts for **falls**,
**fights** and **entry into restricted areas**. Each fall or fight also produces an
incident report that a guard confirms or rejects. There is **no facial recognition**:
people are never identified or matched to a name, and video stays on the machine
running CampusGuard.

## What it does

- **Live cameras**: CCTV, a phone or a webcam, always analysing the newest picture so alerts do not fall behind.
- **Fall alerts**: a sudden drop from a person's own standing height, followed by staying down.
- **Fight alerts**: a video model looks at people who are close together and needs two hits in a row.
- **Restricted areas**: draw an area on the camera view, set its hours, and get an alert when someone steps in.
- **Incident reports**: clip, snapshots, timeline and the clearest faces, all marked "Unknown".
- **Guard decides**: confirm the incident and export a PDF, or mark a false alarm and delete it.
- **30-day deletion**: reports and uploaded videos are removed automatically.
- **Dashboard**: annotated video, incident list with times, counters and a fight probability chart.

## Results

**On people and clips not used for training**

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Falls: CAUCAFall, 50 clips, 5 people kept out of tuning | 86.0% | 87.5% | 84.0% | 85.7% |
| Fights: RWF-2000 validation set, 400 clips, fight model only | 90.3% | 91.3% | 89.0% | 90.1% |

**Whole alert system on a wider set of clips**

| | Found | False alarms |
|---|---|---|
| Falls: UR Fall + all CAUCAFall clips (170 clips) | 65 of 80 | 10 |
| Fights: RWF-2000 fight clips | 25 of 29 | 4, on the 200 clips without fights |

The wider set includes the CAUCAFall subjects used to tune the fall rules. An alert
counts as correct only if it fires within the labelled incident (1 s before to 3 s
after). On the 29 fight clips the system also raised 3 false fall alerts.
Speed is about 25 frames per second on an RTX 5060 Laptop GPU.

**The same clips, sent the way a live camera sends them (at most 25 pictures a second)**

| | Found | False alarms |
|---|---|---|
| Falls | 62 of 80 | 12 |
| Fights | 23 of 29 | 5 |

A fall alert comes about 1.1 s after the fall starts, in both modes. With a simulated 30 fps network
camera, a picture was analysed about 0.03 s after it arrived, and this did not grow over time. The delay
of the camera and the network comes on top.

Known limits: falls that start from a seated position are often missed, because there
is no standing height to compare against. Results are from public datasets, not yet
from a live campus installation.

## How it works

```
video frame ──► YOLO11m-pose + BoT-SORT ──► per-person boxes + keypoints
                     │
                     ├──► Fall: standing height → sudden drop → stays down  ──► FALL
                     │
                     ├──► Fight: crop around close-together people, 16-frame
                     │      clip (~4 s) → R(2+1)D-18 → 2 consecutive hits   ──► FIGHT
                     │
                     └──► Restricted area: feet inside the drawn area
                            for about 1 s                                   ──► AREA
```

Falls and fights then open a draft incident report for the guard to review.
Alerts are drawn on the frame and pushed to the dashboard over a WebSocket.

## Live cameras

1. Click **Connect camera** and enter the camera's address, or use this computer's own camera.
   - CCTV camera: its `rtsp://` address
   - Android phone with the IP Webcam app: `http://<phone address>:8080/video`
2. Press **Start monitoring**. The line below the picture shows how far the analysis is behind the camera.

`live_camera.py` keeps only the newest picture. If detection is slower than the camera, it skips pictures
instead of queueing them. Pictures are numbered by the clock, so the time rules of the detectors stay
correct. If the connection is lost, it connects again by itself. Only incident reports are saved, not the
whole video. One camera or video runs at a time. An `rtsp://` camera has not been tested yet.

## Restricted areas

1. Choose a video or connect a camera, and pick its name in the camera list (or **+ Add camera…**).
2. Click **Restricted areas**, mark the corners of the floor area, then click the first corner to close it.
3. Name the zone, set its hours if it is not restricted all day, and save.
4. Start monitoring. A person whose feet stay in the zone for about 1 second raises one alert per entry.

Zones belong to a camera and are saved in `data/zones.json`. Hours follow this computer's clock when
monitoring starts, not the time the video was recorded. From the command line, add `--camera "Camera 01"`
to `run_video.py` or `main.py`. Tests: `python -m unittest discover tests`.

## Incident reports

Every fall or fight creates a draft report by itself: a clip (up to 2 minutes before the alert until 30 seconds
after it ends), snapshots, a timeline, and pictures of the people possibly involved and nearby,
with up to three of each person's clearest faces. Everybody is called "Unknown": faces are cut out, not matched. Alerts close
together join one report. Open **Reports** in the menu to review them:

- **Confirm incident** keeps the report and allows the PDF and clip to be exported.
- **False alarm** deletes the report with its video and pictures. Only time, camera and type are kept, for counting.

Reports and uploaded videos are deleted after 30 days, reviewed or not. Marking a false alarm does not delete the
uploaded source video. Reports contain no names. "Possibly involved" is based on distance only: when people
overlap in a fight, one person can appear twice, be missed, or have a picture of somebody else.

**There is no login yet.** Anyone who can open the dashboard can see the reports, so run it on this computer only
(`--host 127.0.0.1`).

## Accuracy check

`python tools/regress.py --tag check --clips path/to/clips` runs every labelled clip and scores it. Add `--baseline <folder>` to list
every clip whose alerts changed.

## Privacy by design

- No facial recognition. Incident reports do contain video, pictures and faces of people, without names
- No persistent identity: tracking IDs are short-lived and reset
- Falls and restricted areas use only bounding boxes and pose keypoints; the fight model looks at the video picture
  itself (a crop around people who are close together)
- Video is processed on the machine running CampusGuard and is not sent to any outside service
- Videos chosen in the dashboard are copied to `data/uploads` and deleted after 30 days

## Project structure

```
campusguard/
├── campusguard_core.py        # Shared detection engine (all detection settings)
├── live_camera.py             # Reads a live camera without falling behind
├── main.py                    # CLI: process one video, save annotated output
├── run_video.py               # Batch runner: videos/folders → annotated video + alert CSV
├── evaluate_events.py         # Event-level scoring against a labels CSV
├── make_labels_ur.py          # Build labels CSV for UR Fall clips
├── make_labels_cauca.py       # Build labels CSV for CAUCAFall clips
├── backend/
│   ├── app.py                 # FastAPI: upload, start/stop, MJPEG stream, WebSocket alerts, reports
│   ├── pipeline.py            # Runs the engine in a background thread for the dashboard
│   ├── incidents.py           # Incident reports: clips, snapshots, review, 30-day deletion
│   ├── faces.py               # Cuts out the clearest faces (no matching)
│   └── report_pdf.py          # PDF export of a confirmed report
├── frontend/                  # Dashboard and reports page (plain HTML / CSS / JS)
├── configs/
│   ├── botsort_cctv.yaml      # Tracker settings tuned for CCTV
│   └── labels_*.csv           # Evaluation labels (UR, CAUCAFall tune/test, RWF)
├── modules/
│   ├── fall/                  # Fall logic (fall_event.py) and the rule it is compared with
│   ├── fight/                 # Fight preprocessing + training
│   └── zones/                 # Restricted areas
├── tools/                     # Accuracy check, signal tracing and offline tuners
├── tests/                     # Automated tests
└── models/                    # Weights (not in git, see below)
```

## Installation

Needs Python 3.11 and an NVIDIA GPU. Install PyTorch first, then the rest:

```bash
git clone https://github.com/irl-raining/CampusGuard.git
cd CampusGuard
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

RTX 50-series cards need this CUDA 12.8 build. Do not use a CPU-only PyTorch build:
it is far too slow for real-time use.

### Model weights

Weights are not stored in git. The engine looks in `models/` first; the two
Ultralytics models are downloaded automatically if missing.

**The fight model is required.** Put `fight_r2plus1d_v3_s2.pt` in `models/` before
starting, otherwise monitoring stops with a "file not found" error.

| File | Used for | Where it comes from |
|---|---|---|
| `yolo11m-pose.pt` | pose + tracking | Ultralytics release (downloaded automatically on first use) |
| `yolov8n.pt` | experimental bag detection (command line only) | Ultralytics release (downloaded automatically on first use) |
| `fight_r2plus1d_v3_s2.pt` | fight detection | train it (below) or get it from the team |

To train the fight model, download RWF-2000, then:

```bash
python modules/fight/preprocess_rwf_v3.py --src path/to/RWF-2000
python modules/fight/train_fight_v3.py --stride 2
```

## Usage

### Dashboard

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8800
```

Open <http://localhost:8800>, choose a video or connect a camera, and press **Start monitoring**.

### Command line

```bash
# one video → annotated output
python main.py --video path/to/clip.mp4 --out data/output.mp4

# a whole folder → annotated videos + <clip>_alerts.csv
python run_video.py --video path/to/folder --out data/out
```

### Evaluation

```bash
python run_video.py --video data/clips/cauca --tag check --no-video
python evaluate_events.py --labels configs/labels_cauca_test.csv --tag check
```

Reports recall, detection delay, false alarms and false alarms per hour.

## Datasets and references

- **UR Fall Detection Dataset**: fall evaluation
- **CAUCAFall**: fall tuning (subjects 1–5) and held-out testing (subjects 6–10)
- **RWF-2000**: fight training and evaluation
- **YOLO11-pose / YOLOv8** (Ultralytics): pose estimation and person detection
- **BoT-SORT**: multi-object tracking
- **R(2+1)D-18** (Kinetics-400 pretrained, torchvision): fight action recognition
