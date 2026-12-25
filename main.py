"""CampusGuard Vision - run detection on one video and save an annotated copy.

  python main.py --video clip.mp4
  python main.py --video clip.mp4 --out data/output.mp4 --camera "Camera 01"
"""

import os
import argparse

import cv2

from campusguard_core import Settings, load_models, CampusGuard, REPO_ROOT, ZONES_FILE
from zones import ZoneStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "combined_output.mp4"))
    ap.add_argument("--preset", default="v3", choices=["v3", "base"])
    ap.add_argument("--camera", help="use the restricted zones saved for this camera")
    a = ap.parse_args()

    zones = ZoneStore(ZONES_FILE).zones(a.camera) if a.camera else None
    s = Settings.preset(a.preset)
    models = load_models(s)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    eng, writer = CampusGuard(models, s), None
    print(f"Processing {a.video} on {models.device} ...")
    for fr in eng.run(a.video, zones=zones):
        for ev in fr.events:
            print(f"  {fr.t:6.1f}s  {ev.kind:<6} {ev.detail}")
        if writer is None:
            H, W = fr.frame.shape[:2]
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), eng.fps, (W, H))
        writer.write(fr.frame)
    if writer is not None:
        writer.release()
    print(f"Done. Output: {a.out}")


if __name__ == "__main__":
    main()
