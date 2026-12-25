"""Cache RWF-2000 as small frame arrays for fight training.

Keeps 40 frames of each 5 s clip (about 8 per second). With fewer, fast punches fall between two
frames. Training and live detection both take 16-frame windows at this rate.

  python modules/fight/preprocess_rwf_v3.py --src path/to/RWF-2000

Clips that are already cached are skipped.
"""

import argparse
import os

import cv2
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "data", "rwf_cache_v3")
NUM_FRAMES = 40
SIZE = 128
VIDEO_EXT = (".avi", ".mp4", ".mkv", ".mov")


def load_clip(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    cap.release()
    if len(frames) < 8:
        return None
    idx = np.linspace(0, len(frames) - 1, NUM_FRAMES).astype(int)
    return np.stack([frames[i] for i in idx]).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="RWF-2000 folder with train/ and val/")
    a = ap.parse_args()
    total = 0
    for split in ("train", "val"):
        for cls in ("Fight", "NonFight"):
            src = os.path.join(a.src, split, cls)
            dst = os.path.join(OUT_DIR, split, cls)
            os.makedirs(dst, exist_ok=True)
            files = sorted(f for f in os.listdir(src) if f.lower().endswith(VIDEO_EXT))
            done = failed = 0
            for n, fn in enumerate(files):
                out = os.path.join(dst, os.path.splitext(fn)[0] + ".npy")
                if not os.path.exists(out):
                    clip = load_clip(os.path.join(src, fn))
                    if clip is None:
                        failed += 1
                        continue
                    np.save(out, clip)
                done += 1
                if (n + 1) % 200 == 0:
                    print(f"  {split}/{cls} {n + 1}/{len(files)}", flush=True)
            print(f"{split}/{cls}: cached {done}, failed {failed}", flush=True)
            total += done
    print(f"Done: {total} clips -> {OUT_DIR}")


if __name__ == "__main__":
    main()
