"""Accuracy check: run every labelled clip and score the alerts.

  python tools/regress.py --clips data/clips
  python tools/regress.py --clips data/clips --baseline <folder> --baseline-tag <tag>
  python tools/regress.py --compare-only ...      (score existing results, no GPU needed)

With a baseline it also lists every clip whose alerts changed. Takes 20 to 25 minutes on an
RTX 5060 Laptop GPU. Results go to data/regress/<set>/: each set needs its own folder because the
same clip name exists in rwf_fight and rwf_normal. Bags are off, these datasets do not label them.
"""

import argparse
import glob
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from evaluate_events import load_alerts, load_labels, print_summary, score  # noqa: E402

# set (= labels file) -> clip folders below --clips. Two halves of about equal length run together;
# more than two would not fit in 16 GB of RAM.
HALVES = [{"cauca": ["cauca"]},
          {"ur": ["ur/falls", "ur/adl"], "rwf_normal": ["rwf_normal"], "rwf_fight": ["rwf_fight"]}]


def run_half(sets, a):
    jobs = [(name, folder) for name, folders in sets.items() for folder in folders]
    code = "; ".join(["import subprocess, sys"] + [
        "subprocess.run(" + repr([sys.executable, "run_video.py", "--video", os.path.join(a.clips, folder),
                                  "--no-bags", "--no-video", "--tag", a.tag,
                                  "--out", os.path.join(a.out, name)] + (["--fight-log"] if a.fight_log else []))
        + ", check=True)" for name, folder in jobs])
    log = open(os.path.join(a.out, f"log_{jobs[0][0]}.txt"), "w")
    return subprocess.Popen([sys.executable, "-c", code], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=os.path.join(REPO, "data", "clips"))
    ap.add_argument("--out", default=os.path.join(REPO, "data", "regress"))
    ap.add_argument("--tag", default="check")
    ap.add_argument("--baseline")
    ap.add_argument("--baseline-tag", default="final")
    ap.add_argument("--fight-log", action="store_true")
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if not a.compare_only:
        codes = [p.wait() for p in [run_half(h, a) for h in HALVES]]
        if any(codes):
            sys.exit(f"a run failed, see {a.out}\\log_*.txt")

    failed = False
    for name in [n for h in HALVES for n in h]:
        clips, events = load_labels(os.path.join(REPO, "configs", f"labels_{name}.csv"))
        stats, _, missing, n = score(clips, events, os.path.join(a.out, name), a.tag, {}, False)
        print_summary(f"{name} [{a.tag}]", stats, 0.0, missing, n)
        failed |= bool(missing)
        if not a.baseline:
            continue
        sub = os.path.join(a.baseline, name)
        base = sub if glob.glob(os.path.join(sub, "*_alerts.csv")) else a.baseline
        same = 0
        for c in clips:
            new, old = load_alerts(os.path.join(a.out, name), c, a.tag), load_alerts(base, c, a.baseline_tag)
            if new is not None and new == old:
                same += 1
            else:
                print(f"    changed {c}: {old} -> {new}")
        print(f"  same alerts as baseline: {same}/{len(clips)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
