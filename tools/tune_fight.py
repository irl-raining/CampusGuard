r"""
Replay <dir>/<set>/*_<tag>_fightchecks.csv (tools/regress.py --fight-log) with different fight
alert settings and score them at clip level. The defaults and the alert rule are the ones the
running system uses (campusguard_core.Settings), including the high-confidence bypass.
<set> is the name of a labels file: rwf_fight, rwf_normal, ur, cauca. Keeping sets apart matters:
the same clip name exists in both rwf_fight and rwf_normal.

  python tools/tune_fight.py
  python tools/tune_fight.py --grid thr=0.5,0.6,0.7 frac=0,0.2,0.3 bypass=0.9,0.97,1.01 consec=1,2,3

A clip counts as "fight" if its labels list a FIGHT event, else as "no fight".
recall  = fight clips with >= 1 alert       FA clips = no-fight clips with >= 1 alert
"""

import os
import csv
import sys
import glob
import argparse
import itertools

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from campusguard_core import Settings  # noqa: E402

SETS = ["rwf_fight", "rwf_normal", "ur", "cauca"]


def pick(r, source):
    """source: prob (as logged) | full | crop | max"""
    if source == "prob" or "prob_full" not in r:
        return float(r["prob"])
    pf, pc = float(r["prob_full"]), float(r["prob_crop"])
    if source == "full" or pc < 0:
        return pf
    return pc if source == "crop" else max(pf, pc)


def load_checks(root, tag, source="prob"):
    """{(set, clip): checks}"""
    out = {}
    for p in glob.glob(os.path.join(root, "*", f"*_{tag}_fightchecks.csv")):
        clip = (os.path.basename(os.path.dirname(p)), os.path.basename(p)[: -len(f"_{tag}_fightchecks.csv")])
        with open(p, newline="") as f:
            out[clip] = [(float(r["t"]), pick(r, source), float(r["close_frac"]))
                         for r in csv.DictReader(f)]
    return out


def load_truth():
    truth = {}
    for name in SETS:
        p = os.path.join(REPO, "configs", f"labels_{name}.csv")
        if not os.path.exists(p):
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                truth.setdefault((name, r["clip"]), False)
                if r["type"].strip().upper() == "FIGHT":
                    truth[(name, r["clip"])] = True
    return truth


def fires(checks, thr, frac, bypass, consec):
    streak = 0
    for t, prob, cf in checks:
        ok = prob >= thr and (cf >= frac or prob >= bypass)
        streak = streak + 1 if ok else 0
        if streak >= consec:
            return t
    return None


def score(checks, truth, thr, frac, bypass, consec):
    fp_n = tp_n = hit = fa = 0
    per = []
    for clip, ch in checks.items():
        if clip not in truth:
            continue
        t = fires(ch, thr, frac, bypass, consec)
        if truth[clip]:
            tp_n += 1
            hit += t is not None
        else:
            fp_n += 1
            fa += t is not None
        per.append((clip, truth[clip], t))
    return hit, tp_n, fa, fp_n, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(REPO, "data", "regress"))
    ap.add_argument("--tag", default="check")
    ap.add_argument("--grid", nargs="*")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--source", default="prob", choices=["prob", "full", "crop", "max"])
    a = ap.parse_args()
    checks, truth = load_checks(a.dir, a.tag, a.source), load_truth()
    s = Settings()
    base = dict(thr=s.fight_threshold, frac=s.gate_min_frac if s.fight_gate else 0.0,
                bypass=s.gate_bypass_prob, consec=s.fight_consecutive)
    for kv in a.set:
        k, v = kv.split("=")
        base[k] = float(v)

    if a.grid:
        grid = {kv.split("=")[0]: [float(x) for x in kv.split("=")[1].split(",")] for kv in a.grid}
        keys = list(grid)
        rows = []
        for combo in itertools.product(*[grid[k] for k in keys]):
            p = dict(base, **dict(zip(keys, combo)))
            hit, tp_n, fa, fp_n, _ = score(checks, truth, p["thr"], p["frac"], p["bypass"], int(p["consec"]))
            rows.append((hit - 2 * fa, hit, fa, combo, tp_n, fp_n))
        rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
        print("  ".join(keys) + "   | fights caught | false-alarm clips")
        for _, hit, fa, combo, tp_n, fp_n in rows[:15]:
            print("  ".join(f"{v:g}" for v in combo) + f"   | {hit}/{tp_n}  | {fa}/{fp_n}")
        return

    hit, tp_n, fa, fp_n, per = score(checks, truth, base["thr"], base["frac"], base["bypass"], int(base["consec"]))
    for clip, is_fight, t in sorted(per):
        clip = "/".join(clip)
        if is_fight and t is None:
            print(f"  {clip:<22} fight MISSED")
        elif not is_fight and t is not None:
            print(f"  {clip:<22} false alarm @{t:.1f}s")
    print(f"\nfights caught {hit}/{tp_n} | false-alarm clips {fa}/{fp_n} | {base}")


if __name__ == "__main__":
    main()
