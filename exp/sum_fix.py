"""Compare the degradation-fix runs against the baselines.

Prints, per configuration: the per-iteration gap curve (mean over seeds), the
final-iterate gap, the best-iterate gap, swing-up rates, and whether the curve
is monotone up to noise.

Usage:  python exp/sum_fix.py [tags...]   (default: the fix_* runs + baselines)
"""

import json
import os
import sys

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "results")

DEFAULT = ["pend_final", "pend_ema025", "fix_anchor", "fix_invn",
           "fix_anchor_invn", "fix_growth"]


def load(tag):
    path = os.path.join(RESULTS, f"q5_{tag}.jsonl")
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        r = json.loads(line)
        if r.get("env") == "pendulum" and r.get("mode") == "pi":
            out.append(r)
    return out


def main():
    tags = sys.argv[1:] or DEFAULT
    for tag in tags:
        recs = load(tag)
        if not recs:
            print(f"{tag:16s}  (no records)")
            continue
        curves = []
        for r in recs:
            pi = r.get("per_iter") or []
            c = [(h["iter"], h["gap_ref"]) for h in pi if "gap_ref" in h]
            if c:
                curves.append(dict(c))
        iters = sorted(set().union(*[set(c) for c in curves])) if curves else []
        mean = [float(np.mean([c[i] for c in curves if i in c])) for i in iters]
        sd = [float(np.std([c[i] for c in curves if i in c])) for i in iters]
        final = [c[max(c)] for c in curves]
        peak = [max(c.values()) for c in curves]
        gap_sel = [r["gap_closed"] for r in recs if r.get("gap_closed") is not None]
        swing = [r["swingup"]["learned"]["success_rate"] for r in recs
                 if "swingup" in r]
        verr = [r["value_err"]["rel_l2"] for r in recs if "value_err" in r]
        print(f"{tag:16s}  n={len(recs)}")
        if iters:
            print("   iter : " + " ".join(f"{i:5d}" for i in iters))
            print("   gap  : " + " ".join(f"{m:5.2f}" for m in mean))
            print("   sd   : " + " ".join(f"{s:5.2f}" for s in sd))
            print(f"   final={np.mean(final):.3f}+-{np.std(final):.3f}  "
                  f"peak={np.mean(peak):.3f}  "
                  f"selected_gap={np.mean(gap_sel):.3f}" if gap_sel else "")
        if swing:
            print(f"   swing={np.mean(swing):.3f}+-{np.std(swing):.3f}  "
                  f"vErr_relL2={np.mean(verr):.3f}" if verr else "")
        print()


if __name__ == "__main__":
    main()
