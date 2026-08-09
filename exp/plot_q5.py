"""Figure for Section 7.6: the per-update curves and the decoupling panel.

  (a) pendulum: closed gap after every policy update.  Unanchored (faded):
      base box vs 1.5x buffer -- the buffer raises the first-update peak but
      the iteration cycles and erodes.  Anchored (solid): both boxes reach
      gap ~1 at the first update and hold it.
  (b) quadrotor: gap to the linearized-LQR baseline per update (4000 inner
      steps), with the 1200-step final values marked -- per-update budget sets
      the degradation rate.
  (c) value error against closed-loop gap across all unanchored pendulum
      runs (best policies carry the worst value errors), with the
      anchored+accept runs breaking the decoupling at (1.0, 0.40).
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figstyle import paper_rc


def load(pat):
    out = []
    for fn in glob.glob(pat):
        with open(fn) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def curves(rows):
    cs = []
    for r in rows:
        tr = [(h["iter"], h["gap_ref"]) for h in r["per_iter"] if "gap_ref" in h]
        cs.append(tr)
    return cs


paper_rc(11.0)
fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.4))
axes = axes.ravel()

# ---- (a) pendulum ---------------------------------------------------------
ax = axes[0]
for pat, lab, c, al in (("results/q5_pend_curve_L1.0.jsonl",
                         "Base", "tab:red", 0.35),
                        ("results/q5_pend_curve.jsonl",
                         "Buffered", "tab:blue", 0.35),
                        ("results/q5_fix3_L1.0.jsonl",
                         "Base, Anchored", "tab:red", 0.9),
                        ("results/q5_fix3_L1.5.jsonl",
                         "Buffered, Anchored", "tab:blue", 0.9)):
    rows = [r for r in load(pat)
            if r.get("env") == "pendulum" and r.get("mode") == "pi"]
    for i, tr in enumerate(curves(rows)):
        it, g = zip(*tr)
        # n = 0 is the zero initial policy: gap = 0 by definition
        it, g = (0,) + it, (0.0,) + g
        ax.plot(it, g, "o-" if al > 0.5 else "o--", color=c, alpha=al,
                ms=4, label=lab if i == 0 else None)
ax.axhline(1.0, color="k", ls=":", label="grid-optimal", lw=1.4)
ax.set_xlabel("policy update $n$")
ax.set_ylabel("gap closed")
ax.set_title("(a) pendulum: unanchored (faded) vs anchored")
ax.legend(loc="center right", fontsize=9)
ax.grid(alpha=0.3)

# ---- (b) quadrotor: same budget, collocation measure changed --------------
ax = axes[1]
for pat, lab, c in (("results/q5_quadtune_nc8192_it4000.jsonl",
                     "uniform collocation", "tab:red"),
                    ("results/q5_quadbank.jsonl",
                     "on-policy collocation", "tab:blue")):
    first = True
    for tr in curves(load(pat)):
        it, g = zip(*tr)
        ax.plot(it, g, "o-", color=c, alpha=0.85,
                label=lab if first else None)
        first = False
ax.axhline(1.0, color="k", ls=":", label="LQR", lw=1.4)
ax.set_xlabel("policy update $n$")
ax.set_ylabel("LQR gap closed")
ax.set_title(r"(b) quadrotor, $N_{\mathrm{eval}}=4000$")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)

# ---- (c) decoupling -------------------------------------------------------
ax = axes[2]
pts = []
for pat, mark, lab in (("results/q5_pend_final.jsonl", "o", "Stopped"),
                       ("results/q5_pend_direct_L1.5.jsonl", "s", "final"),
                       ("results/q5_diag_L*_it*.jsonl", "^", None),
                       ("results/q5_pend_swingbox.jsonl", "o", None),
                       ("results/q5_pend_fine.jsonl", "o", None)):
    rows = [r for r in load(pat) if r.get("env") == "pendulum"]
    first = True
    for r in rows:
        if "value_err" not in r or r.get("gap_closed") is None:
            continue
        ax.plot(r["gap_closed"], r["value_err"]["rel_l2"], mark,
                color="tab:blue" if mark == "o" else
                ("tab:orange" if mark == "s" else "tab:gray"),
                alpha=0.75, label=(lab if first else None))
        first = False
rows = [r for r in load("results/q5_fix2_anchor_accept20.jsonl")
        if r.get("env") == "pendulum" and r.get("mode") == "pi"]
first = True
for r in rows:
    if "value_err" not in r or r.get("gap_closed") is None:
        continue
    ax.plot(r["gap_closed"], r["value_err"]["rel_l2"], "*",
            color="tab:green", ms=13, alpha=0.9,
            label="Anchored $+$ Accepted" if first else None)
    first = False
ax.set_xlabel("gap closed")
ax.set_ylabel(r"rel. $L^2$ value error")
ax.set_title("(c) value error vs. policy quality")
ax.legend()
ax.grid(alpha=0.3)

# ---- (d) what the iteration erodes ---------------------------------------
ax = axes[3]
cv = json.load(open("results/pend_conv_curve.json"))
it = cv["iter"]
ax.plot(it, cv["verr"], "o-", color="tab:red", label="value error")
ax.set_xlabel("policy update $n$")
ax.set_ylabel(r"rel. $L^2$ value error")
ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.plot(it, cv["sign"], "s--", color="tab:blue", label="sign agreement")
ax2.axhline(0.5, color="0.5", ls=":", lw=1.2)
ax2.set_ylabel("sign agreement of $dv/d\\dot{\\theta}$")
ax2.set_ylim(0.4, 1.0)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center")
ax.set_title("(d) value error and sign agreement")

fig.tight_layout()
out = "../figures/new/q5_pendulum.png"
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
fig.savefig(out, dpi=160)
print("wrote", out)
