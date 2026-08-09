"""Figure for E1a: sharpness of the interior attenuation estimate.

  (a) one dimension, constant drift: realized rate against the lemma's kappa,
      over lambda, sigma and both signs of the drift.  Points on the diagonal
      mean the estimate is attained.
  (b) two dimensions, constant drift: realized rate against kappa and against
      kappa_d = kappa/sqrt(d), isolating the dimensional factor.
  (c) two dimensions, LQR closed-loop drift b(x) = (A - B K*) x: the decay
      profile, with the lemma's rate and the realized rate.
"""

import argparse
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


def load(pats):
    recs = []
    for pat in pats:
        for fn in glob.glob(pat):
            with open(fn) as f:
                recs += json.load(f)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+",
                    default=["results/e1a_a_final.json", "results/e1a_fixed2.json"])
    ap.add_argument("--out", default="../figures/new/e1_attenuation.png")
    ap.add_argument("--threshold", default="results/e1a_threshold.json")
    args = ap.parse_args()

    recs = load(args.inputs)
    try:
        thr = {(r["lam"], r["sigma"]): r for r in json.load(open(args.threshold))}
    except Exception:
        thr = {}
    A = [r for r in recs if r["part"] == "a"]
    B = [r for r in recs if r["part"] == "b"]
    C = [r for r in recs if r["part"] == "c"]
    print(f"loaded {len(A)} 1d, {len(B)} 2d-constant, {len(C)} 2d-LQR rows")

    paper_rc(13.5)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))

    # ---- (a) 1d sharpness -------------------------------------------------
    # Plotted as realized/predicted against kappa rather than rate against
    # rate: on a log-log diagonal the interesting 3-12% b=0 deviation is
    # invisible, and the b != 0 exactness reads as "roughly on a line" instead
    # of "exactly one".  The ratio axis shows both, matches panel (b), and
    # needs only a two-group encoding (b != 0 filled, b = 0 open).
    ax = axes[0]
    bn = [r for r in A if r["b"] != 0]
    b0 = [r for r in A if r["b"] == 0]
    # the reference level at one is unlabeled dotted, as in panel (b): the
    # axis label already says realized/predicted, and dropping the legend
    # entry keeps the box small enough for the print-sized fonts
    ax.axhline(1.0, color="k", ls=":", lw=plt.rcParams["lines.linewidth"])
    ax.plot([r["kappa_lemma"] for r in bn],
            [r["kappa_obs"] / r["kappa_lemma"] for r in bn],
            "o", color="tab:red", zorder=3, label=r"$b\neq0$")
    ax.plot([r["kappa_lemma"] for r in b0],
            [r["kappa_obs"] / r["kappa_lemma"] for r in b0],
            "o", mfc="none", color="tab:blue", zorder=3, label=r"$b=0$")
    ax.set_xscale("log")
    ax.set_ylim(0.84, 1.06)
    ax.set_xlabel(r"predicted $\kappa$")
    ax.set_ylabel("realized / predicted")
    ax.set_title("(a) $d=1$")
    ax.legend(loc="lower right", handlelength=1.0)
    ax.grid(alpha=0.3)

    # ---- (b) 2d: the sqrt(d) factor ---------------------------------------
    ax = axes[1]
    x = np.arange(len(B))
    order = np.argsort([r["kappa_lemma"] for r in B])
    B = [B[i] for i in order]
    ax.plot(x, [r["kappa_deep"] / r["kappa_lemma"] for r in B], "o-",
            label=r"$/\ \kappa$")
    ax.plot(x, [r["kappa_deep"] / r["kappa_d"] for r in B], "s--",
            label=r"$/\ \kappa_d$")
    ax.axhline(1.0, color="k", ls=":", lw=1.4)
    ax.axhline(np.sqrt(2), color="tab:orange", ls=":", lw=1.4)
    ax.text(0.02, np.sqrt(2), r"  $\sqrt{2}$", color="tab:orange",
            va="bottom", fontsize=12, transform=ax.get_yaxis_transform())
    # The per-configuration labels do not fit once the text is sized to be
    # readable in print; the configurations are listed in the caption and the
    # point of the panel is the two levels, not which config is which.
    ax.set_xticks(x[::3])
    ax.set_xticklabels([str(i + 1) for i in x[::3]])
    ax.set_xlabel("configuration")
    ax.set_ylabel("realized / predicted")
    ax.set_title(r"(b) $d=2$")
    ax.legend(loc="center right")
    ax.grid(alpha=0.3, axis="y")

    # ---- (c) LQR closed-loop drift ----------------------------------------
    ax = axes[2]
    cmap2 = plt.get_cmap("viridis")
    for i, r in enumerate(sorted(C, key=lambda q: (q["lam"], q["sigma"]))):
        dist = np.asarray(r["profile_dist"])
        prof = np.asarray(r["profile"], dtype=float)
        m = np.isfinite(prof) & (prof > 0)
        c = cmap2(i / max(len(C) - 1, 1))
        t = thr.get((r["lam"], r["sigma"]))
        # measured/predicted ell_6 are tabulated in Table 4; the legend only
        # has room to identify the curve
        lab = fr"$\lambda={r['lam']:g},\ \sigma={r['sigma']:g}$"
        ax.semilogy(dist[m], prof[m], "-", color=c, label=lab)
        d0 = dist[m][0]
        ax.semilogy(dist[m], prof[m][0] * np.exp(-r["kappa_d"] * (dist[m] - d0)),
                    ":", color=c)
    ax.set_xlabel(r"$\mathrm{dist}(x,\partial U)$")
    ax.set_ylabel(r"$\max|w|$")
    ax.set_ylim(1e-14, 2)
    ax.set_title("(c) dissipative drift")
    ax.legend(ncol=2, loc="lower left", columnspacing=0.8, handlelength=1.1)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)

    # summary numbers for the text
    ratios = [r["kappa_obs"] / r["kappa_lemma"] for r in A if r["b"] != 0]
    print(f"\n1d (b != 0): realized/kappa in "
          f"[{min(ratios):.4f}, {max(ratios):.4f}] over {len(ratios)} configs")
    rb = [r["kappa_deep"] / r["kappa_lemma"] for r in B]
    print(f"2d constant: realized/kappa in [{min(rb):.3f}, {max(rb):.3f}] "
          f"over {len(rb)} configs")
    rc = [r["deep_over_kappa_d"] for r in C]
    print(f"2d LQR     : realized/kappa_d in [{min(rc):.2f}, {max(rc):.2f}] "
          f"over {len(rc)} configs")
    tt = [r["tightness"] for r in A]
    print(f"1d bound tightness in [{min(tt):.3f}, {max(tt):.3f}] (<=1 means it holds)")


if __name__ == "__main__":
    main()
