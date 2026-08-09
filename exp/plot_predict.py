"""Figure: the buffer prediction test.

The finite-difference regime map (regime_map.py) computes, for each problem, the
distance ell_6 over which the influence of boundary data falls to 1e-6.  For the
system used here it predicts, holding everything fixed except the noise level,

    sigma_0 = 0.25 -> ell_6 = 0.23  -> a buffer should not help
    sigma_0 = 1.0  -> ell_6 = 3.23  -> a buffer should help

The panels test that prediction with the PINN itself.  Both outcomes are shown;
the point is the contrast between them, not either curve on its own.

  (a) interior error against buffer width at both noise levels;
  (b) the measured sup-norm residual against buffer width, which rises in both
      cases because a wider box cannot be sampled at matched density -- this is
      the competing term in the estimate, and it is what turns (a) into a U;
  (c) the two effects separated: interior error against measured residual.
"""

import argparse
import collections
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figstyle import paper_rc

ELL6 = {0.25: 0.233, 1.0: 3.229}          # from results/regime_map_n800.json


def load(fn):
    with open(fn) as f:
        return [json.loads(l) for l in f if l.strip()]


def geo(v):
    a = np.clip(np.asarray(v, float), 1e-300, None)
    return float(np.exp(np.log(a).mean()))


def band(v):
    a = np.clip(np.asarray(v, float), 1e-300, None)
    lg = np.log(a)
    m, s = lg.mean(), (lg.std(ddof=1) if a.size > 1 else 0.0)
    h = 1.96 * s / max(np.sqrt(a.size), 1)
    return np.exp(m), np.exp(m - h), np.exp(m + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", default=None)
    ap.add_argument("--hi", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lp", action="store_true",
                    help="plot the theorem-aligned L^p residual p_hat "
                         "(p = d+1) instead of the sampled maximum residual")
    args = ap.parse_args()
    tag = "_lp" if args.lp else ""
    args.lo = args.lo or f"results/e1_predict_lo{tag}_d2.jsonl"
    args.hi = args.hi or f"results/e1_predict_hi{tag}_d2.jsonl"
    args.out = args.out or f"../figures/new/e1_buffer_decay{tag}.png"
    key = "p_hat" if args.lp else "p_inf"
    rlab = r"$\widehat{\tau}$" if args.lp else r"$\hat p^\infty$"

    series = []
    for fn in (args.lo, args.hi):
        rows = load(fn)
        by = collections.defaultdict(list)
        for r in rows:
            by[r["rho"]].append(r)
        rho = sorted(by)
        s0 = rows[0]["sigma0"]
        series.append(dict(
            sigma0=s0, rho=np.array(rho),
            err=np.array([band([r["linf"] for r in by[k]]) for k in rho]),
            pinf=np.array([geo([r[key] for r in by[k]]) for k in rho]),
            n=[by[k][0]["n_colloc"] for k in rho]))

    paper_rc(13.5)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    colors = {0.25: "tab:blue", 1.0: "tab:red"}

    ax = axes[0]
    for s in series:
        c = colors[s["sigma0"]]
        # the ell_6 values and what they predict are stated in the caption;
        # spelling them out here makes the legend wider than the panel
        lab = fr"$\sigma_0={s['sigma0']:g}$"
        ax.plot(s["rho"], s["err"][:, 0], "o-", color=c, label=lab)
        ax.fill_between(s["rho"], s["err"][:, 1], s["err"][:, 2], color=c, alpha=0.15)
        j = int(np.argmin(s["err"][:, 0]))
        ax.plot(s["rho"][j], s["err"][j, 0], "*", color=c, zorder=5)
    ax.set_yscale("log")
    ax.set_xlabel(r"buffer width $\varrho$")
    ax.set_ylabel(r"$\|\tilde v_n-V^\star\|_{L^\infty(D)}$")
    ax.set_title("(a) interior error vs. buffer")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    for s in series:
        ax.plot(s["rho"], s["pinf"], "s--", color=colors[s["sigma0"]],
                label=fr"$\sigma_0={s['sigma0']:g}$")
    ax.set_yscale("log")
    ax.set_xlabel(r"buffer width $\varrho$")
    ax.set_ylabel(rlab + r" on $D_{\mathrm{train}}$")
    ax.set_title("(b) the competing term")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[2]
    for s in series:
        c = colors[s["sigma0"]]
        ax.plot(s["pinf"], s["err"][:, 0], "o-", color=c,
                label=fr"$\sigma_0={s['sigma0']:g}$")
        for k, r in enumerate(s["rho"]):
            ax.annotate(fr"$\varrho$={r:g}", (s["pinf"][k], s["err"][k, 0]),
                        fontsize=10, color=c,
                        textcoords="offset points", xytext=(4, 4))
    if args.lp:
        # slope-one guide: the residual-dominated regime of the estimate,
        # anchored at the low-noise sweep's first point
        s0 = series[0]
        xx = np.array([min(s["pinf"].min() for s in series),
                       max(s["pinf"].max() for s in series)])
        ax.plot(xx, s0["err"][0, 0] * xx / s0["pinf"][0], "k:", lw=1.2,
                label="slope 1", zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("measured " + rlab)
    ax.set_ylabel(r"$\|\tilde v_n-V^\star\|_{L^\infty(D)}$")
    ax.set_title("(c) the terms separated")
    ax.legend()
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)

    for s in series:
        j = int(np.argmin(s["err"][:, 0]))
        print(f"  sigma_0={s['sigma0']:<5g} ell_6={ELL6[s['sigma0']]:.2f}  "
              f"best rho={s['rho'][j]:g}  err {s['err'][0,0]:.2e} -> "
              f"{s['err'][j,0]:.2e}  (x{s['err'][0,0]/s['err'][j,0]:.1f})")


if __name__ == "__main__":
    main()
