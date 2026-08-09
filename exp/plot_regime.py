"""Figure: when does a training buffer matter?

Two views of the same finite-difference sweep.  ell_6 is the distance over which
the influence of boundary data falls to 1e-6 of its boundary value; a buffer can
only help where ell_6 is an appreciable fraction of the distance between the
evaluation domain and the training boundary.

  (a) ell_6 against the noise level, one curve per closed-loop dissipativity mu;
  (b) ell_6 against mu, one curve per noise level.

The shaded band marks the region in which the boundary influence is still
appreciable at the evaluation domain.  The benchmarks of Sections 7.4-7.6 sit
well below it, which is why their buffer sweeps are flat; the estimate of
Lemma 6.10 is not wrong there, only far from binding.
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figstyle import paper_rc

CAP = 1e9  # stand-in for "never reached inside the domain"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/regime_map_n800.json")
    ap.add_argument("--out", default="../figures/new/e1_regime_map.png")
    args = ap.parse_args()

    rows = json.load(open(args.input))
    L, Lev = rows[0]["L"], rows[0]["Lev"]
    gap = L - Lev                      # evaluation domain to training boundary

    def val(r):
        e = r["ell6"]
        return CAP if e is None or e != e else e

    paper_rc(11.0, frac=0.92)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    top = 1.6 * gap

    # ---- (a) against sigma_0 ----------------------------------------------
    ax = axes[0]
    mus = sorted({round(r["mu_closedloop"], 3) for r in rows})
    cmap = plt.get_cmap("viridis")
    for i, mu in enumerate(mus):
        sel = sorted([r for r in rows if round(r["mu_closedloop"], 3) == mu
                      and r["lam"] == 0.5], key=lambda r: r["sigma0"])
        if not sel:
            continue
        x = [r["sigma0"] for r in sel]
        y = [min(val(r), top) for r in sel]
        ax.plot(x, y, "o-", color=cmap(i / max(len(mus) - 1, 1)),
                label=fr"$\mu={mu:+.2f}$")
    ax.axhspan(0.25 * gap, top, color="0.85", zorder=0)
    ax.text(0.27, 0.9 * top, "buffer can matter", fontsize=12, color="0.35")
    ax.set_xscale("log"); ax.set_yscale("log")
    # log minor ticks collide at this text size; label the sampled values only
    sig_ticks = sorted({r["sigma0"] for r in rows})
    ax.set_xticks(sig_ticks)
    ax.set_xticklabels([f"{v:g}" for v in sig_ticks])
    ax.set_xticks([], minor=True)
    ax.set_xlabel(r"noise level $\sigma_0$")
    ax.set_ylabel(r"$\ell_6$")
    ax.set_title(r"(a) noise dependence  ($\lambda=0.5$)")
    ax.legend(title=r"dissipativity $\mu$")
    ax.grid(alpha=0.3, which="both")

    # ---- (b) against mu ----------------------------------------------------
    ax = axes[1]
    sigs = sorted({r["sigma0"] for r in rows})
    for i, s in enumerate(sigs):
        sel = sorted([r for r in rows if r["sigma0"] == s and r["lam"] == 2.0],
                     key=lambda r: r["mu_closedloop"])
        if not sel:
            continue
        x = [r["mu_closedloop"] for r in sel]
        y = [min(val(r), top) for r in sel]
        ax.plot(x, y, "s-", color=cmap(i / max(len(sigs) - 1, 1)),
                label=fr"$\sigma_0={s:g}$")
    ax.axhspan(0.25 * gap, top, color="0.85", zorder=0)
    ax.axvline(0.0, color="0.5", ls=":", lw=1.4)
    ax.set_yscale("log")
    ax.set_xlabel(r"dissipativity $\mu$ of $A-BK^\star$")
    ax.set_ylabel(r"$\ell_6$")
    ax.set_title(r"(b) dissipativity dependence  ($\lambda=2$)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)

    n_yes = sum(r["buffer_helps"] for r in rows)
    print(f"{n_yes}/{len(rows)} configurations in the shaded region")
    print("\nprediction-test candidates (same system, only sigma_0 differs):")
    for r in rows:
        if r["lam"] == 0.5 and r["beta"] == 1.0 and r["b_scale"] == 1.0:
            e = r["ell6"]
            print(f"  sigma_0={r['sigma0']:<5g} mu={r['mu_closedloop']:+.3f}  "
                  f"ell_6={'>%g' % r['L'] if (e is None or e != e) else '%.3f' % e}"
                  f"   -> buffer {'SHOULD' if r['buffer_helps'] else 'should NOT'} help")


if __name__ == "__main__":
    main()
