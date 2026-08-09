"""Figure for E1: interior accuracy without boundary data.

Panels
  (a) interior L^inf error vs buffer width rho, semilog-y, one curve per lambda,
      with the rate predicted by Lemma 6.10 shown as a dashed reference and the
      measured residual floor as a horizontal band;
  (b) pointwise error vs distance to the training boundary (the boundary layer);
  (c) no boundary condition vs exact vs deliberately wrong Dirichlet data.

Also writes a CSV of measured decay rate kappa_hat against the theoretical
kappa_d = kappa / sqrt(d).
"""

import argparse
import collections
import csv
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(paths):
    recs = []
    for pat in paths:
        for fn in glob.glob(pat):
            with open(fn) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        recs.append(json.loads(line))
    return recs


def group(recs, keys):
    out = collections.defaultdict(list)
    for r in recs:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def mean_ci(vals, log=True):
    """Mean and 95% CI; computed in log space for error magnitudes."""
    a = np.asarray(vals, float)
    a = a[np.isfinite(a) & (a > 0)] if log else a[np.isfinite(a)]
    if a.size == 0:
        return np.nan, np.nan, np.nan
    b = np.log(a) if log else a
    m, s = b.mean(), b.std(ddof=1) if a.size > 1 else 0.0
    h = 1.96 * s / max(np.sqrt(a.size), 1)
    return (np.exp(m), np.exp(m - h), np.exp(m + h)) if log else (m, m - h, m + h)


def fit_rate(rho, err, floor_factor=3.0):
    """Slope of log(err) vs rho, restricted to the pre-floor (decaying) part."""
    rho, err = np.asarray(rho, float), np.asarray(err, float)
    o = np.argsort(rho)
    rho, err = rho[o], err[o]
    keep = err > floor_factor * err.min()
    if keep.sum() < 3:
        keep = np.arange(len(err)) < max(3, len(err) // 2)
    s = np.polyfit(rho[keep], np.log(err[keep]), 1)[0]
    return -s, keep.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=["results/e1_*.jsonl"])
    ap.add_argument("--out", default="../figures/new/e1_buffer_decay.png")
    ap.add_argument("--csv", default="results/e1_rates.csv")
    ap.add_argument("--metric", default="linf", choices=["linf", "rel_l2", "grad_linf"])
    ap.add_argument("--profile-rho", type=float, default=2.0)
    args = ap.parse_args()

    recs = load(args.inputs)
    if not recs:
        raise SystemExit("no records found")
    print(f"loaded {len(recs)} runs")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    # ---- (a) error vs buffer width, one curve per (d, lambda) --------------
    ax = axes[0]
    base = [r for r in recs if r["bc"] == "none"]
    rate_rows = []
    for (d, lam, s0), rs in sorted(group(base, ["d", "lam", "sigma0"]).items()):
        by_rho = group(rs, ["rho"])
        rho = sorted(k[0] for k in by_rho)
        m, lo, hi = zip(*[mean_ci([x[args.metric] for x in by_rho[(r,)]]) for r in rho])
        kd = rs[0]["kappa_d"]
        line, = ax.plot(rho, m, "o-", ms=4,
                        label=fr"$d={d},\ \lambda={lam:g}$  ($\kappa_d={kd:.2f}$)")
        ax.fill_between(rho, lo, hi, alpha=0.15, color=line.get_color())
        # predicted decay, anchored at the rho=0 measurement
        rr = np.linspace(min(rho), max(rho), 50)
        ax.plot(rr, m[0] * np.exp(-kd * (rr - rho[0])), "--", lw=1,
                color=line.get_color(), alpha=0.6)
        khat, n_used = fit_rate(rho, m)
        rate_rows.append(dict(d=d, lam=lam, sigma0=s0, B_D=rs[0]["B_D"],
                              kappa=rs[0]["kappa"], kappa_d=kd, kappa_hat=khat,
                              ratio=khat / kd if kd > 0 else np.nan,
                              n_points_fit=n_used,
                              p_inf_median=float(np.median([x["p_inf"] for x in rs]))))
    ax.set_yscale("log")
    ax.set_xlabel(r"buffer width $\varrho$")
    ax.set_ylabel(r"$\|\tilde{v}_n-V^\star\|_{L^\infty(D)}$" if args.metric == "linf"
                  else args.metric)
    ax.set_title("(a) interior error vs training-domain buffer\n"
                 "(dashed: rate predicted by Lemma 6.10)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    # ---- (b) boundary layer ------------------------------------------------
    ax = axes[1]
    sel = [r for r in base if abs(r["rho"] - args.profile_rho) < 1e-9]
    for (d, lam), rs in sorted(group(sel, ["d", "lam"]).items()):
        dist = np.asarray(rs[0]["profile"]["dist"])
        curves = np.array([r["profile"]["max_abs_err"] for r in rs
                           if len(r["profile"]["dist"]) == len(dist)])
        if curves.size == 0:
            continue
        med = np.exp(np.log(np.clip(curves, 1e-300, None)).mean(0))
        line, = ax.plot(dist, med, "-", label=fr"$d={d},\ \lambda={lam:g}$")
        kd = rs[0]["kappa_d"]
        ax.plot(dist, med[0] * np.exp(-kd * (dist - dist[0])), "--", lw=1,
                color=line.get_color(), alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\mathrm{dist}(x,\partial D_{\mathrm{train}})$")
    ax.set_ylabel(r"$\max|\tilde{v}_n-V^\star|$")
    ax.set_title(rf"(b) boundary layer at $\varrho={args.profile_rho:g}$")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    # ---- (c) boundary-condition ablation -----------------------------------
    ax = axes[2]
    has_bc = sorted({r["bc"] for r in recs})
    if len(has_bc) > 1:
        for bc, style in (("none", "o-"), ("exact", "s--"), ("zero", "^:")):
            rs = [r for r in recs if r["bc"] == bc]
            if not rs:
                continue
            by_rho = group(rs, ["rho"])
            rho = sorted(k[0] for k in by_rho)
            m, lo, hi = zip(*[mean_ci([x[args.metric] for x in by_rho[(r,)]]) for r in rho])
            line, = ax.plot(rho, m, style, ms=4, label={
                "none": "no BC (ours)", "exact": r"exact BC $V^\star$",
                "zero": r"wrong BC $\tilde{v}\equiv 0$"}[bc])
            ax.fill_between(rho, lo, hi, alpha=0.15, color=line.get_color())
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "run with --bc-ablation", ha="center", va="center",
                transform=ax.transAxes, fontsize=9, color="0.5")
    ax.set_xlabel(r"buffer width $\varrho$")
    ax.set_ylabel(r"$\|\tilde{v}_n-V^\star\|_{L^\infty(D)}$")
    ax.set_title("(c) boundary data: none / exact / wrong")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)

    if rate_rows:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rate_rows[0]))
            w.writeheader()
            w.writerows(rate_rows)
        print("wrote", args.csv)
        print(f"\n{'d':>4}{'lam':>7}{'B_D':>9}{'kappa_d':>10}{'kappa_hat':>11}"
              f"{'ratio':>8}{'p_inf':>10}")
        for r in rate_rows:
            print(f"{r['d']:>4}{r['lam']:>7g}{r['B_D']:>9.2f}{r['kappa_d']:>10.3f}"
                  f"{r['kappa_hat']:>11.3f}{r['ratio']:>8.1f}{r['p_inf_median']:>10.2e}")


if __name__ == "__main__":
    main()
