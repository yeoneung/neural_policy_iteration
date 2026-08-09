"""Figures for Q3 (policy iteration vs direct HJB) and Q4 (scaling + ansatz).

The default globs are restricted to the *_main* tag on purpose: a bare
results/q3_*.jsonl also matches the smoke files, whose runs use a hundredth of
the budget, and mixing them into the figures silently corrupts them.

Q3:  (a) relative L2 error against wall-clock, one panel per dimension;
     (b) final accuracy and achieved sup-norm residual, PI vs direct.

Q4:  (a) relative L2 against policy-iteration index for each d;
     (b) final accuracy and cost (wall-clock, peak memory) against d;
     (c) the ansatz ablation as a grouped bar chart.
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
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figstyle import paper_rc


def load(pats):
    recs = []
    for pat in pats:
        for fn in glob.glob(pat):
            with open(fn) as f:
                recs += [json.loads(l) for l in f if l.strip()]
    return recs


def geo(vals):
    a = np.clip(np.asarray(vals, float), 1e-300, None)
    return float(np.exp(np.log(a).mean()))


def geo_ci(vals):
    a = np.clip(np.asarray(vals, float), 1e-300, None)
    lg = np.log(a)
    m, s = lg.mean(), (lg.std(ddof=1) if a.size > 1 else 0.0)
    h = 1.96 * s / max(np.sqrt(a.size), 1)
    return float(np.exp(m)), float(np.exp(m - h)), float(np.exp(m + h))


def fig_q3(recs, out):
    dims = sorted({r["d"] for r in recs})
    n = len(dims) + 1
    ncol = 2 if n == 4 else n
    nrow = -(-n // ncol)
    w = 5.5 * ncol if ncol == 2 else 4.5 * ncol
    paper_rc(w)
    fig, axes = plt.subplots(nrow, ncol, figsize=(w, 4.3 * nrow))
    axes = np.atleast_1d(axes).ravel()
    styles = {"pi": ("o-", "PINN-PI"), "direct": ("s--", "direct HJB")}

    for j, d in enumerate(dims):
        ax = axes[j]
        for mode, (st, lab) in styles.items():
            rs = [r for r in recs if r["d"] == d and r["mode"] == mode]
            if not rs:
                continue
            n = min(len(r["history"]) for r in rs)
            t = np.mean([[h["total_time_s"] for h in r["history"][:n]] for r in rs], 0)
            e = np.array([[h["rel_l2"] for h in r["history"][:n]] for r in rs])
            m = np.exp(np.log(np.clip(e, 1e-300, None)).mean(0))
            ax.plot(t, m, st, label=lab)
        ax.set_yscale("log")
        ax.set_xlabel("wall-clock (s)")
        if j == 0:
            ax.set_ylabel(r"relative $L^2$ error on $D$")
        ax.set_title(f"$d={d}$")
        ax.legend()
        ax.grid(alpha=0.3)

    ax = axes[-1]
    w = 0.36
    xs = np.arange(len(dims))
    for k, (mode, (_, lab)) in enumerate(styles.items()):
        ys, los, his = [], [], []
        for d in dims:
            v = [r["rel_l2"] for r in recs if r["d"] == d and r["mode"] == mode]
            m, lo, hi = geo_ci(v) if v else (np.nan,) * 3
            ys.append(m); los.append(m - lo); his.append(hi - m)
        ax.bar(xs + (k - 0.5) * w, ys, w, yerr=[los, his], capsize=3, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"$d={d}$" for d in dims])
    ax.set_ylabel(r"final relative $L^2$")
    ax.set_title("final accuracy at matched budget")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=160)
    print("wrote", out)


def fig_q4(scal, ansatz, out, csv_out):
    paper_rc(13.5)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))

    # (a) convergence per dimension
    ax = axes[0]
    dims = sorted({r["d"] for r in scal})
    cmap = plt.get_cmap("viridis")
    for i, d in enumerate(dims):
        rs = [r for r in scal if r["d"] == d]
        n = min(len(r["history"]) for r in rs)
        e = np.array([[h["rel_l2"] for h in r["history"][:n]] for r in rs])
        m = np.exp(np.log(np.clip(e, 1e-300, None)).mean(0))
        ax.semilogy(np.arange(1, n + 1), m, "o-",
                    color=cmap(i / max(len(dims) - 1, 1)), label=f"$d={d}$")
    ax.set_xlabel("policy-iteration index")
    ax.set_ylabel(r"relative $L^2$ error on $D$")
    ax.set_title("(a) convergence across dimensions")
    ax.legend()
    ax.grid(alpha=0.3)

    # (b) accuracy and cost vs d
    ax = axes[1]
    acc = [geo_ci([r["rel_l2"] for r in scal if r["d"] == d]) for d in dims]
    ax.errorbar(dims, [a[0] for a in acc],
                yerr=[[a[0] - a[1] for a in acc], [a[2] - a[0] for a in acc]],
                fmt="o-", capsize=3, label=r"relative $L^2$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("state dimension $d$")
    ax.set_ylabel(r"relative $L^2$ error")
    ax2 = ax.twinx()
    ax2.plot(dims, [geo([r["wall_s"] for r in scal if r["d"] == d]) for d in dims],
             "s--", color="tab:red", label="wall-clock (s)")
    ax2.plot(dims, [geo([r["peak_mem_mb"] for r in scal if r["d"] == d]) for d in dims],
             "^:", color="tab:green", label="peak memory (MB)")
    ax2.set_yscale("log")
    ax2.set_ylabel("cost")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=12, loc="center left")
    ax.set_title("(b) accuracy and cost vs dimension")
    ax.grid(alpha=0.3, which="both")

    # (c) ansatz ablation
    ax = axes[2]
    rows = []
    if ansatz:
        adims = sorted({r["d"] for r in ansatz})
        variants = []
        for r in ansatz:
            key = (r["net"], r["policy"], r["anchor"])
            if key not in variants:
                variants.append(key)
        label = {("mlp", "greedy", "none"): "MLP, greedy, no anchor (ours)",
                 ("quadplusnn", "greedy", "none"): r"+ $x^\top Sx$ ansatz",
                 ("mlp", "linear_refit", "none"): "+ linear policy refit",
                 ("mlp", "greedy", "analytic"): "+ anchor to analytic $c$",
                 ("quadplusnn", "linear_refit", "analytic"): "all three (previous setup)"}
        w = 0.8 / max(len(variants), 1)
        xs = np.arange(len(adims))
        for k, v in enumerate(variants):
            ys = []
            for d in adims:
                vals = [r["rel_l2"] for r in ansatz
                        if r["d"] == d and (r["net"], r["policy"], r["anchor"]) == v]
                ys.append(geo(vals) if vals else np.nan)
                rows.append(dict(d=d, net=v[0], policy=v[1], anchor=v[2],
                                 rel_l2=ys[-1]))
            ax.bar(xs + (k - (len(variants) - 1) / 2) * w, ys, w,
                   label=label.get(v, str(v)))
        ax.set_xticks(xs)
        ax.set_xticklabels([f"$d={d}$" for d in adims])
        ax.set_yscale("log")
        ax.legend()
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_title("(c) how much comes from the ansatz?")
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=160)
    print("wrote", out)
    if rows:
        with open(csv_out, "w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wtr.writeheader(); wtr.writerows(rows)
        print("wrote", csv_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q3", nargs="+", default=["results/q3_main*.jsonl"])
    ap.add_argument("--q4-scaling", nargs="+",
                    default=["results/q4_scaling_main*.jsonl"])
    ap.add_argument("--q4-ansatz", nargs="+",
                    default=["results/q4_ansatz_main*.jsonl"])
    ap.add_argument("--out-q3", default="../figures/new/e3_pi_vs_direct.png")
    ap.add_argument("--out-q4", default="../figures/new/e4_highdim.png")
    ap.add_argument("--csv", default="results/q4_ansatz.csv")
    args = ap.parse_args()

    q3 = load(args.q3)
    if q3:
        print(f"Q3: {len(q3)} runs")
        fig_q3(q3, args.out_q3)
    scal, ans = load(args.q4_scaling), load(args.q4_ansatz)
    if scal:
        print(f"Q4: {len(scal)} scaling runs, {len(ans)} ansatz runs")
        fig_q4(scal, ans, args.out_q4, args.csv)


if __name__ == "__main__":
    main()
