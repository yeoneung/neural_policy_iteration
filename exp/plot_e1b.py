"""Figure for E1b: how far does wrong boundary data penetrate?

  (a) |v~ - V*| against distance to the training boundary, with a deliberately
      wrong Dirichlet condition imposed, one curve per sigma_0.  The slope is
      the attenuation rate the analysis is about.
  (b) measured kappa_hat against sigma_0, compared with the two candidate
      predictions: the diffusive rate sqrt(2 lam)/sigma_0, and the rate
      kappa_d = kappa/sqrt(d) of Lemma 6.10 (nearly independent of sigma_0).
  (c) interior error on the fixed evaluation domain D for no / wrong / exact
      boundary data -- the practical claim of the paper.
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


def load(pats):
    recs = []
    for pat in pats:
        for fn in glob.glob(pat):
            with open(fn) as f:
                recs += [json.loads(l) for l in f if l.strip()]
    return recs


def geo(rows):
    a = np.clip(np.asarray(rows, float), 1e-300, None)
    return np.exp(np.log(a).mean(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=["results/e1b_*.jsonl"])
    ap.add_argument("--out", default="../figures/new/e1_buffer_decay.png")
    ap.add_argument("--csv", default="results/e1b_rates.csv")
    args = ap.parse_args()

    recs = load(args.inputs)
    if not recs:
        raise SystemExit("no records")
    print(f"loaded {len(recs)} runs")
    lam = recs[0]["lam"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    cmap = plt.get_cmap("viridis")

    # ---- (a) contamination profile ----------------------------------------
    ax = axes[0]
    zero = [r for r in recs if r["bc"] == "zero"]
    by_s0 = collections.defaultdict(list)
    for r in zero:
        by_s0[r["sigma0"]].append(r)
    s0s = sorted(by_s0)
    for i, s0 in enumerate(s0s):
        rs = by_s0[s0]
        dist = np.asarray(rs[0]["profile"]["dist"])
        curves = [r["profile"]["max_abs_err"] for r in rs
                  if len(r["profile"]["dist"]) == len(dist)]
        if not curves:
            continue
        y = geo(curves)
        c = cmap(i / max(len(s0s) - 1, 1))
        ax.semilogy(dist, y, "-", color=c, lw=1.8,
                    label=fr"$\sigma_0={s0:g}$  ($\hat\kappa={np.nanmedian([r['kappa_hat'] for r in rs]):.2f}$)")
        kdiff = rs[0]["kappa_diffusive"]
        ax.semilogy(dist, y[1] * np.exp(-kdiff * (dist - dist[1])), ":", color=c, lw=1.2)
    ax.set_xlabel(r"$\mathrm{dist}(x,\partial D_{\mathrm{train}})$")
    ax.set_ylabel(r"$\max|\tilde{v}-V^\star|$")
    ax.set_title("(a) penetration of deliberately wrong\n"
                 r"boundary data (dotted: $\sqrt{2\lambda}/\sigma_0$)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    # ---- (b) measured rate vs the two predictions --------------------------
    ax = axes[1]
    rows = []
    for s0 in s0s:
        rs = by_s0[s0]
        rows.append(dict(
            sigma0=s0, lam=lam, d=rs[0]["d"],
            kappa_hat=float(np.nanmedian([r["kappa_hat"] for r in rs])),
            kappa_hat_iqr=float(np.subtract(*np.nanpercentile(
                [r["kappa_hat"] for r in rs], [75, 25]))) if len(rs) > 1 else 0.0,
            kappa_diffusive=rs[0]["kappa_diffusive"],
            kappa_d_lemma=rs[0]["kappa_d"],
            B_D=rs[0]["B_D"], n_seeds=len(rs)))
    s = np.array([r["sigma0"] for r in rows])
    ax.loglog(s, [r["kappa_hat"] for r in rows], "o-", ms=6, label=r"measured $\hat\kappa$")
    ax.loglog(s, [r["kappa_diffusive"] for r in rows], "s--",
              label=r"diffusive $\sqrt{2\lambda}/\sigma_0$")
    ax.loglog(s, [r["kappa_d_lemma"] for r in rows], "^:",
              label=r"Lemma 6.10 $\kappa_d=\kappa/\sqrt{d}$")
    ax.set_xlabel(r"$\sigma_0$")
    ax.set_ylabel("attenuation rate")
    ax.set_title("(b) which rate governs the boundary layer?")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    # ---- (c) interior error for none / wrong / exact BC --------------------
    ax = axes[2]
    width = 0.26
    labels = {"none": "no BC (ours)", "zero": r"wrong BC $\tilde{v}\equiv0$",
              "exact": r"exact BC $V^\star$"}
    for j, bc in enumerate(["none", "zero", "exact"]):
        rs = [r for r in recs if r["bc"] == bc]
        if not rs:
            continue
        g = collections.defaultdict(list)
        for r in rs:
            g[r["sigma0"]].append(r["linf"])
        xs = np.arange(len(s0s))
        ys = [geo([[v] for v in g[s0]])[0] if g.get(s0) else np.nan for s0 in s0s]
        ax.bar(xs + (j - 1) * width, ys, width, label=labels[bc])
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(s0s)))
    ax.set_xticklabels([f"{s:g}" for s in s0s])
    ax.set_xlabel(r"$\sigma_0$")
    ax.set_ylabel(r"$\|\tilde{v}-V^\star\|_{L^\infty(D)}$")
    ax.set_title("(c) interior accuracy on the fixed $D$\n"
                 "(training box is much larger)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.csv)
    print(f"\n{'sigma0':>8}{'kappa_hat':>11}{'kappa_diff':>12}{'kappa_lemma':>13}"
          f"{'hat/diff':>10}{'hat/lemma':>11}")
    for r in rows:
        print(f"{r['sigma0']:>8g}{r['kappa_hat']:>11.3f}{r['kappa_diffusive']:>12.3f}"
              f"{r['kappa_d_lemma']:>13.4f}{r['kappa_hat']/r['kappa_diffusive']:>10.2f}"
              f"{r['kappa_hat']/r['kappa_d_lemma']:>11.1f}")


if __name__ == "__main__":
    main()
