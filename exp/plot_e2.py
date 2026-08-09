"""Figure for E2: the closed error recursion and the contraction condition.

Panels
  (a) G_k vs policy-iteration index at several residual levels -- geometric
      decay followed by a floor;
  (b) the floor height against the measured sup-norm residual p_inf, on log-log
      axes (the recursion predicts slope one);
  (c) measured contraction gamma_hat as theta_D = ||B||/(2 lambda_min(R)) is
      swept, i.e. as the predicted gamma crosses one;
  (d) the exact ideal (Kleinman) iteration, giving a measured rho_PI for the
      convergence assumption.
"""

import argparse
import collections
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


def geo_mean(rows):
    a = np.asarray(rows, float)
    a = np.clip(a, 1e-300, None)
    return np.exp(np.log(a).mean(0))


def floor_of(r):
    """Observed floor: median of the final three iterates (robust to a single
    downward fluctuation, unlike the minimum)."""
    return float(np.median(r["G_k"][-3:]))


def gamma_of(r):
    """Unified contraction estimator: median ratio over the geometric phase,
    defined by G_k > 3 * floor."""
    G, fl = r["G_k"], floor_of(r)
    ratios = [G[k + 1] / G[k] for k in range(len(G) - 1) if G[k] > 3 * fl]
    return float(np.median(ratios)) if ratios else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual", nargs="+", default=None)
    ap.add_argument("--gamma", nargs="+", default=["results/e2_gamma_main_*.jsonl"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--lp", action="store_true",
                    help="plot the theorem-aligned L^p residual p_hat "
                         "(p = d+1) instead of the sampled maximum residual")
    args = ap.parse_args()
    args.residual = args.residual or (
        ["results/e2_residual_main_lp_*.jsonl"] if args.lp
        else ["results/e2_residual_main_*.jsonl"])
    args.out = args.out or ("../figures/new/e2_recursion_lp.png" if args.lp
                            else "../figures/new/e2_recursion.png")
    key = "p_hat_final" if args.lp else "p_inf_final"
    rlab = r"$\widehat{\tau}$" if args.lp else r"$\hat{p}^\infty$"

    res = load(args.residual)
    gam = load(args.gamma)
    print(f"loaded {len(res)} residual-sweep runs, {len(gam)} gamma-sweep runs")

    paper_rc(11.0)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.6))
    axes = axes.ravel()

    # ---- (a) G_k vs k at several residual levels --------------------------
    ax = axes[0]
    by_budget = collections.defaultdict(list)
    for r in res:
        by_budget[r["inner_steps"]].append(r)
    cmap = plt.get_cmap("viridis")
    budgets = sorted(by_budget)
    for i, b in enumerate(budgets):
        rs = by_budget[b]
        n = min(len(r["G_k"]) for r in rs)
        G = geo_mean([r["G_k"][:n] for r in rs])
        p_res = geo_mean([[r[key]] for r in rs])[0]
        ax.plot(np.arange(1, n + 1), G, "o-",
                color=cmap(i / max(len(budgets) - 1, 1)),
                label=f"{b} steps ({rlab}={p_res:.1e})")
    ax.set_yscale("log")
    ax.set_xlabel("policy-iteration index $k$")
    ax.set_ylabel(r"$G_k^{\mathrm{emp}}=\|\nabla\tilde{v}_k-\nabla v_k\|_{L^\infty(D)}$")
    ax.set_title("(a) gradient error $G_k$")
    ax.legend()
    ax.grid(alpha=0.3)

    # ---- (b) floor vs measured sup residual --------------------------------
    ax = axes[1]
    if res:
        x = np.array([r[key] for r in res])
        y = np.array([floor_of(r) for r in res])
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        ax.loglog(x[ok], y[ok], "o", alpha=0.75)
        if ok.sum() > 2:
            s, b = np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)
            xx = np.linspace(np.log(x[ok].min()), np.log(x[ok].max()), 20)
            ax.plot(np.exp(xx), np.exp(b + s * xx), "k--",
                    label=fr"fit: slope ${s:.2f}$")
            ax.plot(np.exp(xx), np.exp(xx) * y[ok].mean() / x[ok].mean(), "r:",
                    label="slope 1")
            ax.legend()
    ax.set_xlabel("measured " + rlab + r" on $D_{\mathrm{train}}$")
    ax.set_ylabel(r"$G_{\mathrm{floor}}$")
    ax.set_title("(b) floor vs. residual")
    ax.grid(alpha=0.3, which="both")

    # ---- (c) contraction vs theta_D ----------------------------------------
    ax = axes[2]
    if gam:
        # Group by the controlled variable, the control-cost weight.  theta_D
        # itself is seed dependent -- it involves ||B||_2 and B is resampled per
        # seed -- so keying on theta_D produces one point per run rather than
        # per condition, and joining them in theta_D order draws a zigzag that
        # is entirely seed noise.
        by_r = collections.defaultdict(list)
        for r in gam:
            by_r[r["r_scale"]].append(r)
        # theta_D is inversely proportional to the control-cost weight, so sort
        # on theta_D itself; otherwise the reference line gets anchored at the
        # wrong end and appears to fall rather than rise.
        rs_sorted = sorted(by_r, key=lambda k: np.median(
            [r["theta_D"] for r in by_r[k]]))
        th = np.array([np.median([r["theta_D"] for r in by_r[k]]) for k in rs_sorted])
        gvals = {k: [g for g in (gamma_of(r) for r in by_r[k])
                     if np.isfinite(g)] for k in rs_sorted}
        gh = np.array([np.median(gvals[k]) for k in rs_sorted])
        lo = np.array([np.min(gvals[k]) for k in rs_sorted])
        hi = np.array([np.max(gvals[k]) for k in rs_sorted])
        ax.errorbar(th, gh, yerr=[gh - lo, hi - gh], fmt="o-", capsize=3,
                    label=r"measured $\hat\gamma$")
        ax.axhline(1.0, color="r", ls="--", label=r"$\gamma=1$", lw=1.4)
        # what proportionality to theta_D would look like, anchored at the left
        ax.plot(th, gh[0] * th / th[0], "k:",
                label=r"$\propto\theta_{\mathcal{D}}$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.25, 30)
        ax.legend()
    ax.set_xlabel(r"$\theta_{\mathcal{D}}=\|B\|_2/(2\lambda_{\min}(R))$")
    ax.set_ylabel(r"measured contraction $\hat\gamma$")
    ax.set_title(r"(c) empirical contraction vs. $\theta_{\mathcal{D}}$")
    ax.grid(alpha=0.3, which="both")

    # ---- (d) ideal Kleinman iteration --------------------------------------
    ax = axes[3]
    src = res or gam
    if src:
        seen = set()
        for r in src:
            key = (r["d"], r["lam"])
            if key in seen:
                continue
            seen.add(key)
            e = np.asarray(r["ideal_rel_err"], float)
            e = np.clip(e, 1e-18, None)
            ax.semilogy(np.arange(len(e)), e, "o-",
                        label=fr"$d={key[0]},\ \lambda={key[1]:g}$")
            n = min(6, len(e) - 1)
            if n >= 2:
                rate = (e[n] / e[0]) ** (1.0 / n)
                print(f"  ideal PI: d={key[0]} lam={key[1]:g} -> rho_PI ~ {rate:.3f}")
    ax.set_xlabel("policy-iteration index $n$")
    ax.set_ylabel(r"$\|v_n-V^\star\|/\|V^\star\|$")
    ax.set_title(r"(d) ideal iteration: $\rho_{\mathrm{PI}}$")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
