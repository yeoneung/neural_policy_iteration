"""Paper-ready summaries of whatever result files exist.

Reads results/*.jsonl and prints, per experiment, the numbers that go into the
tables of Section 7 -- geometric means over seeds with 95% intervals, since the
quantities are error magnitudes spanning orders of magnitude.

With three seeds the intervals are wide; the point of computing them here rather
than eyeballing the runs is that a difference is only reported as such when the
interval says so.

    python exp/summarize.py            # everything available
    python exp/summarize.py --what q3
"""

import argparse
import collections
import glob
import json
import os

import numpy as np


def load(pattern):
    rows = []
    for fn in glob.glob(os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "results", pattern)):
        with open(fn) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return rows


def gmean_ci(vals):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v) and v > 0])
    if a.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    lg = np.log(a)
    m = lg.mean()
    s = lg.std(ddof=1) if a.size > 1 else 0.0
    h = 1.96 * s / max(np.sqrt(a.size), 1)
    return float(np.exp(m)), float(np.exp(m - h)), float(np.exp(m + h)), a.size


def fmt(m, lo, hi):
    if not np.isfinite(m):
        return "  --  "
    return f"{m:.2e} [{lo:.1e},{hi:.1e}]"


def q3(rows):
    if not rows:
        return
    print("\n=== Q3: policy iteration vs direct nonlinear-HJB minimization ===")
    print("(matched network, sampler, and total optimizer steps)")
    dims = sorted({r["d"] for r in rows})
    print(f"{'d':>4} {'PI rel L2':>26} {'direct rel L2':>26} {'ratio dir/PI':>22} {'t_PI':>6}{'t_dir':>7}")
    for d in dims:
        pi = [r for r in rows if r["d"] == d and r["mode"] == "pi"]
        di = [r for r in rows if r["d"] == d and r["mode"] == "direct"]
        if not pi or not di:
            continue
        bys = {r["seed"]: r for r in pi}
        ratios = [r["rel_l2"] / bys[r["seed"]]["rel_l2"]
                  for r in di if r["seed"] in bys]
        a = gmean_ci([r["rel_l2"] for r in pi])
        b = gmean_ci([r["rel_l2"] for r in di])
        c = gmean_ci(ratios)
        tp = np.mean([r["wall_s"] for r in pi])
        td = np.mean([r["wall_s"] for r in di])
        # the ratio is direct/PI on an ERROR, so a ratio above one means direct
        # is worse; the interval has to sit entirely on one side of one
        verdict = ("PI better" if c[1] > 1 else
                   "direct better" if c[2] < 1 else "indistinguishable")
        print(f"{d:>4} {fmt(*a[:3]):>26} {fmt(*b[:3]):>26} "
              f"{fmt(*c[:3]):>22} {tp:>6.0f}{td:>7.0f}   {verdict}")


def q4_ansatz(rows):
    if not rows:
        return
    print("\n=== Q4: ansatz ablation (how much came from the parameterization) ===")
    names = {("mlp", "greedy", "none"): "MLP, greedy, no anchor (reported)",
             ("quadplusnn", "greedy", "none"): "+ x'Sx ansatz",
             ("mlp", "linear_refit", "none"): "+ linear policy refit",
             ("mlp", "greedy", "analytic"): "+ anchor to analytic c",
             ("quadplusnn", "linear_refit", "analytic"): "all three (previous setup)"}
    dims = sorted({r["d"] for r in rows})
    base = {}
    for d in dims:
        b = [r["rel_l2"] for r in rows
             if r["d"] == d and (r["net"], r["policy"], r["anchor"])
             == ("mlp", "greedy", "none")]
        base[d] = gmean_ci(b)[0]
    print(f"{'variant':>36}" + "".join(f"{'d=%d' % d:>26}" for d in dims)
          + f"{'speedup vs reported':>22}")
    for key, lab in names.items():
        cells, gains = [], []
        for d in dims:
            v = [r["rel_l2"] for r in rows if r["d"] == d
                 and (r["net"], r["policy"], r["anchor"]) == key]
            m = gmean_ci(v)
            cells.append(fmt(*m[:3]))
            if np.isfinite(m[0]) and base.get(d):
                gains.append(base[d] / m[0])
        g = f"{np.exp(np.mean(np.log(gains))):.1f}x" if gains else "--"
        print(f"{lab:>36}" + "".join(f"{c:>26}" for c in cells) + f"{g:>22}")


def floor_of(r):
    """Observed floor: median of the final three iterates (paper, eq. gamma_hat)."""
    return float(np.median(r["G_k"][-3:]))


def gamma_of(r):
    """Unified contraction estimator: median ratio over the geometric phase
    G_k > 3 * floor (paper, eq. gamma_hat)."""
    G, fl = r["G_k"], floor_of(r)
    ratios = [G[k + 1] / G[k] for k in range(len(G) - 1) if G[k] > 3 * fl]
    return float(np.median(ratios)) if ratios else float("nan")


def q2(res, gam):
    if res:
        keys = ["p_inf_final"] + (["p_hat_final"] if "p_hat_final" in res[0] else [])
        print("\n=== Q2: error recursion (residual sweep) ===")
        head = f"{'inner':>7}{'p_inf':>26}"
        if len(keys) > 1:
            head += f"{'p_hat (L^p, p=d+1)':>26}"
        print(head + f"{'G floor':>26}{'gamma_hat':>26}")
        for b in sorted({r["inner_steps"] for r in res}):
            rs = [r for r in res if r["inner_steps"] == b]
            row = f"{b:>7}"
            for k in keys:
                row += f"{fmt(*gmean_ci([r[k] for r in rs])[:3]):>26}"
            print(row + f"{fmt(*gmean_ci([floor_of(r) for r in rs])[:3]):>26}"
                  f"{fmt(*gmean_ci([gamma_of(r) for r in rs])[:3]):>26}")
        y = np.array([floor_of(r) for r in res])
        for k in keys:
            x = np.array([r[k] for r in res])
            m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
            if m.sum() > 2:
                s = np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0]
                print(f"  floor vs {k[:-6]}: log-log slope {s:.2f} "
                      f"(theory predicts 1)")
    if gam:
        print("\n=== Q2: contraction sweep ===")
        print(f"{'r_scale':>9}{'theta_D':>10}{'gamma_hat':>26}{'G floor':>26}")
        for rs_ in sorted({r["r_scale"] for r in gam}, reverse=True):
            g = [r for r in gam if r["r_scale"] == rs_]
            print(f"{rs_:>9g}{g[0]['theta_D']:>10.3f}"
                  f"{fmt(*gmean_ci([gamma_of(r) for r in g])[:3]):>26}"
                  f"{fmt(*gmean_ci([floor_of(r) for r in g])[:3]):>26}")


def q4_scaling(rows):
    if not rows:
        return
    print("\n=== Q4: scaling with dimension (tab:scaling) ===")
    key = "p_hat" if "p_hat" in rows[0] else "p_inf"
    print(f"{'d':>4}{'rel L2':>12}{'range over seeds':>26}"
          f"{key:>12}{'mem GB':>8}{'wall s':>8}")
    for d in sorted({r["d"] for r in rows}):
        rs = [r for r in rows if r["d"] == d]
        v = [r["rel_l2"] for r in rs]
        print(f"{d:>4}{gmean_ci(v)[0]:>12.1e}"
              f"{'[%.1e, %.1e]' % (min(v), max(v)):>26}"
              f"{gmean_ci([r[key] for r in rs])[0]:>12.1e}"
              f"{np.mean([r.get('peak_mem_mb', np.nan) for r in rs])/1024:>8.1f}"
              f"{np.mean([r['wall_s'] for r in rs]):>8.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=["q3", "q4", "q4s", "q2"])
    ap.add_argument("--lp", action="store_true",
                    help="read the *_lp reruns (with the L^p residual p_hat) "
                         "instead of the original result files")
    args = ap.parse_args()
    if "q3" in args.what:
        q3(load("q3_main*.jsonl"))
    if "q4" in args.what:
        q4_ansatz(load("q4_ansatz_main*.jsonl"))
    if "q4s" in args.what:
        q4_scaling(load("q4_scaling_main_lp.jsonl" if args.lp
                        else "q4_scaling_main.jsonl"))
    if "q2" in args.what:
        q2(load("e2_residual_main_lp_*.jsonl" if args.lp
                else "e2_residual_main_d*.jsonl"),
           load("e2_gamma_main*.jsonl"))


if __name__ == "__main__":
    main()
