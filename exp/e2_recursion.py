"""E2 -- the closed error recursion and the contraction condition (Section 7.3).

On this benchmark the *ideal* policy-iteration sequence is available in closed
form (Kleinman), so the quantity that actually drives
Proposition 6.13,

    G_k = || grad v~_k - grad v_k ||_{Linf(D)},

can be measured rather than inferred.  Both sequences start from the same
initial policy u = 0, so v~_k and v_k are index-aligned.

The script records, per outer iteration:
    G_k, ||v~_k - v_k||_inf, ||v~_k - V*||_inf, ||v_k - V*||_inf (ideal), p_inf.

Sweeps:
  --sweep residual   vary the inner budget -> different residual levels
                     (predicts: geometric decay to a floor proportional to p_inf)
  --sweep gamma      vary r_scale -> theta_D = ||B||_2 / (2 lambda_min(R))
                     (predicts: contraction fails once gamma exceeds 1)

Usage:
    python exp/e2_recursion.py --sweep residual --d 5 --lam 8 --seeds 0 1 2
    python exp/e2_recursion.py --sweep gamma    --d 5 --lam 8 --seeds 0 1 2
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinnpi import LQR, MLP, PINNPI, setup_backend, metrics


@torch.enable_grad()
def compare_to_ideal(model, p, half_width, P_k, c_k, n=100_000, chunk=25_000):
    """L^inf errors of (v~_k, grad v~_k) against the ideal iterate (P_k, c_k)."""
    g_linf = v_linf = 0.0
    gnum = gden = 0.0
    left = n
    while left > 0:
        b = min(chunk, left)
        x = metrics.sample_box(b, p.d, half_width, p.device, p.dtype).requires_grad_(True)
        v = model(x)
        g = torch.autograd.grad(v, x, torch.ones_like(v))[0]
        with torch.no_grad():
            gref = p.quad_grad(x, P_k)
            vref = p.quad_value(x, P_k, c_k)
            g_linf = max(g_linf, float((g - gref).norm(dim=-1).max()))
            v_linf = max(v_linf, float((v - vref).abs().max()))
            gnum += float(((g - gref) ** 2).sum())
            gden += float((gref ** 2).sum())
        left -= b
    return {"G_k": g_linf, "v_minus_ideal_linf": v_linf,
            "G_k_rel": (gnum / max(gden, 1e-30)) ** 0.5}


def run_one(args, seed, r_scale, inner_steps):
    p = LQR(d=args.d, lam=args.lam, sigma0=args.sigma0, r_scale=r_scale,
            seed=seed, device=args.device)
    p.set_umax_for(args.Ltr)

    ideal = p.ideal_pi_torch(args.outer_iters + 2)
    ideal_np = p.ideal_pi(args.outer_iters + 2)
    ideal_err = [float(np.linalg.norm(P - p.P_np, 2) / np.linalg.norm(p.P_np, 2))
                 for P, _, _ in ideal_np]

    torch.manual_seed(1000 * seed + 7)
    net = MLP(args.d, hidden=args.hidden, depth=args.depth,
              input_scale=args.Ltr,
              output_scale=p.value_scale(args.Ltr)).to(args.device)

    def cb(n, s):
        k = n - 1                                    # v~_k aligned with v_k
        P_k, c_k = ideal[min(k, len(ideal) - 1)]
        out = compare_to_ideal(s.model, p, args.Lev, P_k, c_k, n=args.eval_n)
        out.update(metrics.value_errors(s.model, p, args.Lev, n=args.eval_n))
        out["p_inf"] = s.sup_residual(args.residual_n, exact=True)
        out["p_hat"] = s.lp_residual(args.residual_n, exact=True)
        out["ideal_rel_err"] = ideal_err[min(k, len(ideal_err) - 1)]
        out.update(metrics.net_amplitude_bounds(s.model, p, args.Ltr, n=50_000))
        return out

    solver = PINNPI(p, net, train_half_width=args.Ltr, eval_half_width=args.Lev,
                    lap_mode=args.lap_mode, n_probe=args.n_probe,
                    n_colloc=args.n_colloc, inner_steps=inner_steps,
                    outer_iters=args.outer_iters, lr=args.lr,
                    resample_every=args.resample_every, seed=seed,
                    verbose=args.verbose)
    t0 = time.time()
    hist = solver.run(callback=cb)

    rec = dict(r_scale=r_scale, seed=seed, inner_steps=inner_steps,
               Ltr=args.Ltr, Lev=args.Lev, wall_s=time.time() - t0,
               history=hist, ideal_rel_err=ideal_err)
    rec.update(p.constants(args.Ltr, args.Lev))   # d, lam, sigma0, theta_D, ...
    # observed contraction of G_k over the geometric phase
    G = [h["G_k"] for h in hist]
    ratios = [G[i + 1] / G[i] for i in range(len(G) - 1) if G[i] > 0]
    rec["G_k"] = G
    rec["gamma_hat"] = float(np.median(ratios[:max(1, len(ratios) // 2)])) if ratios else float("nan")
    rec["G_floor"] = float(min(G)) if G else float("nan")
    rec["p_inf_final"] = hist[-1]["p_inf"]
    rec["p_hat_final"] = hist[-1]["p_hat"]
    del solver, net, p
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=["residual", "gamma", "none"], default="residual")
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--sigma0", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--Ltr", type=float, default=2.0)
    ap.add_argument("--Lev", type=float, default=1.0)
    ap.add_argument("--r-scales", type=float, nargs="+",
                    default=[4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05])
    ap.add_argument("--inner-grid", type=int, nargs="+",
                    default=[100, 250, 600, 1500, 3500])
    ap.add_argument("--inner-steps", type=int, default=1500)
    ap.add_argument("--outer-iters", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-colloc", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resample-every", type=int, default=25)
    ap.add_argument("--lap-mode", default="auto")
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=100_000)
    ap.add_argument("--residual-n", type=int, default=65_536)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="e2")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_backend()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"e2_{args.sweep}_{args.tag}_d{args.d}.jsonl")

    if args.sweep == "residual":
        jobs = [(sd, 1.0, it) for sd in args.seeds for it in args.inner_grid]
    elif args.sweep == "gamma":
        jobs = [(sd, rs, args.inner_steps) for sd in args.seeds for rs in args.r_scales]
    else:
        jobs = [(sd, 1.0, args.inner_steps) for sd in args.seeds]

    print(f"E2[{args.sweep}]: {len(jobs)} runs -> {out}", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for i, (sd, rs, it) in enumerate(jobs, 1):
            rec = run_one(args, sd, rs, it)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  [{i:3d}/{len(jobs)}] seed={sd} r_scale={rs:<5g} inner={it:<5d} | "
                  f"theta_D={rec['theta_D']:.3f} gamma_hat={rec['gamma_hat']:.3f} "
                  f"G_floor={rec['G_floor']:.3e} p_inf={rec['p_inf_final']:.3e} "
                  f"p_hat={rec['p_hat_final']:.3e} "
                  f"{rec['wall_s']:.0f}s (elapsed {(time.time()-t0)/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
