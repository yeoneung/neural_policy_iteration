"""E1b -- direct measurement of the interior attenuation rate.

Motivation.  Sweeping the buffer width does not, by itself, measure the
attenuation of Lemma 6.10: a gradient-trained PINN with no boundary condition
appears to select the correct solution on its own (its implicit bias suppresses
the growing homogeneous modes), so the interior error is already at the
optimization floor at zero buffer and widening the training box changes nothing.

This experiment therefore *injects* the boundary error rather than waiting for it
to appear.  We freeze the analytically optimal feedback u*(x) = -K* x, so the
fixed-policy evaluation equation

    lam v - 0.5 tr(SS' D^2 v) - (Ax + B u*) . grad v - L(x, u*) = 0

has the exact solution V*.  We then impose a deliberately WRONG Dirichlet
condition v = 0 on the boundary of the training box.  The solution becomes
V* + w, where w solves the homogeneous equation with w = -V* on the boundary,
and |v~ - V*| ~ |w| decays into the interior at exactly the rate the lemma
bounds.  Measuring that profile gives kappa_hat directly.

The prediction to test:
  * Lemma 6.10 gives kappa_d = kappa/sqrt(d) with kappa ~ lam / B_D, which is
    almost INDEPENDENT of sigma_0 at these noise levels;
  * the dissipative-drift rate is the diffusive one, sqrt(2 lam)/sigma_0, which
    varies inversely with sigma_0.
Sweeping sigma_0 separates the two.

Usage:
    python exp/e1b_bc_probe.py --d 2 --sigma0 0.25 0.5 1.0 2.0 --seeds 0 1 2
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


def fit_decay(dist, err, lo_frac=0.15, hi_frac=0.75):
    """Slope of log(err) against distance, over the interior of the profile."""
    dist, err = np.asarray(dist, float), np.asarray(err, float)
    m = np.isfinite(err) & (err > 0)
    dist, err = dist[m], err[m]
    if dist.size < 4:
        return float("nan"), 0
    lo, hi = dist.max() * lo_frac, dist.max() * hi_frac
    k = (dist >= lo) & (dist <= hi)
    if k.sum() < 3:
        k = np.ones_like(dist, bool)
    s = np.polyfit(dist[k], np.log(err[k]), 1)[0]
    return -float(s), int(k.sum())


def run_one(args, sigma0, seed, bc):
    p = LQR(d=args.d, lam=args.lam, sigma0=sigma0, seed=seed, device=args.device)
    p.set_umax_for(args.Ltr)

    torch.manual_seed(1000 * seed + 11)
    net = MLP(args.d, hidden=args.hidden, depth=args.depth,
              input_scale=args.Ltr,
              output_scale=p.value_scale(args.Ltr)).to(args.device)

    solver = PINNPI(
        p, net, train_half_width=args.Ltr, eval_half_width=args.Lev,
        policy="optimal",                 # exact solution of the frozen problem is V*
        lap_mode=args.lap_mode, n_probe=args.n_probe,
        n_colloc=args.n_colloc, inner_steps=args.inner_steps,
        outer_iters=1,                    # no policy iteration needed
        lr=args.lr, resample_every=args.resample_every,
        bc=bc, bc_weight=args.bc_weight, n_bc=args.n_bc,
        seed=seed, verbose=args.verbose,
    )
    t0 = time.time()
    solver.run()
    wall = time.time() - t0

    prof = metrics.error_profile(net, p, args.Ltr, n_bins=args.n_bins, n=args.eval_n)
    khat, n_fit = fit_decay(prof["dist"], prof["max_abs_err"])
    khat_mean, _ = fit_decay(prof["dist"], prof["mean_abs_err"])
    val = metrics.value_errors(net, p, args.Lev, n=args.eval_n)
    p_inf = solver.sup_residual(args.residual_n, exact=True)

    rec = dict(seed=seed, bc=bc, Ltr=args.Ltr, Lev=args.Lev,
               rel_l2=val["rel_l2"], linf=val["linf"], p_inf=p_inf,
               kappa_hat=khat, kappa_hat_mean=khat_mean, n_fit=n_fit,
               profile=prof, wall_s=wall, n_colloc=args.n_colloc)
    rec.update(p.constants(args.Ltr, args.Lev))
    del solver, net, p
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--sigma0", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--bcs", nargs="+", default=["zero", "none", "exact"])
    ap.add_argument("--Ltr", type=float, default=4.0)
    ap.add_argument("--Lev", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-colloc", type=int, default=32768)
    ap.add_argument("--inner-steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resample-every", type=int, default=25)
    ap.add_argument("--lap-mode", default="auto")
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--bc-weight", type=float, default=10.0)
    ap.add_argument("--n-bc", type=int, default=4096)
    ap.add_argument("--eval-n", type=int, default=400_000)
    ap.add_argument("--residual-n", type=int, default=65_536)
    ap.add_argument("--n-bins", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_backend()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"e1b_{args.tag}_d{args.d}.jsonl")

    jobs = [(s0, sd, bc) for s0 in args.sigma0 for sd in args.seeds for bc in args.bcs]
    print(f"E1b: {len(jobs)} runs -> {out}", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for i, (s0, sd, bc) in enumerate(jobs, 1):
            rec = run_one(args, s0, sd, bc)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  [{i:3d}/{len(jobs)}] s0={s0:<5g} seed={sd} bc={bc:5s} | "
                  f"kap_hat={rec['kappa_hat']:.3f} "
                  f"kap_diff={rec['kappa_diffusive']:.3f} "
                  f"kap_lemma={rec['kappa_d']:.4f} | "
                  f"linf(D)={rec['linf']:.2e} p_inf={rec['p_inf']:.2e} "
                  f"{rec['wall_s']:.0f}s (elapsed {(time.time()-t0)/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
