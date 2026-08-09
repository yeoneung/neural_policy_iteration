"""E1 -- what limits the interior accuracy of the surrogate (paper Section 7.2).

The evaluation domain D = [-Lev, Lev]^d is held FIXED while the training domain
D_train = [-(Lev+rho), Lev+rho]^d is widened.  Theorem 6.14 bounds the interior
error by

    ||v~ - V*||_{Linf(D)}  <=  C ( p_inf + M_delta e^{-kappa_d rho} ),

so the question is which of the two terms binds.  The finite-difference study in
e1a_attenuation.py fixes the second one: on this benchmark the attenuation
length 1/kappa_d is 6-28 units and even the realized 1/kappa_hat is 0.8-5, so a
buffer of the size one can afford suppresses boundary influence by a modest
factor at best.  This script measures the first term and shows it dominates.

Protocol.  Sweep rho AND the inner training budget (--inner-grid), and record
the *measured* sup-norm residual for every run.  Plotting the interior error
against p_inf then collapses the runs onto one curve irrespective of rho, which
is the evidence that the residual term binds.

Two confounds are handled explicitly:
  * with a fixed collocation count the density falls like (Lev+rho)^-d and the
    residual degrades as the box grows -- we measured p_inf rising 0.96 -> 1.99
    over rho = 0 -> 0.5 at d = 5.  --match-density compensates, at a cost of
    (1+rho/Lev)^d, which is only affordable in low dimension;
  * --residual-target trains to a common residual tolerance instead of a common
    step count, and hit_target records whether each run got there.

Usage:
    python exp/e1_buffer.py --d 2 --match-density --inner-grid 300 800 2000 \\
        --seeds 0 1 2 --tag budget
    python exp/e1_buffer.py --d 2 --bc-ablation --tag bc
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinnpi import LQR, MLP, PINNPI, setup_backend, metrics


def collocation_count(args, d, Lev, rho):
    """Collocation budget for a training box of half-width Lev+rho.

    With a *fixed* count the sampling density falls like (Lev+rho)^-d, the
    sup-norm residual degrades as the box grows, and that degradation swamps the
    attenuation effect the sweep is meant to isolate -- we measured p_inf rising
    0.96 -> 1.99 across rho = 0 -> 0.5 at d = 5.  Matching the density instead
    keeps the residual comparable, which is what the theory conditions on.  It
    costs (1+rho/Lev)^d, so it is only affordable in low dimension; above that
    we fall back to a fixed count and report the achieved p_inf.
    """
    if not args.match_density:
        return args.n_colloc
    n = args.n_colloc * ((Lev + rho) / Lev) ** d
    return int(min(n, args.max_colloc))


def run_one(d, lam, sigma0, seed, Lev, rho, args, bc="none", inner_steps=None):
    Ltr = Lev + rho
    p = LQR(d=d, lam=lam, sigma0=sigma0, seed=seed, device=args.device)
    p.set_umax_for(Ltr)                    # no saturation anywhere in D_train

    torch.manual_seed(1000 * seed + 7)
    net = MLP(d, hidden=args.hidden, depth=args.depth,
              input_scale=Ltr if args.input_scale else None,
              output_scale=p.value_scale(Ltr)).to(args.device)

    n_colloc = collocation_count(args, d, Lev, rho)
    solver = PINNPI(
        p, net, train_half_width=Ltr, eval_half_width=Lev,
        lap_mode=args.lap_mode, n_probe=args.n_probe,
        n_colloc=n_colloc, inner_steps=(inner_steps or args.inner_steps),
        outer_iters=args.outer_iters, lr=args.lr,
        resample_every=args.resample_every,
        residual_target=args.residual_target, check_every=args.check_every,
        bc=bc, bc_weight=args.bc_weight, seed=seed, verbose=args.verbose,
    )

    t0 = time.time()
    hist = solver.run()
    wall = time.time() - t0

    val = metrics.value_errors(net, p, Lev, n=args.eval_n)
    grd = metrics.grad_errors(net, p, Lev, n=args.eval_n // 4)
    amp = metrics.net_amplitude_bounds(net, p, Ltr)
    prof = metrics.error_profile(net, p, Ltr, n_bins=args.n_bins, n=args.eval_n)
    p_inf = solver.sup_residual(n=args.residual_n, exact=True)
    p_hat = solver.lp_residual(n=args.residual_n, exact=True)

    rec = dict(
        seed=seed, Lev=Lev, rho=rho, Ltr=Ltr, bc=bc,
        rel_l2=val["rel_l2"], linf=val["linf"],
        grad_rel_l2=grd["grad_rel_l2"], grad_linf=grd["grad_linf"],
        p_inf=p_inf, p_hat=p_hat, wall_s=wall,
        inner_steps=(inner_steps or args.inner_steps),
        steps_used=sum(h.get("early_stop_step", inner_steps or args.inner_steps)
                       for h in hist),
        hit_target=(args.residual_target is None or p_inf <= args.residual_target),
        profile=prof, n_colloc=n_colloc,
        colloc_density=n_colloc / (2 * Ltr) ** d, **amp,
    )
    rec.update(p.constants(Ltr, Lev))       # supplies d, lam, sigma0, kappa_d, ...
    del solver, net, p
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--lam", type=float, nargs="+", default=[0.5])
    ap.add_argument("--sigma0", type=float, nargs="+", default=[0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--Lev", type=float, default=1.0)
    ap.add_argument("--rho", type=float, nargs="+",
                    default=[0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    ap.add_argument("--bc-ablation", action="store_true",
                    help="also run bc=exact and bc=zero at every rho")
    # model / optimisation
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--input-scale", action="store_true", default=True)
    ap.add_argument("--n-colloc", type=int, default=8192,
                    help="collocation points at rho=0 (scaled up if --match-density)")
    ap.add_argument("--match-density", action="store_true",
                    help="scale the collocation count like (Lev+rho)^d so that the "
                         "sampling density, and hence the achievable sup-norm "
                         "residual, is comparable across the sweep")
    ap.add_argument("--max-colloc", type=int, default=200_000)
    ap.add_argument("--inner-steps", type=int, default=1500)
    ap.add_argument("--inner-grid", type=int, nargs="+", default=None,
                    help="sweep the inner budget too, giving a range of residual "
                         "levels at each buffer width; this is what separates the "
                         "residual term from the boundary term")
    ap.add_argument("--outer-iters", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resample-every", type=int, default=25)
    ap.add_argument("--lap-mode", default="auto")
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--residual-target", type=float, default=None)
    ap.add_argument("--check-every", type=int, default=250)
    ap.add_argument("--bc-weight", type=float, default=1.0)
    # evaluation
    ap.add_argument("--eval-n", type=int, default=400_000)
    ap.add_argument("--residual-n", type=int, default=131_072)
    ap.add_argument("--n-bins", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="e1")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_backend()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"e1_{args.tag}_d{args.d}.jsonl")

    bcs = ["none", "exact", "zero"] if args.bc_ablation else ["none"]
    budgets = args.inner_grid or [args.inner_steps]
    jobs = [(lam, s0, sd, r, bc, it)
            for lam in args.lam for s0 in args.sigma0
            for sd in args.seeds for r in args.rho for bc in bcs
            for it in budgets]

    print(f"E1: {len(jobs)} runs -> {out}", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for i, (lam, s0, sd, r, bc, it) in enumerate(jobs, 1):
            rec = run_one(args.d, lam, s0, sd, args.Lev, r, args, bc=bc,
                          inner_steps=it)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  [{i:3d}/{len(jobs)}] d={args.d} lam={lam} s0={s0} seed={sd} "
                  f"rho={r:<4} bc={bc:5s} it={it:<5d}| linf={rec['linf']:.3e} "
                  f"rel_l2={rec['rel_l2']:.3e} p_inf={rec['p_inf']:.3e} "
                  f"len_lem={1/rec['kappa_d']:.1f} len_dif={rec['layer_width_diffusive']:.2f} "
                  f"N={rec['n_colloc']} {rec['wall_s']:.0f}s "
                  f"(elapsed {(time.time()-t0)/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
