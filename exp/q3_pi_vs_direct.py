"""Q3 -- does the policy-iteration structure help? (paper Section 7.4)

PINN-PI solves a sequence of *linear* fixed-policy residual problems; the natural
alternative is to minimize the residual of the *nonlinear* HJB equation directly,

    lam v - 0.5 tr(SS' D^2 v) - sup_a { b(.,a).grad v + L(.,a) } = 0,

which is what a Deep-Galerkin-style solver does.  The two differ only in whether
the supremum sits inside the residual or is handled by an outer greedy update, so
this is a clean ablation of the policy-iteration structure itself.

Both are given the same network, the same collocation sampler, the same total
number of optimizer steps, and the same learning-rate schedule, and both are
evaluated at the same points so the learning curves are comparable against
wall-clock as well as against iteration count.

Usage:
    python exp/q3_pi_vs_direct.py --dims 2 5 10 --seeds 0 1 2
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinnpi import LQR, PINNPI, build_net, setup_backend, metrics


def run_one(args, d, seed, mode):
    p = LQR(d=d, lam=args.lam, sigma0=args.sigma0, seed=seed, device=args.device)
    p.set_umax_for(args.Ltr)
    torch.manual_seed(1000 * seed + 3)
    net = build_net(args.net, d, hidden=args.hidden, depth=args.depth,
                    input_scale=args.Ltr,
                    output_scale=p.value_scale(args.Ltr)).to(args.device)

    def cb(n, s):
        v = metrics.value_errors(s.model, p, args.Lev, n=args.eval_n)
        return {"rel_l2": v["rel_l2"], "linf": v["linf"]}

    solver = PINNPI(p, net, train_half_width=args.Ltr, eval_half_width=args.Lev,
                    mode=mode, lap_mode="auto", n_probe=args.n_probe,
                    n_colloc=args.n_colloc, inner_steps=args.inner_steps,
                    outer_iters=args.outer_iters, lr=args.lr,
                    resample_every=args.resample_every, seed=seed,
                    verbose=args.verbose)
    t0 = time.time()
    hist = solver.run(callback=cb)
    wall = time.time() - t0

    val = metrics.value_errors(net, p, args.Lev, n=args.eval_n)
    grd = metrics.grad_errors(net, p, args.Lev, n=args.eval_n // 4)
    p_inf = solver.sup_residual(args.residual_n, exact=True)
    # PI minimizes the fixed-policy evaluation residual, direct minimizes
    # the HJB residual; the two coincide only at a converged policy.
    # Record the HJB residual in both modes so the residual column of the
    # comparison table is like for like.
    p_inf_hjb = solver.sup_residual(args.residual_n, exact=True, hjb=True)

    rec = dict(mode=mode, seed=seed, Ltr=args.Ltr, Lev=args.Lev,
               rel_l2=val["rel_l2"], linf=val["linf"],
               grad_rel_l2=grd["grad_rel_l2"], p_inf=p_inf, p_inf_hjb=p_inf_hjb,
               wall_s=wall, history=hist,
               total_steps=args.inner_steps * args.outer_iters)
    rec.update(p.constants(args.Ltr, args.Lev))
    del solver, net, p
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 5, 10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--sigma0", type=float, default=0.25)
    ap.add_argument("--Ltr", type=float, default=2.0)
    ap.add_argument("--Lev", type=float, default=1.0)
    ap.add_argument("--net", default="mlp", choices=["mlp", "quadplusnn"],
                    help="repeating the comparison with the quadratic ansatz "
                         "tests whether the advantage is due to the training "
                         "structure or to the function class")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-colloc", type=int, default=8192)
    ap.add_argument("--inner-steps", type=int, default=1200)
    ap.add_argument("--outer-iters", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resample-every", type=int, default=25)
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=200_000)
    ap.add_argument("--residual-n", type=int, default=65_536)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="q3")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_backend()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"q3_{args.tag}.jsonl")

    jobs = [(d, sd, m) for d in args.dims for sd in args.seeds
            for m in ("pi", "direct")]
    print(f"Q3: {len(jobs)} runs ({args.inner_steps * args.outer_iters} steps each) "
          f"-> {out}", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for i, (d, sd, m) in enumerate(jobs, 1):
            rec = run_one(args, d, sd, m)
            rec["d"] = d
            rec["net"] = args.net
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  [{i:3d}/{len(jobs)}] d={d:<3d} seed={sd} {m:6s} | "
                  f"rel_l2={rec['rel_l2']:.3e} linf={rec['linf']:.3e} "
                  f"grad={rec['grad_rel_l2']:.3e} p_inf={rec['p_inf']:.3e} hjb={rec['p_inf_hjb']:.3e} "
                  f"{rec['wall_s']:.0f}s (elapsed {(time.time()-t0)/60:.1f}m)",
                  flush=True)


if __name__ == "__main__":
    main()
