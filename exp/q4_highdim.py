"""Q4 -- high-dimensional accuracy, its cost, and how much of it is the ansatz.

Two sub-experiments:

  --mode scaling   accuracy and cost against d.  A scalability claim needs a cost
                   axis, so wall-clock and peak GPU memory are recorded next to
                   the error.

  --mode ansatz    ABLATION of three modelling choices that make the LQR
                   benchmark artificially easy, each of which the main results
                   avoid:
                     * architecture  v(x) = x'Sx + MLP(x) + b, which *contains*
                       the exact solution class for an LQR problem;
                     * policy class  restricted to linear feedback by a
                       least-squares refit, which reduces the scheme to
                       Kleinman's iteration;
                     * anchoring     v(0) pinned to the analytic constant
                       c = tr(sigma sigma' P)/lambda, which leaks the reference
                       solution into the training objective.
                   The earlier implementation used all three simultaneously, so
                   this table is what licenses (or does not license) the claim
                   that the analytic value function is *recovered*.

Usage:
    python exp/q4_highdim.py --mode scaling --dims 2 5 10 20 50 --seeds 0 1 2
    python exp/q4_highdim.py --mode ansatz  --dims 10 50 --seeds 0 1 2
"""

import argparse
import itertools
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinnpi import LQR, PINNPI, build_net, setup_backend, metrics


def run_one(args, d, seed, net_kind="mlp", policy="greedy", anchor="none"):
    p = LQR(d=d, lam=args.lam, sigma0=args.sigma0, seed=seed, device=args.device)
    p.set_umax_for(args.Ltr)
    torch.manual_seed(1000 * seed + 5)
    net = build_net(net_kind, d, hidden=args.hidden, depth=args.depth,
                    input_scale=args.Ltr,
                    output_scale=p.value_scale(args.Ltr)).to(args.device)

    torch.cuda.reset_peak_memory_stats()

    def cb(n, s):
        v = metrics.value_errors(s.model, p, args.Lev, n=args.eval_n)
        return {"rel_l2": v["rel_l2"], "linf": v["linf"]}

    solver = PINNPI(p, net, train_half_width=args.Ltr, eval_half_width=args.Lev,
                    lap_mode=args.lap_mode, n_probe=args.n_probe,
                    n_colloc=args.n_colloc, inner_steps=args.inner_steps,
                    outer_iters=args.outer_iters, lr=args.lr,
                    resample_every=args.resample_every,
                    policy=policy, anchor=anchor, seed=seed, verbose=args.verbose)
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
    p_hat = solver.lp_residual(args.residual_n, exact=True)
    peak_mb = torch.cuda.max_memory_allocated() / 2 ** 20

    rec = dict(seed=seed, net=net_kind, policy=policy, anchor=anchor,
               Ltr=args.Ltr, Lev=args.Lev,
               rel_l2=val["rel_l2"], linf=val["linf"],
               grad_rel_l2=grd["grad_rel_l2"], p_inf=p_inf, p_inf_hjb=p_inf_hjb,
               p_hat=p_hat,
               wall_s=wall, peak_mem_mb=peak_mb, history=hist,
               total_steps=args.inner_steps * args.outer_iters,
               n_params=sum(q.numel() for q in net.parameters()))
    rec.update(p.constants(args.Ltr, args.Lev))
    del solver, net, p
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["scaling", "ansatz"], default="scaling")
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 5, 10, 20, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--sigma0", type=float, default=0.25)
    ap.add_argument("--Ltr", type=float, default=2.0)
    ap.add_argument("--Lev", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-colloc", type=int, default=8192)
    ap.add_argument("--inner-steps", type=int, default=1200)
    ap.add_argument("--outer-iters", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resample-every", type=int, default=25)
    ap.add_argument("--lap-mode", default="auto")
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=200_000)
    ap.add_argument("--residual-n", type=int, default=65_536)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="q4")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_backend()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"q4_{args.mode}_{args.tag}.jsonl")

    if args.mode == "scaling":
        jobs = [(d, sd, "mlp", "greedy", "none")
                for d in args.dims for sd in args.seeds]
    else:
        variants = [("mlp", "greedy", "none"),          # what the paper reports
                    ("quadplusnn", "greedy", "none"),   # + solution-class ansatz
                    ("mlp", "linear_refit", "none"),    # + linear policy class
                    ("mlp", "greedy", "analytic"),      # + anchor to analytic c
                    ("quadplusnn", "linear_refit", "analytic")]  # the old setup
        jobs = [(d, sd) + v for d in args.dims for sd in args.seeds
                for v in variants]

    print(f"Q4[{args.mode}]: {len(jobs)} runs -> {out}", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for i, job in enumerate(jobs, 1):
            d, sd, nk, pol, anc = job
            rec = run_one(args, d, sd, nk, pol, anc)
            rec["d"] = d
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  [{i:3d}/{len(jobs)}] d={d:<3d} seed={sd} {nk:11s} {pol:13s} "
                  f"anchor={anc:8s} | rel_l2={rec['rel_l2']:.3e} "
                  f"linf={rec['linf']:.3e} p_inf={rec['p_inf']:.3e} hjb={rec['p_inf_hjb']:.3e} "
                  f"{rec['wall_s']:.0f}s {rec['peak_mem_mb']:.0f}MB "
                  f"(elapsed {(time.time()-t0)/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
