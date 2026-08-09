"""Q6 -- posterior seeking in d = 100 by controlled Langevin dynamics.

The claim of Section 7.7 is a finite-time acceleration statement: from
overdispersed starts, the controlled dynamics reaches low-energy regions of
the posterior more often at short horizons and earlier at all horizons than
uncontrolled Langevin dynamics.  Metrics:

  hit rate  P(tau_q <= H)   and   mean hitting time  E[tau_q | tau_q <= H]

for energy thresholds U_q at posterior quantiles q in {0.8, 0.5, 0.3},
estimated from a long uncontrolled reference chain started at the MAP, and
horizons H in {0.5, 1, 3, 5, 10}.

Baselines: uncontrolled Langevin (the comparison the claim is about) and a
random control (same magnitude, no value function) to rule out "any forcing
helps".

Usage:
    python exp/q6_posterior.py --seeds 0 1 2
    python exp/q6_posterior.py --prep-only            # data + reference only
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from pinnpi import MLP, PINNPI, setup_backend
from pinnpi.posterior import PosteriorSeek

RESULTS = os.path.join(os.path.dirname(_HERE), "results")
CACHE = os.path.join(os.path.dirname(_HERE), "data", "posterior_cache")


# --------------------------------------------------------------------------
def reference_thresholds(p, quantiles, T=100.0, dt=None, n_chains=8,
                         burn_frac=0.3, seed=0):
    """Energy quantiles of the posterior from uncontrolled Langevin chains.

    Chains start at the MAP, so burn-in is short; the thresholds are stored
    with the run so the controlled and uncontrolled evaluations use the same
    targets.
    """
    lam_max = p.hessian_max_eig(p.theta_map())
    if dt is None:
        dt = min(1e-3, 0.5 * 2.0 / lam_max)
    steps = int(T / dt)
    gen = torch.Generator(device=p.device).manual_seed(seed + 999)
    th = p.theta_map().unsqueeze(0).repeat(n_chains, 1)
    sq = float(np.sqrt(2.0 * p.tau * dt))
    keep = []
    thin = max(1, steps // 4000)
    for t in range(steps):
        th = th - p.grad_potential(th) * dt + sq * torch.randn(
            th.shape, device=p.device, dtype=p.dtype, generator=gen)
        if t >= int(burn_frac * steps) and t % thin == 0:
            keep.append(p.potential(th).detach())
    U = torch.cat(keep)
    qs = {q: float(torch.quantile(U, q)) for q in quantiles}
    return qs, dt, float(lam_max), float(U.median())


def hitting(p, policy, thresholds, horizons, n=256, dt=1e-3, seed=0):
    """First hitting times of {U <= U_q} from overdispersed starts.

    Starts are drawn from the *initial law* directly, never through
    sample_states: with bank collocation enabled the latter mixes in states
    that are already inside the target region, which contaminates the metric.
    """
    gen = torch.Generator(device=p.device).manual_seed(seed + 4242)
    th = torch.randn(n, p.d, device=p.device, dtype=p.dtype,
                     generator=gen) * p.sigma_init
    T = max(horizons)
    steps = int(T / dt)
    sq = float(np.sqrt(2.0 * p.tau * dt))
    qs = sorted(thresholds)
    hit_t = {q: torch.full((n,), float("inf"), device=p.device) for q in qs}
    for t in range(steps):
        u = policy(th)
        drift = -p.grad_potential(th) + u @ p.B.T
        th = th + drift * dt + sq * torch.randn(
            th.shape, device=p.device, dtype=p.dtype, generator=gen)
        U = p.potential(th)
        now = (t + 1) * dt
        for q in qs:
            m = (U <= thresholds[q]) & torch.isinf(hit_t[q])
            if m.any():
                hit_t[q][m] = now
    out = {}
    for q in qs:
        tq = hit_t[q]
        out[str(q)] = {
            str(H): {
                "hit_rate": float((tq <= H).float().mean()),
                "mean_hit_time": (float(tq[tq <= H].mean())
                                  if (tq <= H).any() else None),
            } for H in horizons}
    return out


def zero_pol(p):
    return lambda th: torch.zeros(th.shape[0], p.m, device=p.device,
                                  dtype=p.dtype)


def random_pol(p, seed):
    gen = torch.Generator(device=p.device).manual_seed(seed + 77)
    def pol(th):
        return p.umax * (2 * torch.rand(th.shape[0], p.m, device=p.device,
                                        dtype=p.dtype, generator=gen) - 1)
    return pol


def greedy_pol(p, net):
    def pol(th):
        with torch.enable_grad():
            x = th.detach().requires_grad_(True)
            v = net(x)
            g = torch.autograd.grad(v, x, torch.ones_like(v))[0]
        return p.greedy(th, g.detach())
    return pol


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--d", type=int, default=100)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--umax", type=float, default=30.0)
    ap.add_argument("--Ltr", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-colloc", type=int, default=4096)
    ap.add_argument("--inner-steps", type=int, default=1200)
    ap.add_argument("--outer-iters", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=256)
    ap.add_argument("--quantiles", type=float, nargs="+", default=[0.8, 0.5, 0.3])
    ap.add_argument("--horizons", type=float, nargs="+", default=[0.5, 1, 3, 5, 10])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="q6")
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--mode", choices=["pi", "direct"], default="pi",
                    help="policy iteration or direct nonlinear-HJB "
                         "minimization at the same total budget")
    ap.add_argument("--weighted", action="store_true",
                    help="weight the residual by 1/(1+U) so the low-energy "
                         "region is not drowned by the start region")
    ap.add_argument("--bank", action="store_true",
                    help="mix collocation with uncontrolled-Langevin path "
                         "states so the descent corridor is sampled")
    args = ap.parse_args()

    setup_backend()
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"q6_{args.tag}.jsonl")

    for seed in args.seeds:
        p = PosteriorSeek(CACHE, d=args.d, m=args.m, lam=args.lam,
                          tau=args.tau, alpha=args.alpha, umax=args.umax,
                          seed=seed, device=args.device)
        thr, dt, lam_max, med = reference_thresholds(
            p, args.quantiles, seed=seed)
        print(f"seed={seed}: hessian lam_max={lam_max:.1f} -> dt={dt:.1e}, "
              f"median ref energy {med:.1f}, thresholds "
              f"{ {q: round(v,1) for q,v in thr.items()} }", flush=True)
        if args.prep_only:
            continue

        if args.bank:
            p.build_bank(seed=seed)
            print("  bank: %d states, energy range [%.0f, %.0f]" % (
                p.bank.shape[0], float(p.potential(p.bank).min()),
                float(p.potential(p.bank).max())), flush=True)
        torch.manual_seed(1000 * seed + 17)
        net = MLP(p.d, hidden=args.hidden, depth=args.depth,
                  input_scale=p.sigma_init * args.Ltr,
                  output_scale=p.value_scale(args.Ltr)).to(args.device)
        solver = PINNPI(p, net, train_half_width=args.Ltr,
                        eval_half_width=args.Ltr, mode=args.mode,
                        lap_mode="hutchinson", n_probe=args.n_probe,
                        n_colloc=args.n_colloc, inner_steps=args.inner_steps,
                        outer_iters=args.outer_iters, lr=args.lr, seed=seed)
        if args.weighted:
            # relative residual: equalize the bottom of the landscape (where
            # the hitting metric is decided) with the 100x-larger start region
            solver.weight_fn = lambda x: 1.0 / (1.0 + p.potential(x)
                                                .unsqueeze(-1))
        def cb(n, solver):
            if args.bank:
                # re-anchor the collocation measure on the current policy's
                # occupation measure (model rollouts only)
                p.refresh_bank_controlled(greedy_pol(p, solver.model),
                                          seed=100 * seed + n)
            # cheap per-update probe: alignment of the control push with the
            # descent direction, and a short-horizon hit rate
            gen = torch.Generator(device=p.device).manual_seed(31 * seed + n)
            th = p.sample_states(512, 1.0, generator=gen)
            with torch.enable_grad():
                xr = th.detach().requires_grad_(True)
                v = solver.model(xr)
                gv = torch.autograd.grad(v, xr, torch.ones_like(v))[0]
            u = p.greedy(th, gv.detach())
            push = u @ p.B.T
            align = float((-(push * p.grad_potential(th)).sum(1) > 0)
                          .float().mean())
            hp = hitting(p, greedy_pol(p, solver.model),
                         {0.8: thr[0.8]}, [3.0], n=64, dt=dt, seed=seed)
            return {"align": align,
                    "hit3": hp["0.8"]["3.0"]["hit_rate"]}

        t0 = time.time()
        hist = solver.run(callback=cb)
        wall = time.time() - t0

        rec = dict(seed=seed, mode=args.mode, d=p.d, m=p.m, lam=p.lam, tau=p.tau,
                   bank=bool(args.bank),
                   per_iter=[{k: h[k] for k in ("iter", "align", "hit3")
                              if k in h} for h in hist],
                   alpha=p.alpha, umax=p.umax, Ltr=args.Ltr, wall_s=wall,
                   dt=dt, lam_max=lam_max, thresholds=thr,
                   p_inf=solver.sup_residual(16_384, exact=True),
                   hit=dict())
        for name, pol in (("pinnpi", greedy_pol(p, net)),
                          ("uncontrolled", zero_pol(p)),
                          ("random", random_pol(p, seed))):
            t1 = time.time()
            rec["hit"][name] = hitting(p, pol, thr, args.horizons,
                                       n=args.eval_n, dt=dt, seed=seed)
            print(f"  eval {name:12s} {time.time()-t1:.0f}s", flush=True)

        torch.save(net.state_dict(),
                   os.path.join(RESULTS, f"q6_{args.tag}_net_s{seed}.pt"))
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        q0 = str(args.quantiles[0])
        h0 = str(float(args.horizons[0]))
        print(f"  seed={seed} done ({wall:.0f}s train). "
              f"q={q0} H={h0}: pinnpi "
              f"{rec['hit']['pinnpi'][q0][h0]['hit_rate']:.2f} vs unc "
              f"{rec['hit']['uncontrolled'][q0][h0]['hit_rate']:.2f}",
              flush=True)
        del solver, net, p
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
