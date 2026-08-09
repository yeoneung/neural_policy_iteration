"""How far from optimal is the linearized LQR on the quadrotor?

Section 7.6 brackets the quadrotor between hover and the clipped LQR of the
hover linearization, because no reference value function is computable at
d = 6.  That bracket bounds the optimum from below only, so it cannot say
whether falling short of LQR means falling short of optimal -- the
linearization might itself be nearly optimal on the evaluation domain, in
which case the benchmark is barely testing nonlinearity at all.

This settles it on the *deterministic* problem, where the question is cheap:
for a deterministic system the optimal open-loop cost equals the optimal
closed-loop cost, so iLQR on the nonlinear dynamics computes the optimum
directly (up to convergence), and comparing it against a rollout of the LQR
feedback measures exactly what the linearization costs.  With sigma_0 = 0.1
the deterministic problem is a good proxy for the stochastic one; the point is
the *ratio*, which is what decides whether the benchmark is nonlinear.

Usage:
    python exp/q5_ilqr.py --Lev 0.6 1.0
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

from pinnpi.problems import Quad2D

RESULTS = os.path.join(os.path.dirname(_HERE), "results")


def jacobians(p, x, u, dt, eps=1e-4):
    """A = d(step)/dx by central differences, B = d(step)/du exactly.

    The dynamics are control-affine, so d(drift)/du is the control matrix
    itself; only the state Jacobian needs differencing, and vmap/jacrev cannot
    be used here because g_matrix builds its output by in-place assignment.
    """
    n, d = x.shape
    A = torch.empty(n, d, d, device=x.device, dtype=x.dtype)
    for j in range(d):
        e = torch.zeros(1, d, device=x.device, dtype=x.dtype)
        e[0, j] = eps
        fp = p.drift(x + e, u)
        fm = p.drift(x - e, u)
        A[:, :, j] = (fp - fm) * (dt / (2 * eps))
    A = A + torch.eye(d, device=x.device, dtype=x.dtype)
    B = p.g_matrix(x) * dt
    return A, B


def rollout_cost(p, x0, U, dt, gam, box=None):
    """Discounted quadratic cost of an open-loop sequence; returns (cost, X).

    States are clipped to `box` exactly as the Monte-Carlo estimator of
    Section 7.6 clips them: under zero control the quadrotor tips past
    |zeta| = 1, where the 1/(1 - zeta^2) term in the drift is unbounded and the
    rollout returns NaN rather than a large number.  Clipping keeps the
    baseline finite and comparable across policies.
    """
    X, x, c = [x0], x0, torch.zeros(x0.shape[0], device=x0.device,
                                    dtype=x0.dtype)
    for t in range(U.shape[0]):
        u = U[t]
        c = c + (gam ** t) * dt * ((x ** 2 * p.q_diag).sum(-1)
                                   + (u ** 2 * p.R_diag).sum(-1))
        x = x + p.drift(x, u) * dt
        if box is not None:
            x = torch.max(torch.min(x, box), -box)
        X.append(x)
    return c, X


def ilqr(p, x0, horizon=100, dt=0.05, iters=25, reg=1e-6, U0=None, box=None):
    """Batched iLQR on the nonlinear dynamics with a box constraint on u."""
    n = x0.shape[0]
    gam = float(np.exp(-p.lam * dt))
    umax = torch.as_tensor(p.umax, device=p.device, dtype=p.dtype)
    U = torch.zeros(horizon, n, p.m, device=p.device, dtype=p.dtype) \
        if U0 is None else U0.clone()
    cost, X = rollout_cost(p, x0, U, dt, gam, box)

    for _ in range(iters):
        AB = [jacobians(p, X[t], U[t], dt) for t in range(horizon)]
        A = torch.stack([ab[0] for ab in AB])
        B = torch.stack([ab[1] for ab in AB])
        Vx = torch.zeros(n, p.d, device=p.device, dtype=p.dtype)
        Vxx = torch.zeros(n, p.d, p.d, device=p.device, dtype=p.dtype)
        K = [None] * horizon
        k = [None] * horizon
        for t in range(horizon - 1, -1, -1):
            w = (gam ** t) * dt
            lx = 2.0 * w * (X[t] * p.q_diag)
            lu = 2.0 * w * (U[t] * p.R_diag)
            lxx = torch.diag(2.0 * w * p.q_diag).expand(n, p.d, p.d)
            luu = torch.diag(2.0 * w * p.R_diag).expand(n, p.m, p.m)
            At, Bt = A[t], B[t]
            Qx = lx + torch.bmm(At.transpose(1, 2), Vx.unsqueeze(-1)).squeeze(-1)
            Qu = lu + torch.bmm(Bt.transpose(1, 2), Vx.unsqueeze(-1)).squeeze(-1)
            Qxx = lxx + At.transpose(1, 2) @ Vxx @ At
            Quu = luu + Bt.transpose(1, 2) @ Vxx @ Bt \
                + reg * torch.eye(p.m, device=p.device, dtype=p.dtype)
            Qux = Bt.transpose(1, 2) @ Vxx @ At
            Qui = torch.linalg.inv(Quu)
            k[t] = -torch.bmm(Qui, Qu.unsqueeze(-1)).squeeze(-1)
            K[t] = -torch.bmm(Qui, Qux)
            Vx = Qx + torch.bmm(Qux.transpose(1, 2), k[t].unsqueeze(-1)).squeeze(-1) \
                + torch.bmm(K[t].transpose(1, 2), Qu.unsqueeze(-1)).squeeze(-1) \
                + torch.bmm(K[t].transpose(1, 2),
                            torch.bmm(Quu, k[t].unsqueeze(-1))).squeeze(-1)
            Vxx = Qxx + K[t].transpose(1, 2) @ Quu @ K[t] \
                + K[t].transpose(1, 2) @ Qux + Qux.transpose(1, 2) @ K[t]
            Vxx = 0.5 * (Vxx + Vxx.transpose(1, 2))

        improved = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
            Un, x = [], x0
            for t in range(horizon):
                du = alpha * k[t] + torch.bmm(
                    K[t], (x - X[t]).unsqueeze(-1)).squeeze(-1)
                u = (U[t] + du).clamp(-umax, umax)
                Un.append(u)
                x = x + p.drift(x, u) * dt
                if box is not None:
                    x = torch.max(torch.min(x, box), -box)
            Un = torch.stack(Un)
            cn, Xn = rollout_cost(p, x0, Un, dt, gam, box)
            if cn.mean() < cost.mean():
                U, cost, X, improved = Un, cn, Xn, True
                break
        if not improved:
            break
    return U, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lev", type=float, nargs="+", default=[0.6, 1.0])
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="ilqr")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"q5_{args.tag}.jsonl")
    p = Quad2D(device=args.device)
    K, _ = p.linearized_lqr()
    umax = torch.as_tensor(p.umax, device=p.device, dtype=p.dtype)
    gam = float(np.exp(-p.lam * args.dt))

    for Lev in args.Lev:
        gen = torch.Generator(device=p.device).manual_seed(4242)
        x0 = p.sample_states(args.n, Lev, generator=gen)
        lo, hi = p.state_box(Lev)
        box = 1.5 * hi
        box[2] = torch.clamp(box[2], max=0.95)      # keep |zeta| < 1

        # LQR feedback rollout on the nonlinear dynamics (deterministic)
        Ul, x = [], x0
        for _ in range(args.horizon):
            u = (-(x @ K.T)).clamp(-umax, umax)
            Ul.append(u)
            x = x + p.drift(x, u) * args.dt
            x = torch.max(torch.min(x, box), -box)
        Ul = torch.stack(Ul)
        c_lqr, _ = rollout_cost(p, x0, Ul, args.dt, gam, box)
        c_zero, _ = rollout_cost(
            p, x0, torch.zeros_like(Ul), args.dt, gam, box)

        t0 = time.time()
        # warm-start from the LQR sequence: iLQR can only improve on it
        _, c_ilqr = ilqr(p, x0, horizon=args.horizon, dt=args.dt,
                         iters=args.iters, U0=Ul, box=box)
        wall = time.time() - t0

        z, l, i = (float(c_zero.mean()), float(c_lqr.mean()),
                   float(c_ilqr.mean()))
        rec = {"Lev": Lev, "horizon": args.horizon, "dt": args.dt,
               "cost_zero": z, "cost_lqr": l, "cost_ilqr": i,
               "lqr_excess_over_ilqr": (l - i) / i, "wall_s": wall}
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"Lev={Lev}: cost  hover {z:8.3f}   LQR {l:8.3f}   "
              f"iLQR {i:8.3f}   -> LQR is {(l-i)/i*100:5.1f}% above optimal "
              f"({wall:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
