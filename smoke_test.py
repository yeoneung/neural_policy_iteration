"""Correctness checks for the new implementation.

1. The analytic V* must annihilate the HJB residual (validates every sign
   convention end to end).  Reported *relative* to the scale of the individual
   terms, since those reach O(10-100) and the arithmetic is float32.
2. Kleinman's ideal policy iteration must converge to the Riccati solution.
3. The Laplacian backends must agree.
4. A short end-to-end PINN-PI run with a generic MLP, no anchoring, no boundary
   condition, and a training box strictly larger than the evaluation box.

Timing lives in bench.py.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pinnpi import LQR, MLP, PINNPI, setup_backend, metrics
from pinnpi.diffops import make_grad_lap

setup_backend()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ok = lambda c: "PASS" if c else "**FAIL**"


class AnalyticV(nn.Module):
    """V*(x) = -x'Px - c, as a Module so it goes through the same operators."""

    def __init__(self, problem):
        super().__init__()
        self.register_buffer("P", problem.P.clone())
        self.register_buffer("c", problem.c_t.clone())

    def forward(self, x):
        return -(x * (x @ self.P)).sum(-1, keepdim=True) - self.c


print("=" * 78)
print("1. residual of the analytic solution   (expect ~ float32 eps, relative)")
print("=" * 78)
for d in (2, 5, 10, 50):
    p = LQR(d=d, lam=0.5, sigma0=0.1, seed=0, device=DEV)
    p.set_umax_for(2.0)
    Vs = AnalyticV(p).to(DEV)
    x = metrics.sample_box(4096, d, 2.0, p.device, p.dtype)
    v, g, lap = make_grad_lap(Vs, "exact")(x)
    u = p.greedy(x, g)
    t1 = p.lam * v
    t2 = 0.5 * p.sigma2 * lap
    t3 = (p.drift(x, u) * g).sum(-1, keepdim=True)
    t4 = p.running_reward(x, u)
    r = t1 - t2 - t3 - t4
    scale = torch.stack([t.abs().max() for t in (t1, t2, t3, t4)]).max()
    rel = float(r.abs().max() / scale)
    g_err = float((g - p.grad_V_star(x)).abs().max())
    u_err = float((u + x @ p.Kstar.T).abs().max())
    print(f"  d={d:3d}  |r|_max/scale={rel:.2e}  (|r|={float(r.abs().max()):.2e}, "
          f"scale={float(scale):.1f})  grad_err={g_err:.1e}  u_err={u_err:.1e}  "
          f"sat={p.saturation_margin(2.0):.2f}  {ok(rel < 1e-4 and p.saturation_margin(2.0) < 1.0)}")

print()
print("=" * 78)
print("2. ideal (Kleinman) policy iteration -> Riccati solution")
print("=" * 78)
for d in (5, 10, 50):
    p = LQR(d=d, seed=0, device=DEV)
    errs = [np.linalg.norm(P - p.P_np) / np.linalg.norm(p.P_np) for P, _, _ in p.ideal_pi(12)]
    print(f"  d={d:3d}  " + " ".join(f"{e:.1e}" for e in errs[:8]) +
          f"   final={errs[-1]:.2e}  {ok(errs[-1] < 1e-10)}")

print()
print("=" * 78)
print("3. Laplacian backends agree")
print("=" * 78)
torch.manual_seed(0)
for d, dt in ((5, torch.float64), (20, torch.float64), (50, torch.float32)):
    net = MLP(d, hidden=64, depth=3).to(DEV).to(dt)
    x = (torch.rand(256, d, device=DEV, dtype=dt) * 2 - 1)
    _, gl, ll = make_grad_lap(net, "exact")(x.clone())
    _, gb, lb = make_grad_lap(net, "exact_batched")(x.clone())
    _, _, lv = make_grad_lap(net, "exact_vmap")(x.clone())
    _, _, lh = make_grad_lap(net, "hutchinson", n_probe=4000)(x.clone())
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
    tol = 1e-11 if dt == torch.float64 else 1e-3
    print(f"  d={d:3d} {str(dt).split('.')[-1]:>7}  batched={rel(lb, ll):.2e}  "
          f"vmap={rel(lv, ll):.2e}  hutch(4k probes)={rel(lh, ll):.2e}  "
          f"{ok(rel(lb, ll) < tol and rel(lv, ll) < tol)}")

print()
print("=" * 78)
print("4. end-to-end PINN-PI  (d=5, generic MLP, no anchor, no BC, D=[-1,1]^d "
      "inside D_train=[-2,2]^d)")
print("=" * 78)
p = LQR(d=5, lam=0.5, sigma0=0.1, seed=0, device=DEV)
p.set_umax_for(2.0)
for k, v in p.constants(2.0, 1.0).items():
    print(f"    {k:22s} {v:.4g}" if isinstance(v, float) else f"    {k:22s} {v}")

ideal = p.ideal_pi(40)
ideal_err = [np.linalg.norm(P - p.P_np) / np.linalg.norm(p.P_np) for P, _, _ in ideal]
print(f"    ideal PI rel err by iter: " + " ".join(f"{e:.1e}" for e in ideal_err[:6]))

net = MLP(5, hidden=128, depth=3).to(DEV)


def cb(n, s):
    m = metrics.value_errors(s.model, s.p, s.Lev, n=100_000)
    return {"rel_l2": m["rel_l2"], "linf": m["linf"], "sup_r": s.sup_residual(8192)}


solver = PINNPI(p, net, train_half_width=2.0, eval_half_width=1.0,
                lap_mode="hutchinson", n_probe=8,
                n_colloc=8192, inner_steps=1500, outer_iters=10,
                lr=1e-3, resample_every=25)
hist = solver.run(callback=cb)
best = min(h["rel_l2"] for h in hist)
print(f"\n  best rel_l2={best:.3e}   final linf={hist[-1]['linf']:.3e}   "
      f"total={hist[-1]['total_time_s']:.0f}s   {ok(best < 1e-2)}")
