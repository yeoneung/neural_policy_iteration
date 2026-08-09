"""Trajectory forensics for the posterior-seeking failure.

Simulates the learned greedy policy and prints, along the trajectory:
  U(t), |theta|, |B'theta| (controlled-subspace magnitude),
  align(t) = fraction of control power pushing energy downhill,
  |u| saturation.
Also decomposes where the trajectories end relative to the target set, and
compares v-gradient direction against the oracle direction B'(-grad U) both
on the uncontrolled corridor and on the learned policy's own trajectory.
"""
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from pinnpi import MLP
from pinnpi.posterior import PosteriorSeek

RESULTS = os.path.join(os.path.dirname(_HERE), "results")
CACHE = os.path.join(os.path.dirname(_HERE), "data", "posterior_cache")

tag = sys.argv[1] if len(sys.argv) > 1 else "forensic"
umax, alpha = 10.0, 0.1
p = PosteriorSeek(CACHE, d=100, m=16, seed=0, umax=umax, alpha=alpha,
                  device="cuda")
net = MLP(p.d, hidden=256, depth=3, input_scale=p.sigma_init,
          output_scale=1.0).to("cuda")
sd = torch.load(os.path.join(RESULTS, f"q6_{tag}_net_s0.pt"))
net.load_state_dict(sd)
print("output_scale from checkpoint: %.3e" % float(net.out_scale))

def pol(th):
    with torch.enable_grad():
        x = th.detach().requires_grad_(True)
        v = net(x)
        g = torch.autograd.grad(v, x, torch.ones_like(v))[0]
    return p.greedy(th, g.detach())

n, dt, T = 64, 1e-3, 6.0
gen = torch.Generator(device="cuda").manual_seed(4242)
th = torch.randn(n, p.d, device="cuda", generator=gen) * p.sigma_init
sq = float(np.sqrt(2 * p.tau * dt))
print(f"\n t      U(med)   |th|   |B'th|  align  sat   u.B'dU(med)")
for t in range(int(T / dt)):
    u = pol(th)
    gU = p.grad_potential(th)
    th = th + (-gU + u @ p.B.T) * dt + sq * torch.randn(
        th.shape, device="cuda", generator=gen)
    if t % 500 == 0 or t == int(T / dt) - 1:
        U = p.potential(th)
        proj = th @ p.B
        dUB = gU @ p.B
        dot = -(u * dUB).sum(1)                      # >0: pushing downhill
        print("%5.2f %9.0f %6.1f %7.2f  %5.2f %5.2f  %9.2f" % (
            (t + 1) * dt, U.median(), th.norm(dim=1).median(),
            proj.norm(dim=1).median(),
            (dot > 0).float().mean(),
            (u.abs() >= umax - 1e-4).float().mean(),
            dot.median()))
U = p.potential(th)
print("\nfinal: median U %.0f  (threshold q0.8 = 142.8)   frac below: %.2f"
      % (U.median(), (U <= 142.8).float().mean()))
print("final |B'theta| median %.2f  vs uncontrolled equilibrium ~ sqrt(m)*tau ~ %.1f"
      % ((th @ p.B).norm(dim=1).median(), np.sqrt(p.m)))

# gradient direction quality on the uncontrolled corridor vs on-policy states
for name, xs in (("corridor (bank)", p.build_bank(n_chains=16, T=4.0, seed=1)[:2000]),
                 ("on-policy final", th)):
    with torch.enable_grad():
        x = xs.detach().requires_grad_(True)
        v = net(x)
        gv = torch.autograd.grad(v, x, torch.ones_like(v))[0]
    a = (gv @ p.B); b = -(p.grad_potential(xs) @ p.B)
    cos = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)
    print("%-16s cos(B'grad v, B'(-grad U)): med %.2f  frac>0 %.2f"
          % (name, cos.median(), (cos > 0).float().mean()))
