"""Convergence of the pendulum surrogate against the grid solution, per update.

The closed-loop return saturates: one Howard step from u = 0 already closes
$98\\%$ of the gap, because the return is stationary at the optimal policy and
a range of policies achieves nearly the same value.  It is therefore a poor
measure of how the iteration converges.  The value error against the grid
reference is not stationary in the same way, and it is the quantity
Proposition~\\ref{prop:closed_recursion} is stated in terms of, so we track it
per policy update from the checkpoints written by --save-every.

Usage:
    python exp/q5_conv_curve.py pend_ema05
"""
import glob
import importlib.util
import json
import os
import re
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from pinnpi import MLP
from pinnpi.problems import Pendulum

_spec = importlib.util.spec_from_file_location(
    "pref", os.path.join(_HERE, "e0_pendulum_ref.py"))
pref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pref)

RESULTS = os.path.join(os.path.dirname(_HERE), "results")
tag = sys.argv[1] if len(sys.argv) > 1 else "pendwhy"
Lev = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6

p = Pendulum(device="cuda")
grid = dict(np.load(os.path.join(RESULTS, "e0_pendulum_grid.npz")))
gen = torch.Generator(device=p.device).manual_seed(0)
x = p.sample_states(100_000, Lev, generator=gen)
vg = pref.interp(grid["TH"], grid["WW"], grid["V"], x.cpu().numpy())
# TH and WW are meshgrids: theta varies along axis 0, theta_dot along axis 1
gx, gy = np.gradient(grid["V"])
dth = float(grid["TH"][1, 0] - grid["TH"][0, 0])
dw = float(grid["WW"][0, 1] - grid["WW"][0, 0])
Gth = pref.interp(grid["TH"], grid["WW"], gx / dth, x.cpu().numpy())
Gw = pref.interp(grid["TH"], grid["WW"], gy / dw, x.cpu().numpy())
Gref = np.stack([Gth, Gw], 1)

by_seed = {}
for fn in glob.glob(os.path.join(RESULTS, f"q5_{tag}_it*_s*.pt")):
    m = re.search(r"_it(\d+)_s(\d+)\.pt$", fn)
    by_seed.setdefault(int(m.group(2)), []).append((int(m.group(1)), fn))

if not by_seed:
    sys.exit(f"no checkpoints for tag {tag}")

# The greedy control is bang-bang on 99% of the domain, so it depends on the
# sign of the control-direction derivative dV/dtheta_dot and not on its size:
# a surrogate can carry an O(1) relative gradient error and still act
# optimally.  The sign agreement is what the policy actually consumes.
print("seed  update   rel L2(v)   rel L2(grad v)   sign agreement")
for seed in sorted(by_seed):
    for it, fn in sorted(by_seed[seed]):
        net = MLP(p.d, hidden=256, depth=3,
                  input_scale=float(p.state_scale.max()),
                  output_scale=1.0).to("cuda")
        net.load_state_dict(torch.load(fn))
        xr = x.detach().requires_grad_(True)
        v = net(xr)
        g = torch.autograd.grad(v, xr, torch.ones_like(v))[0].detach()
        v = v.squeeze(-1).detach().cpu().numpy()
        e = np.linalg.norm(v - vg) / np.linalg.norm(vg)
        gn = g.cpu().numpy()
        eg = np.linalg.norm(gn - Gref) / np.linalg.norm(Gref)
        agree = float(np.mean(np.sign(gn[:, 1]) == np.sign(Gref[:, 1])))
        print("%4d %7d %11.4f %15.4f %16.4f" % (seed, it, e, eg, agree))
