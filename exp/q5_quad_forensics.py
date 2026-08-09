"""Why is the default quadrotor surrogate worse than doing nothing?

The calibration says the learned policy is not merely uninformative: doing
nothing returns -6.9, a fresh random saturated control -8.1, and the learned
policy -10.2, which sits closer to the deliberately destabilising -Kx feedback
(-12.2).  That pattern means a systematic sign error rather than noise, and it
is the same signature the posterior-seeking run showed in d = 100.

This measures it directly.  For a state x the greedy control is
a = clip(g(x)' grad v / (2R)); the LQR feedback -Kx is near-optimal here (iLQR
puts it within 3%), so the cosine between the two, evaluated both on the
collocation distribution and on the states the learned closed loop actually
visits, says whether the surrogate gradient points the right way and where it
stops doing so.
"""

import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from pinnpi import MLP
from pinnpi.problems import Quad2D

RESULTS = os.path.join(os.path.dirname(_HERE), "results")
tag = sys.argv[1] if len(sys.argv) > 1 else "quaddiag"

p = Quad2D(device="cuda")
K, _ = p.linearized_lqr()
umax = torch.as_tensor(p.umax, device=p.device, dtype=p.dtype)
net = MLP(p.d, hidden=256, depth=3, input_scale=float(p.state_scale.max()),
          output_scale=1.0).to("cuda")
net.load_state_dict(torch.load(
    os.path.join(RESULTS, f"q5_{tag}_net_quad2d_s0_pi.pt")))
print("output scale in checkpoint: %.3f" % float(net.out_scale))


def greedy(x):
    with torch.enable_grad():
        xr = x.detach().requires_grad_(True)
        v = net(xr)
        g = torch.autograd.grad(v, xr, torch.ones_like(v))[0]
    return p.greedy(x, g.detach()), g.detach()


def report(x, label):
    a, _ = greedy(x)
    a_ref = (-(x @ K.T)).clamp(-umax, umax)
    cos = (a * a_ref).sum(1) / (a.norm(dim=1) * a_ref.norm(dim=1) + 1e-12)
    print("  %-26s cos(a_learned, a_LQR): median %6.2f   frac>0 %4.2f   "
          "|a| %5.2f vs |a_LQR| %5.2f   sat %4.2f"
          % (label, cos.median(), (cos > 0).float().mean(),
             a.norm(dim=1).mean(), a_ref.norm(dim=1).mean(),
             (a.abs() >= umax - 1e-4).float().mean()))


# collocation distribution (what training saw) and the evaluation domain
torch.manual_seed(0)
report(p.sample_states(20000, 1.0), "training box")
report(p.sample_states(20000, 0.6), "evaluation box")

# states the learned closed loop actually visits
gen = torch.Generator(device=p.device).manual_seed(4242)
x = p.sample_states(256, 0.6, generator=gen)
dt, sq = 0.005, float(np.sqrt(0.005)) * p.sigma0
lo, hi = p.state_box(0.6)
box = 1.5 * hi
box[2] = torch.clamp(box[2], max=0.95)
for t in range(400):
    a, _ = greedy(x)
    x = x + p.drift(x, a) * dt + sq * torch.randn(
        x.shape, device=p.device, generator=gen)
    x = torch.max(torch.min(x, box), -box)
    if t in (39, 199, 399):
        report(x, f"on-policy, t={(t+1)*dt:.1f}s")
