"""Value-function surrogates.

`MLP` is the model used for all main results: a plain tanh multilayer
perceptron, C^infty, with no problem-specific structure.

`QuadPlusNN` reproduces the ansatz used by the earlier implementation,
v(x) = x'Sx + MLP(x) + b.  For an LQR problem this *contains the exact solution
class*, so it is kept only to quantify, as an ablation, how much of the reported
accuracy is attributable to the parameterization rather than to the algorithm.
"""

import torch
import torch.nn as nn


def _mlp(d, hidden, depth, activation="tanh"):
    act = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}[activation]
    dims = [d] + [hidden] * depth + [1]
    layers = []
    for i in range(len(dims) - 2):
        layers += [nn.Linear(dims[i], dims[i + 1]), act()]
    layers += [nn.Linear(dims[-2], dims[-1])]
    return nn.Sequential(*layers)


class InputScale(nn.Module):
    """Fixed input rescaling; keeps pre-activations O(1) as d grows.

    `scale` may be a scalar or a per-coordinate vector.  A scalar is only
    adequate when the state coordinates share a scale: on the LQR testbed the
    value function's curvature spans a factor of four across directions and
    the choice is immaterial, while on the planar quadrotor it spans a factor
    of 216, and there the coordinate the loss is dominated by is not one the
    greedy map reads.
    """

    def __init__(self, scale):
        super().__init__()
        t = torch.as_tensor(scale, dtype=torch.get_default_dtype())
        self.register_buffer("scale", t.reshape(-1) if t.ndim else t)

    def forward(self, x):
        return x / self.scale


class MLP(nn.Module):
    """Plain tanh MLP.  No quadratic term, no anchoring, no solution structure.

    `output_scale` non-dimensionalizes the target.  Without it the residual is
    dominated by the running-cost term L, whose magnitude is O(sup|L|), and the
    cheapest descent direction is the constant v = E[L]/lambda: we measured the
    network collapsing to exactly that constant, with the result independent of
    depth.  Multiplying the network output by a fixed scale read off the problem
    data (sup|L|/lambda, i.e. the size of the solution, *not* its shape) puts the
    network in O(1) units and removes the pathology.  This uses only the running
    cost and the discount rate, never the reference solution.
    """

    def __init__(self, d, hidden=256, depth=3, activation="tanh",
                 xavier_gain=1.0, input_scale=None, output_scale=None):
        super().__init__()
        self.d = d
        self.scaler = (InputScale(input_scale)
                       if input_scale is not None else None)
        self.register_buffer("out_scale",
                             torch.as_tensor(float(output_scale or 1.0)))
        self.net = _mlp(d, hidden, depth, activation)
        if xavier_gain != 1.0:
            for mod in self.net:
                if isinstance(mod, nn.Linear):
                    nn.init.xavier_normal_(mod.weight, gain=xavier_gain)
                    nn.init.zeros_(mod.bias)

    def forward(self, x):
        if self.scaler is not None:
            x = self.scaler(x)
        return self.net(x) * self.out_scale


class QuadPlusNN(nn.Module):
    """ABLATION ONLY: v(x) = x'Sx + MLP(x) + b -- contains the LQR solution class."""

    def __init__(self, d, hidden=256, depth=3, activation="tanh",
                 xavier_gain=1.0, input_scale=None, output_scale=None):
        super().__init__()
        self.d = d
        self.S_raw = nn.Parameter(torch.zeros(d, d))
        self.b = nn.Parameter(torch.zeros(1))
        self.scaler = (InputScale(input_scale)
                       if input_scale is not None else None)
        self.register_buffer("out_scale",
                             torch.as_tensor(float(output_scale or 1.0)))
        self.net = _mlp(d, hidden, depth, activation)
        if xavier_gain != 1.0:
            for mod in self.net:
                if isinstance(mod, nn.Linear):
                    nn.init.xavier_normal_(mod.weight, gain=xavier_gain)
                    nn.init.zeros_(mod.bias)

    def sym_S(self):
        return 0.5 * (self.S_raw + self.S_raw.T)

    def forward(self, x):
        quad = (x * (x @ self.sym_S())).sum(-1, keepdim=True)
        z = self.scaler(x) if self.scaler is not None else x
        return (quad + self.net(z) + self.b) * self.out_scale


def build_net(kind, d, **kw):
    return {"mlp": MLP, "quadplusnn": QuadPlusNN}[kind](d, **kw)
