"""Differential operators for scalar networks.

Every backend returns the triple ``(v, grad_v, lap_v)`` from a single forward
pass, so the caller never has to evaluate the network twice.

Measured on an RTX 4080 SUPER (batch 4096, hidden 256, depth 3), ms per
forward+backward step:

    d      exact(loop)   exact_batched   exact_vmap   hutchinson(k=4)
    5          5.4            6.6            5.8           4.4
   10         10.6           20.4           11.0           4.4
   20         19.0           72.0           21.8           4.4
   50         46.8          383.3           51.4           4.3
  100         94.0         1443.4          102.4           4.4

The batched double-backward materializes a ``(d, B, d)`` tensor and is O(d^2)
in practice, so the plain loop is the best *exact* path.  Hutchinson is
d-independent and is the default for training: the term it estimates enters the
residual with the prefactor ``sigma_0^2 / 2``, which is 5e-3 at the noise levels
used here, so its variance is negligible next to the drift term.  All *reported*
residuals are computed exactly.
"""

import torch
from torch.func import functional_call, grad, jacfwd, vmap


def grad_lap_loop(model, x):
    """Exact, via d sequential second backward passes.  O(d) launches."""
    x = x.requires_grad_(True)
    v = model(x)
    g = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
    lap = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    for i in range(x.shape[1]):
        lap = lap + torch.autograd.grad(g[:, i].sum(), x, create_graph=True)[0][:, i]
    return v, g, lap.unsqueeze(-1)


def grad_lap_batched(model, x, create_graph=True):
    """Exact, via one vmapped double-backward over the identity basis.  O(d^2) memory."""
    x = x.requires_grad_(True)
    v = model(x)
    g = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
    B, d = x.shape
    basis = torch.eye(d, device=x.device, dtype=x.dtype).unsqueeze(1).expand(d, B, d)
    rows = torch.autograd.grad(g, x, grad_outputs=basis,
                               create_graph=create_graph, is_grads_batched=True)[0]
    return v, g, rows.diagonal(dim1=0, dim2=2).sum(-1).unsqueeze(-1)


def grad_lap_hutch(model, x, n_probe=8, generator=None):
    """Rademacher/Hutchinson trace estimator.  Cost independent of d."""
    x = x.requires_grad_(True)
    v = model(x)
    g = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
    lap = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
    for _ in range(n_probe):
        z = torch.randint(0, 2, x.shape, device=x.device, generator=generator).to(x.dtype) * 2 - 1
        gz = (g * z).sum(-1, keepdim=True)
        Hz = torch.autograd.grad(gz, x, torch.ones_like(gz), create_graph=True)[0]
        lap = lap + (Hz * z).sum(-1, keepdim=True)
    return v, g, lap / float(n_probe)


class ExactGradLap:
    """Exact, via vmap(jacfwd(grad(f))).  Kept for reference; see the table above."""

    def __init__(self, model, chunk_size=None):
        self.model = model
        self.chunk_size = chunk_size

        def f(params, buffers, x):
            return functional_call(model, (params, buffers), (x.unsqueeze(0),)).squeeze()

        self._g = grad(f, argnums=2)
        self._h = jacfwd(self._g, argnums=2)

    def __call__(self, x):
        p = dict(self.model.named_parameters())
        b = dict(self.model.named_buffers())

        def one(xi):
            return self._g(p, b, xi), torch.diagonal(self._h(p, b, xi), dim1=-2, dim2=-1).sum(-1)

        if self.chunk_size is None:
            g, lap = vmap(one)(x)
        else:
            gs, ls = [], []
            for xi in x.split(self.chunk_size, dim=0):
                gi, li = vmap(one)(xi)
                gs.append(gi)
                ls.append(li)
            g, lap = torch.cat(gs), torch.cat(ls)
        return self.model(x), g, lap.unsqueeze(-1)


def make_grad_lap(model, mode="hutchinson", chunk_size=None, n_probe=8, d=None):
    """Factory returning ``x -> (v, grad_v, lap_v)``.

    ``mode="auto"`` picks the exact loop in low dimension, where its d passes
    cost no more than the n_probe passes of the estimator, and Hutchinson above
    that.  This keeps the small-d experiments free of any estimator bias at no
    cost in wall-clock.
    """
    if mode == "auto":
        if d is None:
            raise ValueError("mode='auto' requires d")
        mode = "exact" if d <= n_probe + 4 else "hutchinson"
    if mode in ("exact", "loop"):
        return lambda x: grad_lap_loop(model, x)
    if mode == "exact_batched":
        return lambda x: grad_lap_batched(model, x)
    if mode == "exact_vmap":
        op = ExactGradLap(model, chunk_size=chunk_size)
        return lambda x: op(x)
    if mode == "hutchinson":
        return lambda x: grad_lap_hutch(model, x, n_probe=n_probe)
    raise ValueError(mode)
