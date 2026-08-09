"""Empirical estimators for the quantities appearing in the error analysis.

All spatial norms are Monte-Carlo estimates over a box:
  * L^inf  -> max over the sample,
  * rel L2 -> ||.||_2 / ||V*||_2 over the sample.

Boxes are cubes [-L, L]^d; the distance of x to the boundary of such a cube is
the Chebyshev distance  L - max_i |x_i|.
"""

import torch


def sample_box(n, d, half_width, device, dtype=torch.float32, generator=None):
    u = torch.rand(n, d, device=device, dtype=dtype, generator=generator)
    return (u * 2.0 - 1.0) * half_width


def dist_to_boundary(x, half_width):
    return half_width - x.abs().amax(dim=-1)


@torch.no_grad()
def value_errors(model, problem, half_width, n=200_000, chunk=100_000, generator=None):
    """rel L2 and L^inf error of the surrogate against V* on [-hw, hw]^d."""
    num = den = 0.0
    linf = 0.0
    left = n
    while left > 0:
        b = min(chunk, left)
        x = sample_box(b, problem.d, half_width, problem.device, problem.dtype, generator)
        e = (model(x) - problem.V_star(x)).squeeze(-1)
        num += float((e ** 2).sum())
        den += float((problem.V_star(x).squeeze(-1) ** 2).sum())
        linf = max(linf, float(e.abs().max()))
        left -= b
    return {"rel_l2": (num / max(den, 1e-30)) ** 0.5, "linf": linf}


def grad_errors(model, problem, half_width, n=50_000, chunk=25_000,
                P_ref=None, generator=None):
    """L^inf / rel-L2 error of grad v against grad V* (or against a reference P)."""
    num = den = 0.0
    linf = 0.0
    left = n
    while left > 0:
        b = min(chunk, left)
        x = sample_box(b, problem.d, half_width, problem.device, problem.dtype, generator)
        x = x.requires_grad_(True)
        v = model(x)
        g = torch.autograd.grad(v, x, torch.ones_like(v))[0]
        with torch.no_grad():
            gref = problem.grad_V_star(x) if P_ref is None else problem.quad_grad(x, P_ref)
            e = (g - gref)
            num += float((e ** 2).sum())
            den += float((gref ** 2).sum())
            linf = max(linf, float(e.norm(dim=-1).max()))
        left -= b
    return {"grad_rel_l2": (num / max(den, 1e-30)) ** 0.5, "grad_linf": linf}


def sup_residual(residual_fn, problem, half_width, n=200_000, chunk=25_000, generator=None):
    """p^infty estimate: max |r| over a fresh dense sample of the training box."""
    m = 0.0
    sq = 0.0
    left = n
    total = 0
    while left > 0:
        b = min(chunk, left)
        x = sample_box(b, problem.d, half_width, problem.device, problem.dtype, generator)
        r = residual_fn(x).detach()
        m = max(m, float(r.abs().max()))
        sq += float((r ** 2).sum())
        total += b
        left -= b
    return {"sup_residual": m, "rms_residual": (sq / total) ** 0.5}


@torch.no_grad()
def error_profile(model, problem, train_half_width, n_bins=24, n=400_000,
                  chunk=100_000, generator=None):
    """Mean/max |v - V*| as a function of distance to the training boundary."""
    edges = torch.linspace(0.0, train_half_width, n_bins + 1, device=problem.device)
    s = torch.zeros(n_bins, device=problem.device)
    mx = torch.zeros(n_bins, device=problem.device)
    cnt = torch.zeros(n_bins, device=problem.device)
    left = n
    while left > 0:
        b = min(chunk, left)
        x = sample_box(b, problem.d, train_half_width, problem.device, problem.dtype, generator)
        e = (model(x) - problem.V_star(x)).squeeze(-1).abs()
        dist = dist_to_boundary(x, train_half_width)
        idx = torch.bucketize(dist, edges[1:-1].contiguous())
        s.index_add_(0, idx, e)
        cnt.index_add_(0, idx, torch.ones_like(e))
        mx = mx.scatter_reduce(0, idx, e, reduce="amax")
        left -= b
    centers = 0.5 * (edges[:-1] + edges[1:])
    ok = cnt > 0
    return {
        "dist": centers[ok].tolist(),
        "mean_abs_err": (s[ok] / cnt[ok]).tolist(),
        "max_abs_err": mx[ok].tolist(),
        "count": cnt[ok].tolist(),
    }


@torch.no_grad()
def net_amplitude_bounds(model, problem, half_width, n=100_000, chunk=50_000):
    """Empirical \\widetilde K and \\widetilde G_D on the training domain."""
    K = G = 0.0
    left = n
    while left > 0:
        b = min(chunk, left)
        x = sample_box(b, problem.d, half_width, problem.device, problem.dtype)
        with torch.enable_grad():
            x = x.requires_grad_(True)
            v = model(x)
            g = torch.autograd.grad(v, x, torch.ones_like(v))[0]
        K = max(K, float(v.abs().max()))
        G = max(G, float(g.norm(dim=-1).max()))
        left -= b
    return {"K_tilde": K, "G_tilde": G}
