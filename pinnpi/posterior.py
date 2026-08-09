"""Posterior seeking: controlled Langevin dynamics on a Bayesian posterior.

The task of Section 7.7: reach low-energy regions of the posterior of a
Bayesian logistic regression (MNIST 3-vs-8, random Fourier features) within a
finite horizon, faster than uncontrolled Langevin dynamics.

    dtheta = (-grad U(theta) + B u) dt + sqrt(2 tau) dW,   u in [-umax, umax]^m
    reward = -U(theta) - (alpha/2)|u|^2

which is the ControlAffine interface with f = -grad U, g(x) = B constant,
state cost U (positive), R = alpha/2 and sigma0 = sqrt(2 tau): the residual's
(sigma0^2/2) Laplacian factor is then tau, and the base-class greedy map
clip(g' z / (2R)) is clip(B' z / alpha), both matching the earlier
implementation of this benchmark.

B has orthonormal columns drawn once per seed (m << d: the control is
low-rank, so the controller must steer through the directions it has).
"""

import os

import numpy as np
import torch

from .problems import ControlAffine

LABEL_NEG, LABEL_POS = 3, 8


# --------------------------------------------------------------------------
# data: MNIST 3-vs-8 -> random Fourier features -> standardized design matrix
# (verbatim logic from the earlier implementation, so cached splits agree)
# --------------------------------------------------------------------------
def _load_mnist(root, train):
    import ssl
    from torchvision.datasets import MNIST
    orig = ssl._create_default_https_context
    try:
        ssl._create_default_https_context = ssl._create_unverified_context
        return MNIST(root=root, train=train, download=True)
    finally:
        ssl._create_default_https_context = orig


def _balanced_split(labels, train_size, seed):
    rng = np.random.default_rng(seed)
    idx_pos = rng.permutation(np.where(labels > 0)[0])
    idx_neg = rng.permutation(np.where(labels < 0)[0])
    k = train_size // 2
    return np.concatenate([idx_pos[:k], idx_neg[:k]])


def prepare_dataset(cache_root, d, seed=0, train_size=1000):
    os.makedirs(cache_root, exist_ok=True)
    cache = os.path.join(cache_root,
                         f"mnist3v8_rff_d{d}_seed{seed}_n{train_size}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["x"], z["y"]

    root = os.path.join(cache_root, "mnist")
    tr = _load_mnist(root, True)
    te = _load_mnist(root, False)
    images = torch.cat([tr.data, te.data]).numpy().astype(np.float32) / 255.0
    labels = torch.cat([tr.targets, te.targets]).numpy()
    keep = (labels == LABEL_NEG) | (labels == LABEL_POS)
    images = images[keep].reshape(-1, 784)
    y = np.where(labels[keep] == LABEL_NEG, -1.0, 1.0).astype(np.float32)

    idx = _balanced_split(y, train_size, seed)
    x, y = images[idx], y[idx]

    # median-distance bandwidth on a subsample, then RFF
    rng = np.random.default_rng(seed)
    sub = x[rng.permutation(len(x))[:500]]
    n2 = (sub * sub).sum(1, keepdims=True)
    d2 = np.maximum(n2 + n2.T - 2.0 * sub @ sub.T, 0.0)
    bw = float(np.sqrt(np.median(d2[np.triu_indices_from(d2, k=1)])))
    w = rng.normal(0.0, 1.0 / max(bw, 1e-6), size=(784, d))
    b = rng.uniform(0.0, 2 * np.pi, size=(d,))
    z = np.sqrt(2.0 / d) * np.cos(x @ w + b)
    z = (z - z.mean(0, keepdims=True)) / np.maximum(z.std(0, keepdims=True), 1e-6)
    z = z.astype(np.float32)
    np.savez_compressed(cache, x=z, y=y)
    return z, y


# --------------------------------------------------------------------------
class PosteriorSeek(ControlAffine):
    def __init__(self, cache_root, d=100, m=16, lam=1.0, tau=1.0, alpha=0.01,
                 umax=30.0, sigma0_sq=5.0, sigma_init=5.0, train_size=1000,
                 seed=0, device="cuda", dtype=torch.float32):
        super().__init__(d, m, lam, float(np.sqrt(2.0 * tau)), alpha / 2.0,
                         umax, device, dtype, name="posterior")
        x, y = prepare_dataset(cache_root, d, seed=seed, train_size=train_size)
        kw = dict(device=self.device, dtype=self.dtype)
        self.X = torch.as_tensor(x, **kw)          # (N, d) features
        self.y = torch.as_tensor(y, **kw)          # (N,)  labels +-1
        self.tau, self.alpha = float(tau), float(alpha)
        self.sigma0_sq, self.sigma_init = float(sigma0_sq), float(sigma_init)
        self.state_scale = sigma_init * torch.ones(d, **kw)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 17)
        q, _ = torch.linalg.qr(torch.randn(d, m, generator=gen), mode="reduced")
        self.B = q.to(**kw)

    # -- energy -------------------------------------------------------------
    def potential(self, theta):
        yz = (theta @ self.X.T) * self.y.unsqueeze(0)
        nll = torch.nn.functional.softplus(-yz).sum(1)
        return nll + 0.5 * theta.pow(2).sum(1) / self.sigma0_sq

    def grad_potential(self, theta):
        yz = (theta @ self.X.T) * self.y.unsqueeze(0)
        w = -self.y.unsqueeze(0) * torch.sigmoid(-yz)
        return w @ self.X + theta / self.sigma0_sq

    def hessian_max_eig(self, theta):
        """Largest Hessian eigenvalue at a point; sets the stable Euler dt."""
        p = torch.sigmoid(self.X @ theta)
        H = (self.X.T * (p * (1 - p)).unsqueeze(0)) @ self.X
        H = H + torch.eye(self.d, device=self.device, dtype=self.dtype) / self.sigma0_sq
        return float(torch.linalg.eigvalsh(H)[-1])

    def theta_map(self, steps=400, lr=0.1):
        th = torch.zeros(self.d, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([th], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            self.potential(th.unsqueeze(0)).mean().backward()
            opt.step()
        return th.detach()

    # -- ControlAffine interface --------------------------------------------
    def f(self, x):
        return -self.grad_potential(x)

    def g_matrix(self, x):
        return self.B.unsqueeze(0).expand(x.shape[0], self.d, self.m)

    def state_cost(self, x):
        return self.potential(x).unsqueeze(-1)

    def build_bank(self, n_chains=64, T=6.0, dt=1e-3, seed=0, thin=10):
        """Bank of states along uncontrolled Langevin paths from the initial law.

        A Gaussian with per-coordinate scale sigma_init concentrates at radius
        sigma_init sqrt(d) ~ 50 in d = 100, while the region the dynamics must
        reach (and pass through) lies at radius ~ 5.  Collocation drawn from
        the initial law alone therefore never sees the descent corridor, and
        the value function is unresolved exactly where the trajectories go.
        The bank fixes this with model information only: it is what the
        uncontrolled dynamics itself visits.
        """
        gen = torch.Generator(device=self.device).manual_seed(seed + 555)
        th = torch.randn(n_chains, self.d, device=self.device,
                         dtype=self.dtype, generator=gen) * self.sigma_init
        sq = float(np.sqrt(2.0 * self.tau * dt))
        keep = []
        for t in range(int(T / dt)):
            th = th - self.grad_potential(th) * dt + sq * torch.randn(
                th.shape, device=self.device, dtype=self.dtype, generator=gen)
            if t % thin == 0:
                keep.append(th.clone())
        self.bank = torch.cat(keep)
        return self.bank

    def refresh_bank_controlled(self, policy, n_chains=64, T=6.0, dt=1e-3,
                                seed=0, thin=10, frac=0.5):
        """Replace part of the bank with states the *controlled* dynamics visits.

        The fixed-policy evaluation equation is solved in sup norm over the
        collocation measure; the measure that matters is the occupation
        measure of the current policy.  Without this, the policy can push
        trajectories into regions the collocation never covers, where the
        extrapolated gradient keeps pushing outward -- a self-sustaining trap
        that the uncontrolled bank cannot see.
        """
        gen = torch.Generator(device=self.device).manual_seed(seed + 777)
        th = torch.randn(n_chains, self.d, device=self.device,
                         dtype=self.dtype, generator=gen) * self.sigma_init
        sq = float(np.sqrt(2.0 * self.tau * dt))
        keep = []
        for t in range(int(T / dt)):
            u = policy(th)
            th = th + (-self.grad_potential(th) + u @ self.B.T) * dt                  + sq * torch.randn(th.shape, device=self.device,
                                    dtype=self.dtype, generator=gen)
            if t % thin == 0:
                keep.append(th.clone())
        new = torch.cat(keep)
        k = int(frac * self.bank.shape[0])
        idx = torch.randint(0, new.shape[0], (k,), device=self.device,
                            generator=gen)
        self.bank = torch.cat([self.bank[k:], new[idx]])
        return new

    def sample_states(self, n, half_width, generator=None, scale=None):
        """Half from the overdispersed initial law, half from the path bank.

        Without the bank (before build_bank is called) this reduces to the
        Gaussian initial law.
        """
        g = generator
        x = torch.randn(n, self.d, device=self.device, dtype=self.dtype,
                        generator=g) * (self.sigma_init * half_width)
        bank = getattr(self, "bank", None)
        if bank is None:
            return x
        k = n // 2
        idx = torch.randint(0, bank.shape[0], (k,), device=self.device,
                            generator=g)
        x[:k] = bank[idx]
        return x
