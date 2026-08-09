"""Control-affine stochastic control problems with a compact action set.

    dX_t = ( f(X_t) + g(X_t) u_t ) dt + sigma dW_t,
    L(x,u) = -q(x) - u' R u,          u in [-umax, umax]^m,

in the reward convention of main.tex, so that

    T[v,a] = lam v - 0.5 tr(SS' D^2 v) - b(.,a).grad v - L(.,a).

For quadratic control cost and affine control entry the greedy map is explicit:
maximizing -u'Ru + (g(x)u).z over the box gives

    a*(x,z) = clip( 0.5 R^{-1} g(x)' z , +-umax ),

which is the same formula the LQR testbed uses with g = B.  Everything the
solver needs -- drift, running reward, greedy map, and the Monte-Carlo value
scale -- is therefore defined once here; the individual environments only supply
f, g and q.

Unlike the LQR testbed, these problems have no analytic reference and the
control constraint is *active*: the pendulum's torque limit binds hard, since
its control cost coefficient is 1e-3.  That is the setting in which the
compact-action machinery of Section 3 (the measurable greedy selector,
theta_D, concavity dominance) does any work at all.
"""

import numpy as np
import torch


class ControlAffine:
    """Base class; subclasses define f, g_matrix and state_cost."""

    def __init__(self, d, m, lam, sigma0, R_diag, umax, device="cuda",
                 dtype=torch.float32, name="control-affine"):
        self.d, self.m = int(d), int(m)
        self.lam = float(lam)
        self.sigma0 = float(sigma0)
        self.umax = float(umax)
        self.device = torch.device(device)
        self.dtype = dtype
        self.name = name
        kw = dict(device=self.device, dtype=self.dtype)
        self.R_diag = torch.as_tensor(np.atleast_1d(R_diag), **kw).expand(self.m).clone()
        self.sigma2 = torch.as_tensor(self.sigma0 ** 2, **kw)
        self.Lambda = self.nu = self.sigma0 ** 2

    # -- to be provided by subclasses --------------------------------------
    def f(self, x):
        raise NotImplementedError

    def g_matrix(self, x):
        """(B, d, m) control matrix."""
        raise NotImplementedError

    def state_cost(self, x):
        """(B, 1), non-negative."""
        raise NotImplementedError

    # -- derived -----------------------------------------------------------
    def drift(self, x, u):
        return self.f(x) + torch.bmm(self.g_matrix(x), u.unsqueeze(-1)).squeeze(-1)

    def running_reward(self, x, u):
        return -self.state_cost(x) - (u ** 2 * self.R_diag).sum(-1, keepdim=True)

    def greedy(self, x, z):
        """a*(x,z) = clip(0.5 R^{-1} g(x)' z, +-umax)."""
        gz = torch.bmm(self.g_matrix(x).transpose(1, 2), z.unsqueeze(-1)).squeeze(-1)
        return (0.5 * gz / self.R_diag).clamp(-self.umax, self.umax)

    def saturation_fraction(self, x, z):
        """Fraction of points at which the greedy control hits the box.

        For the LQR testbed this is zero by construction; here it is not, and it
        is worth reporting, because it says whether the compact action set is
        doing anything.
        """
        gz = torch.bmm(self.g_matrix(x).transpose(1, 2), z.unsqueeze(-1)).squeeze(-1)
        return float((( 0.5 * gz / self.R_diag).abs() > self.umax).float().mean())

    # -- no analytic reference ---------------------------------------------
    def V_star(self, x):
        raise NotImplementedError(f"{self.name} has no analytic value function")

    def grad_V_star(self, x):
        raise NotImplementedError(f"{self.name} has no analytic value function")

    # -- Monte-Carlo value scale (same estimator as the LQR testbed) -------
    def value_scale(self, half_width, n=1024, horizon=None, dt=0.01, seed=0,
                    policy=None, box=None, clip_states=True, clip_factor=1.5):
        """RMS discounted return under the initial policy; see LQR.value_scale.

        The rollout is confined to `clip_factor` times the training box. Several
        of these systems are open-loop unstable -- the quadrotor diverges under
        u = 0 and the estimate overflows to NaN without this -- and the quantity
        we want is the magnitude of the solution *on the training domain*, so
        restricting the sample paths to a neighbourhood of that domain is the
        right proxy rather than a fudge.
        """
        horizon = horizon or 5.0 / self.lam
        steps = max(1, int(horizon / dt))
        gen = torch.Generator(device=self.device).manual_seed(seed)
        lo, hi = self.state_box(half_width) if box is None else box
        u01 = torch.rand(n, self.d, device=self.device, dtype=self.dtype, generator=gen)
        x = lo + (hi - lo) * u01
        clo, chi = clip_factor * lo, clip_factor * hi
        acc = torch.zeros(n, 1, device=self.device, dtype=self.dtype)
        disc, decay, sq = 1.0, float(np.exp(-self.lam * dt)), float(np.sqrt(dt))
        with torch.no_grad():
            for _ in range(steps):
                u = (torch.zeros(n, self.m, device=self.device, dtype=self.dtype)
                     if policy is None else policy(x))
                acc = acc + disc * self.running_reward(x, u) * dt
                z = torch.randn(n, self.d, device=self.device, dtype=self.dtype,
                                generator=gen)
                x = x + self.drift(x, u) * dt + self.sigma0 * sq * z
                if clip_states:
                    x = torch.max(torch.min(x, chi), clo)
                disc *= decay
        return float(acc.pow(2).mean().sqrt())

    def policy_value_mc(self, x0, policy, horizon=None, dt=0.005, n_paths=8,
                        seed=0, clip_factor=3.0, box_half_width=1.0):
        """E[int e^{-lam t} L dt] under `policy`, per starting point.

        Reward convention, so larger is better.  This is a plain expectation of
        an SDE functional -- no optimization enters -- and it is the only
        performance measure available on the benchmarks that have no reference
        solution.
        """
        horizon = horizon or 10.0 / self.lam
        steps = max(1, int(horizon / dt))
        gen = torch.Generator(device=self.device).manual_seed(seed)
        m0 = x0.shape[0]
        x = x0.repeat_interleave(n_paths, 0)
        lo, hi = self.state_box(box_half_width * clip_factor)
        acc = torch.zeros(x.shape[0], 1, device=self.device, dtype=self.dtype)
        disc, decay, sq = 1.0, float(np.exp(-self.lam * dt)), float(np.sqrt(dt))
        for _ in range(steps):
            u = policy(x)
            with torch.no_grad():
                acc = acc + disc * self.running_reward(x, u) * dt
                z = torch.randn(x.shape, device=self.device, dtype=self.dtype,
                                generator=gen)
                x = torch.max(torch.min(
                    x + self.drift(x, u) * dt + self.sigma0 * sq * z, hi), lo)
            disc *= decay
        per = acc.view(m0, n_paths)
        return per.mean(1), per.std(1) / np.sqrt(n_paths)

    # -- geometry ----------------------------------------------------------
    def state_box(self, half_width):
        """Anisotropic training box: half_width times the per-coordinate scale."""
        s = self.state_scale.to(self.device) * float(half_width)
        return -s, s

    def refresh_bank(self, policy, half_width, n_chains=256, T=3.0, dt=0.005,
                     seed=0, thin=10, frac=0.5, clip_factor=1.5):
        """Replace part of the collocation bank with on-policy states.

        The fixed-policy evaluation equation is minimized in the collocation
        measure, but the estimate's constants are taken over the region the
        closed loop actually visits.  When those differ the surrogate can carry
        a small residual and still give a policy that is anti-aligned with the
        right one exactly where its own trajectories go -- which is what we
        measure on this problem.  Refreshing the bank along the current policy
        closes the gap using model rollouts only.
        """
        gen = torch.Generator(device=self.device).manual_seed(seed + 991)
        x = self.sample_states(n_chains, half_width, generator=gen)
        lo, hi = self.state_box(half_width)
        box = clip_factor * hi
        sq = float(np.sqrt(dt)) * self.sigma0
        keep = []
        for t in range(int(T / dt)):
            u = policy(x)
            x = x + self.drift(x, u) * dt + sq * torch.randn(
                x.shape, device=self.device, dtype=self.dtype, generator=gen)
            x = torch.max(torch.min(x, box), -box)
            if t % thin == 0:
                keep.append(x.clone())
        new = torch.cat(keep)
        old = getattr(self, "bank", None)
        if old is None:
            self.bank = new
        else:
            k = int(frac * old.shape[0])
            idx = torch.randint(0, new.shape[0], (k,), device=self.device,
                                generator=gen)
            self.bank = torch.cat([old[k:], new[idx]])
        return self.bank

    def sample_states(self, n, half_width, generator=None, scale=None):
        """Uniform on the state box.

        `scale` stretches the box per coordinate.  The training and evaluation
        domains need to be shaped independently on these problems: the pendulum
        angle is 2*pi-periodic, so widening it merely repeats the same states,
        while the angular velocity is not and is where the trajectories actually
        leave the box.
        """
        lo, hi = self.state_box(half_width)
        if scale is not None:
            sc = torch.as_tensor(scale, device=self.device, dtype=self.dtype)
            lo, hi = lo * sc, hi * sc
        u = torch.rand(n, self.d, device=self.device, dtype=self.dtype,
                       generator=generator)
        x = lo + (hi - lo) * u
        bank = getattr(self, "bank", None)
        if bank is not None:
            k = n // 2
            idx = torch.randint(0, bank.shape[0], (k,), device=self.device,
                                generator=generator)
            x[:k] = bank[idx]
        return x


# ---------------------------------------------------------------------------
class Pendulum(ControlAffine):
    """Inverted pendulum, state (theta, theta_dot).

        theta_ddot = (3 g / 2 l) sin(theta) + (3 / (m l^2)) u,
        q(x) = c_th theta^2 + c_thd theta_dot^2,   R = c_u.

    The control cost c_u = 1e-3 is three orders below the state cost, so the
    unconstrained greedy control is far outside [-max_torque, max_torque] over
    most of the domain: the box constraint is active, unlike in the LQR
    benchmark.  The noise level of the earlier implementation was sigma = 5e-3,
    which makes the operator very nearly degenerate; we default to the value
    stated in the text instead and keep it configurable.
    """

    def __init__(self, lam=0.5, sigma0=0.1, gravity=10.0, mass=1.0, length=1.0,
                 max_torque=2.0, c_theta=1.0, c_theta_dot=0.1, c_u=1e-3,
                 normalize_angle=True, device="cuda", dtype=torch.float32):
        super().__init__(2, 1, lam, sigma0, c_u, max_torque, device, dtype,
                         name="pendulum")
        self.gravity, self.mass, self.length = gravity, mass, length
        self.c_theta, self.c_theta_dot = c_theta, c_theta_dot
        self.normalize_angle = normalize_angle
        kw = dict(device=self.device, dtype=self.dtype)
        self._gcol = torch.tensor([[0.0], [3.0 / (mass * length ** 2)]], **kw)
        # theta up to pi, theta_dot up to ~pi; used to size the training box
        self.state_scale = torch.tensor([np.pi, np.pi], **kw)

    def f(self, x):
        th, thd = x[:, 0], x[:, 1]
        return torch.stack(
            [thd, (3.0 * self.gravity / (2.0 * self.length)) * torch.sin(th)], 1)

    def g_matrix(self, x):
        return self._gcol.expand(x.shape[0], self.d, self.m)

    def state_cost(self, x):
        th = x[:, 0]
        if self.normalize_angle:
            th = torch.atan2(torch.sin(th), torch.cos(th))
        return (self.c_theta * th ** 2
                + self.c_theta_dot * x[:, 1] ** 2).unsqueeze(-1)


# ---------------------------------------------------------------------------
class Quad2D(ControlAffine):
    """Planar quadrotor in the zeta = sin(theta) parameterization.

        state x = [px, py, zeta, vx, vy, zeta_dot],  u = [thrust dev., torque]
        f = [vx, vy, zeta_dot, -g zeta, g cos(theta) - g,
             -zeta zeta_dot^2 / (1 - zeta^2)]
        g = [[0,0],[0,0],[0,0],[-zeta/m, 0],[cos/m, 0],[0, cos/I]]

    with cos(theta) = sqrt(1 - zeta^2), clamped away from zero.  Thrust is
    pre-loaded at hover, so u = 0 is the hovering control.
    """

    def __init__(self, lam=0.5, sigma0=0.1, gravity=9.81, mass=1.0, inertia=1.0,
                 max_u=3.0, q_diag=(1.0, 1.0, 1.0, 0.1, 0.1, 0.1), r_diag=0.1,
                 device="cuda", dtype=torch.float32):
        super().__init__(6, 2, lam, sigma0, r_diag, max_u, device, dtype,
                         name="quad2d")
        self.gravity, self.mass, self.inertia = gravity, mass, inertia
        kw = dict(device=self.device, dtype=self.dtype)
        self.q_diag = torch.as_tensor(q_diag, **kw)
        self.state_scale = torch.tensor([1.0, 1.0, 0.8, 1.0, 1.0, 1.0], **kw)

    def _cos(self, zeta):
        return torch.sqrt(torch.clamp(1.0 - zeta * zeta, min=1e-6))

    def f(self, x):
        zeta, vx, vy, zd = x[:, 2], x[:, 3], x[:, 4], x[:, 5]
        den = torch.clamp(1.0 - zeta * zeta, min=1e-6)
        return torch.stack([vx, vy, zd,
                            -self.gravity * zeta,
                            self.gravity * (self._cos(zeta) - 1.0),
                            -(zeta * zd ** 2) / den], 1)

    def g_matrix(self, x):
        n = x.shape[0]
        zeta = x[:, 2]
        cos = self._cos(zeta)
        G = torch.zeros(n, self.d, self.m, device=x.device, dtype=x.dtype)
        G[:, 3, 0] = -zeta / self.mass
        G[:, 4, 0] = cos / self.mass
        G[:, 5, 1] = cos / self.inertia
        return G

    def state_cost(self, x):
        return (x ** 2 * self.q_diag).sum(-1, keepdim=True)

    def linearized_lqr(self):
        """Discounted LQR feedback for the linearization at hover.

        This is not the optimal control of the nonlinear problem, so it is not a
        reference for the value function.  It is a calibration point for the
        closed loop: any surrogate worth reporting should at least match the
        policy obtained by ignoring every nonlinearity in the model.  Returns
        (K, P) with u = clip(-Kx) and V_lin(x) = -x'Px - tr(sigma sigma' P)/lam.
        """
        from scipy.linalg import solve_continuous_are
        g, m, I = self.gravity, self.mass, self.inertia
        A = np.zeros((6, 6)); A[0, 3] = A[1, 4] = A[2, 5] = 1.0; A[3, 2] = -g
        B = np.zeros((6, 2)); B[4, 0] = 1.0 / m; B[5, 1] = 1.0 / I
        Q = np.diag(self.q_diag.detach().cpu().numpy().astype(np.float64))
        R = np.diag(self.R_diag.detach().cpu().numpy().astype(np.float64))
        P = solve_continuous_are(A - 0.5 * self.lam * np.eye(6), B, Q, R)
        K = np.linalg.solve(R, B.T @ P)
        kw = dict(device=self.device, dtype=self.dtype)
        return torch.as_tensor(K, **kw), torch.as_tensor(P, **kw)


def build_problem(name, **kw):
    return {"pendulum": Pendulum, "quad2d": Quad2D}[name](**kw)
