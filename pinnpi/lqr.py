"""Bounded-control stochastic LQR testbed with exact references.

Sign convention follows main.tex (REWARD convention):

    dX = (A X + B u) dt + sigma dW,      L(x,u) = -x'Qx - u'Ru,
    residual operator   T[v,a] = lam*v - 0.5*tr(SS' D^2 v) - b(.,a).grad v - L(.,a)

Optimal value / feedback:
    V*(x) = -x'Px - c,   u*(x) = -R^{-1} B' P x,   c = tr(SS'P)/lam
with P the stabilizing solution of the discounted CARE
    A'P + PA - P B R^{-1} B' P - lam P + Q = 0,
equivalently the standard CARE for Atil = A - (lam/2) I.

Greedy map (control-affine, quadratic control cost, box constraint):
    a*(x,z) = clip( 0.5 R^{-1} B' z , -umax, umax )
so that with z = grad V* = -2Px we recover u* above.

Ideal Howard/Kleinman iteration for a linear policy u = -Kx:
    v_K(x) = -x'P_K x - c_K,   c_K = tr(SS'P_K)/lam,
    (A - BK - (lam/2)I)' P_K + P_K (A - BK - (lam/2)I) + Q + K'RK = 0,
    K_next = R^{-1} B' P_K.
"""

import numpy as np
import torch
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov


# ----------------------------------------------------------------------------
# system generation
# ----------------------------------------------------------------------------
def sample_system(d, m=None, beta=1.0, rng=None, max_tries=5000):
    """Paper-style randomized system: M~N(0,1)/sqrt(d), A = M - beta I (Hurwitz)."""
    rng = rng or np.random.default_rng(0)
    m = d if m is None else m
    for _ in range(max_tries):
        A = rng.standard_normal((d, d)) / np.sqrt(d) - beta * np.eye(d)
        if np.max(np.real(np.linalg.eigvals(A))) < 0.0:
            B = rng.standard_normal((d, m)) / np.sqrt(d)
            return A, B
    raise RuntimeError("failed to sample a Hurwitz A; increase beta or max_tries")


class LQR:
    """Bounded-control stochastic LQR with analytic references."""

    def __init__(self, d, m=None, lam=0.5, sigma0=0.1, q_scale=1.0, r_scale=1.0,
                 umax=None, umax_margin=1.5, beta=1.0, b_scale=1.0, seed=0,
                 device="cuda", dtype=torch.float32):
        # `beta` sets the open-loop stability margin (A = M/sqrt(d) - beta I) and
        # `b_scale` the control authority.  Both are needed to reach a weakly
        # dissipative *closed* loop: LQR always stabilizes, so shrinking beta
        # alone is not enough -- the optimal feedback simply does the work
        # instead.  Shrinking B as well leaves A - B K* close to marginally
        # stable, which is the regime in which boundary influence propagates.
        self.d = d
        self.m = d if m is None else m
        self.lam = float(lam)
        self.sigma0 = float(sigma0)
        self.device = torch.device(device)
        self.dtype = dtype

        rng = np.random.default_rng(seed)
        A, B = sample_system(d, self.m, beta=beta, rng=rng)
        B = b_scale * B
        Q = q_scale * np.eye(d)
        R = r_scale * np.eye(self.m)

        Atil = A - 0.5 * self.lam * np.eye(d)
        P = solve_continuous_are(Atil, B, Q, R)
        Sigma = (sigma0 ** 2) * np.eye(d)
        c = float(np.trace(Sigma @ P) / self.lam)

        self.A_np, self.B_np, self.Q_np, self.R_np, self.P_np = A, B, Q, R, P
        self.c = c
        self.Kstar_np = np.linalg.solve(R, B.T @ P)          # u* = -Kstar x
        self.beta = beta
        self.b_scale = b_scale

        # ellipticity constants (Sigma = sigma0^2 I)
        self.Lambda = sigma0 ** 2
        self.nu = sigma0 ** 2

        self._to_torch()
        self.umax = self._pick_umax(umax, umax_margin)

    def _to_torch(self):
        kw = dict(device=self.device, dtype=self.dtype)
        t = lambda x: torch.as_tensor(np.ascontiguousarray(x), **kw)
        self.A = t(self.A_np)
        self.B = t(self.B_np)
        self.Q = t(self.Q_np)
        self.R = t(self.R_np)
        self.Rinv = torch.linalg.inv(self.R)
        self.P = t(self.P_np)
        self.Kstar = t(self.Kstar_np)
        self.c_t = torch.as_tensor(self.c, **kw)
        self.sigma2 = torch.as_tensor(self.sigma0 ** 2, **kw)

    # -- control bound ------------------------------------------------------
    def _pick_umax(self, umax, margin):
        need = float(margin * np.abs(self.Kstar_np).sum(axis=1).max())
        self.umax_needed = need
        return float(umax) if umax is not None else 1.25 * need

    def set_umax_for(self, half_width, safety=1.25):
        """Size the control box so that u* never saturates on [-hw, hw]^d.

        sup_{|x|_inf<=hw} |u*(x)|_inf = hw * max_i sum_j |Kstar_ij|.  Sizing from
        the *training* half-width (not just the evaluation one) keeps the
        constrained and unconstrained problems identical on all of D_train, so
        the Riccati solution remains an exact reference there, while the action
        set stays compact as Assumption 3.1 requires.
        """
        self.umax_needed = float(half_width * np.abs(self.Kstar_np).sum(axis=1).max())
        self.umax = safety * self.umax_needed
        return self.umax

    def sample_states(self, n, half_width, generator=None):
        """Uniform on the cube; matches the interface of ControlAffine."""
        u = torch.rand(n, self.d, device=self.device, dtype=self.dtype,
                       generator=generator)
        return (u * 2.0 - 1.0) * half_width

    def saturation_margin(self, half_width):
        """sup |u*|_inf over [-half_width, half_width]^d, divided by umax (<1 is good)."""
        need = float(half_width * np.abs(self.Kstar_np).sum(axis=1).max())
        return need / self.umax

    # -- analytic references ------------------------------------------------
    def V_star(self, x):
        return -(x * (x @ self.P)).sum(-1, keepdim=True) - self.c_t

    def grad_V_star(self, x):
        return -2.0 * (x @ self.P)

    # -- problem data -------------------------------------------------------
    def drift(self, x, u):
        return x @ self.A.T + u @ self.B.T

    def running_reward(self, x, u):
        return -(x * (x @ self.Q)).sum(-1, keepdim=True) \
               - (u * (u @ self.R)).sum(-1, keepdim=True)

    def greedy(self, x, z):
        """a*(x,z) = clip(0.5 R^{-1} B' z, +-umax); x unused (control-affine)."""
        u = 0.5 * (z @ self.B) @ self.Rinv.T
        return u.clamp(-self.umax, self.umax)

    def drift_bound(self, half_width):
        """B_D = sup_{|x|_inf<=hw, |u|_inf<=umax} |Ax+Bu|_2.

        |Ax+Bu|_2 <= ||A||_2 |x|_2 + ||B||_2 |u|_2 <= ||A||_2 hw sqrt(d)
                     + ||B||_2 umax sqrt(m).
        Tighter than a row-sum bound, but still O(sqrt(d)); this growth is the
        reason kappa_d = kappa/sqrt(d) is small at large d.
        """
        nA = float(np.linalg.norm(self.A_np, 2))
        nB = float(np.linalg.norm(self.B_np, 2))
        return nA * half_width * np.sqrt(self.d) + nB * self.umax * np.sqrt(self.m)

    def kappa(self, half_width):
        """kappa and kappa_d from Lemma (exponential interior attenuation).

        kappa solves  0.5*Lambda*kappa^2 + B_D*kappa = lam.  For the small noise
        levels used here Lambda*kappa << B_D, so kappa ~ lam / B_D.
        """
        Bd = self.drift_bound(half_width)
        L = self.Lambda
        k = (-Bd + np.sqrt(Bd ** 2 + 2.0 * L * self.lam)) / L
        return float(k), float(k / np.sqrt(self.d))

    def value_scale_crude(self, half_width):
        """sup|L| / lam.  Overestimates the solution size, often badly."""
        Lq = float(np.abs(np.diag(self.Q_np)).max()) * self.d * half_width ** 2
        Lu = float(np.abs(np.diag(self.R_np)).max()) * self.m * self.umax ** 2
        return (Lq + Lu) / self.lam

    def value_scale(self, half_width, n=1024, horizon=None, dt=0.01, seed=0,
                    policy=None):
        """Size of the solution, estimated by Monte Carlo under a given policy.

        The network output is non-dimensionalized by this number.  Getting it
        right matters: Adam moves parameters by ~lr per step regardless of the
        gradient magnitude, so if the surrogate has to reach an output of O(10)
        from an initialization of O(0.1) it does not get there within the budget
        and collapses to the best constant instead; if the scale overshoots, the
        network has to operate at O(0.01) and the same step size is now too
        coarse.  We measured both failure modes.

        The crude bound sup|L|/lam overestimates the true magnitude by an order
        of magnitude here, so we instead roll the model forward under the
        initial policy and average the discounted running reward.  This uses the
        dynamics and the cost --- both known to a model-based method --- and
        never the reference solution.  It also transfers unchanged to the
        nonlinear benchmarks.
        """
        horizon = horizon or 5.0 / self.lam
        steps = max(1, int(horizon / dt))
        gen = torch.Generator(device=self.device).manual_seed(seed)
        x = (torch.rand(n, self.d, device=self.device, dtype=self.dtype,
                        generator=gen) * 2 - 1) * half_width
        acc = torch.zeros(n, 1, device=self.device, dtype=self.dtype)
        disc = 1.0
        decay = float(np.exp(-self.lam * dt))
        sq = float(np.sqrt(dt))
        with torch.no_grad():
            for _ in range(steps):
                u = (torch.zeros(n, self.m, device=self.device, dtype=self.dtype)
                     if policy is None else policy(x))
                acc = acc + disc * self.running_reward(x, u) * dt
                noise = torch.randn(n, self.d, device=self.device, dtype=self.dtype,
                                    generator=gen)
                x = x + self.drift(x, u) * dt + self.sigma0 * sq * noise
                disc *= decay
        return float(acc.pow(2).mean().sqrt())

    def policy_value_mc(self, x0, policy, horizon=None, dt=0.005, n_paths=8,
                        seed=0, antithetic=True):
        """Monte-Carlo value of a policy: E int_0^T e^{-lam t} L(X_t, pi(X_t)) dt.

        Reward convention, so the result is <= 0 and is a LOWER bound on the
        value function of any problem in which `policy` is admissible.

        Returns (mean, stderr, truncation_bound) per starting point, where the
        truncation bound is the worst-case tail e^{-lam T} sup|L| / lam that the
        finite horizon omits.
        """
        horizon = horizon or 12.0 / self.lam
        steps = max(1, int(horizon / dt))
        gen = torch.Generator(device=self.device).manual_seed(seed)
        m0 = x0.shape[0]
        x = x0.repeat_interleave(n_paths, 0)
        acc = torch.zeros(x.shape[0], 1, device=self.device, dtype=self.dtype)
        disc, decay, sq = 1.0, float(np.exp(-self.lam * dt)), float(np.sqrt(dt))
        with torch.no_grad():
            for _ in range(steps):
                u = policy(x)
                acc = acc + disc * self.running_reward(x, u) * dt
                z = torch.randn(x.shape, device=self.device, dtype=self.dtype,
                                generator=gen)
                if antithetic:
                    z[1::2] = -z[0::2][:z[1::2].shape[0]]
                x = x + self.drift(x, u) * dt + self.sigma0 * sq * z
                disc *= decay
        per = acc.view(m0, n_paths)
        mean = per.mean(1)
        se = per.std(1) / np.sqrt(n_paths)
        # tail bound: |L| <= sup over the reachable set; use the running cost at
        # the paths' final states as a proxy scale
        tail = float(np.exp(-self.lam * horizon)) * float(
            self.running_reward(x, policy(x)).abs().max()) / self.lam
        return mean, se, tail

    def clipped_optimal_policy(self):
        """pi(x) = clip(-K* x, +-umax): admissible for the compact-action problem."""
        return lambda x: (-(x @ self.Kstar.T)).clamp(-self.umax, self.umax)

    def reference_bracket(self, half_width, n_points=2048, **kw):
        """Bound the error of using V* as a reference for the COMPACT-action problem.

        With A = [-umax, umax]^m compact and A' = R^m,
            V^pi  <=  V_A  <=  V_{A'} = V*,
        the first because pi is admissible for the constrained problem, the
        second because a larger action set can only increase the supremum.
        Hence  0 <= V* - V_A <= V* - V^pi,  and the right-hand side is
        computable by Monte Carlo in any dimension -- unlike a grid solve, which
        is limited to d <= 3.

        Returns the sup and mean of that gap over [-half_width, half_width]^d,
        both absolutely and relative to |V*|.
        """
        x0 = (torch.rand(n_points, self.d, device=self.device, dtype=self.dtype)
              * 2 - 1) * half_width
        vpi, se, tail = self.policy_value_mc(x0, self.clipped_optimal_policy(), **kw)
        with torch.no_grad():
            vstar = self.V_star(x0).squeeze(-1)
        gap = vstar - vpi                       # >= 0 up to MC error
        # Standard error of the MEAN gap over starting points.  Reporting only
        # the per-point standard error is misleading: with few paths per point
        # the individual estimates are pure noise -- we measured a negative gap
        # at 48% of points, which is impossible -- while their average can still
        # be accurate.  The mean is the quantity the bound needs.
        n = gap.numel()
        se_mean = float(gap.std() / np.sqrt(n))
        scale = float(vstar.abs().mean())
        return {"gap_mean": float(gap.mean()), "gap_se": se_mean,
                "rel_mean": float(gap.mean()) / scale,
                "rel_se": se_mean / scale,
                "gap_sup": float(gap.max()),
                "mc_stderr_perpoint": float(se.mean()), "trunc_bound": tail,
                "Vstar_absmean": scale, "n_points": int(n),
                "gap_negative_frac": float((gap < 0).float().mean())}

    def kappa_diffusive(self):
        """Rate of the slowest homogeneous mode when the drift does not assist.

        A homogeneous solution w = exp(k.x) of
            lam w - 0.5 tr(SS' D^2 w) - b.grad w = 0
        satisfies  lam = 0.5 |sigma' k|^2 + b.k.  Lemma 6.10 bounds the rate by
        taking the worst case over drift directions, giving kappa ~ lam / B_D
        when advection dominates.  That worst case needs a drift that carries
        boundary information *inward*.  Here b(x) = Ax with A Hurwitz points
        toward the origin everywhere, so no such direction exists and the
        effective rate is the diffusive one,

            kappa_diff = sqrt(2 lam / sigma_0^2),

        i.e. a boundary layer of width sigma_0 / sqrt(2 lam).  This is the
        quantity that actually governs what a buffer sweep can resolve.
        """
        return float(np.sqrt(2.0 * self.lam / (self.sigma0 ** 2)))

    def constants(self, train_half_width, eval_half_width):
        """All theory-side constants, for logging next to the measured ones."""
        kap, kapd = self.kappa(train_half_width)
        kdiff = self.kappa_diffusive()
        return {
            "kappa_diffusive": kdiff,
            "layer_width_diffusive": 1.0 / kdiff,
            "d": self.d, "lam": self.lam, "sigma0": self.sigma0,
            "Lambda": self.Lambda, "umax": self.umax,
            "A_norm2": float(np.linalg.norm(self.A_np, 2)),
            "B_norm2": float(np.linalg.norm(self.B_np, 2)),
            "B_D": self.drift_bound(train_half_width),
            "kappa": kap, "kappa_d": kapd,
            "attenuation_length": float("inf") if kapd <= 0 else 1.0 / kapd,
            "theta_D": self.theta(),
            "sat_margin_eval": self.saturation_margin(eval_half_width),
            "sat_margin_train": self.saturation_margin(train_half_width),
            "P_norm": float(np.linalg.norm(self.P_np, 2)),
            "c": self.c,
        }

    def theta(self):
        """theta_D = B_a / mu_a  with B_a=||B||_2, mu_a=2*lambda_min(R)  (L_ab=0)."""
        Ba = float(np.linalg.norm(self.B_np, 2))
        mu = 2.0 * float(np.linalg.eigvalsh(self.R_np).min())
        return Ba / mu

    # -- ideal (Kleinman) policy iteration ----------------------------------
    def evaluate_linear_policy(self, K):
        """Exact fixed-policy evaluation for u = -Kx.  Returns (P_K, c_K)."""
        M = self.A_np - self.B_np @ K - 0.5 * self.lam * np.eye(self.d)
        S = self.Q_np + K.T @ self.R_np @ K
        P_K = solve_continuous_lyapunov(M.T, -S)
        P_K = 0.5 * (P_K + P_K.T)
        c_K = float((self.sigma0 ** 2) * np.trace(P_K) / self.lam)
        return P_K, c_K

    def ideal_pi(self, n_iter, K0=None):
        """Exact ideal Howard PI sequence. Returns list of (P_n, c_n, K_n)."""
        K = np.zeros((self.m, self.d)) if K0 is None else np.array(K0, float)
        out = []
        for _ in range(n_iter):
            P_K, c_K = self.evaluate_linear_policy(K)
            out.append((P_K, c_K, K.copy()))
            K = np.linalg.solve(self.R_np, self.B_np.T @ P_K)   # greedy update
        return out

    def ideal_pi_torch(self, n_iter, K0=None):
        """Same, as torch tensors, for computing v_n and grad v_n on samples."""
        seq = self.ideal_pi(n_iter, K0)
        kw = dict(device=self.device, dtype=self.dtype)
        return [(torch.as_tensor(P, **kw), torch.as_tensor(c, **kw)) for P, c, _ in seq]

    @staticmethod
    def quad_value(x, P, c):
        return -(x * (x @ P)).sum(-1, keepdim=True) - c

    @staticmethod
    def quad_grad(x, P):
        return -2.0 * (x @ P)
