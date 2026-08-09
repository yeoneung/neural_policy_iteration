"""Physics-informed policy iteration (Algorithm 1) and a direct-HJB baseline.

Two solvers share the same network, sampler, and residual machinery:

  * ``mode="pi"``     -- PINN-PI.  The policy is frozen at the start of each
    outer iteration (pointwise greedy w.r.t. the gradient of the frozen
    surrogate) and the *linear* fixed-policy residual is minimized.  Because the
    policy is constant during the inner loop, the drift and running-reward
    contributions are precomputed once per collocation resample.
  * ``mode="direct"`` -- Deep-Galerkin-style minimization of the *nonlinear* HJB
    residual, with the supremum evaluated at the current surrogate's gradient.
    Same network, sampler, and total optimization budget.

No boundary condition is imposed by default.  ``bc="exact"`` / ``bc="zero"`` add
a Dirichlet penalty on the training-box boundary and exist only for the ablation
of Section 7.2.

Training uses the Hutchinson Laplacian (cost independent of d); every *reported*
residual is recomputed exactly.
"""

import copy
import math
import time

import torch

from .diffops import make_grad_lap
from .metrics import sample_box


def draw(problem, n, half_width, generator=None):
    """Collocation sample. Problems with anisotropic state scales (the physical
    benchmarks) provide their own sampler; the LQR testbed uses a cube."""
    fn = getattr(problem, "sample_states", None)
    if fn is not None:
        sc = getattr(problem, "train_scale", None)
        return fn(n, half_width, generator, scale=sc) if sc is not None             else fn(n, half_width, generator)
    return sample_box(n, problem.d, half_width, problem.device, problem.dtype)


def sample_box_boundary(n, d, half_width, device, dtype=torch.float32):
    """Uniform over the faces of the cube [-hw, hw]^d."""
    x = sample_box(n, d, half_width, device, dtype)
    face = torch.randint(0, d, (n,), device=device)
    sign = torch.randint(0, 2, (n,), device=device, dtype=dtype) * 2 - 1
    x[torch.arange(n, device=device), face] = sign * half_width
    return x


class PINNPI:
    def __init__(self, problem, model, train_half_width, eval_half_width,
                 mode="pi", lap_mode="auto", n_probe=8, lap_chunk=None,
                 n_colloc=4096, inner_steps=400, outer_iters=15,
                 lr=1e-3, lr_schedule="cosine", resample_every=25,
                 residual_target=None, check_every=200,
                 bc="none", bc_weight=1.0, n_bc=512, anchor="none", anchor_weight=1.0,
                 anchor_n=256, anchor_paths=16, ltr_growth=0.0,
                 ema_schedule="const",
                 policy="greedy", grad_clip=None, seed=0, verbose=True):
        self.p = problem
        self.model = model
        self.Ltr = float(train_half_width)
        self.Lev = float(eval_half_width)
        self.mode = mode
        self.n_colloc = n_colloc
        self.inner_steps = inner_steps
        self.outer_iters = outer_iters
        self.lr = lr
        self.lr_schedule = lr_schedule
        self.resample_every = resample_every
        self.residual_target = residual_target
        self.check_every = check_every
        self.bc = bc
        self.bc_weight = bc_weight
        self.n_bc = n_bc
        self.anchor = anchor
        self.anchor_weight = anchor_weight
        self.anchor_n = anchor_n
        self.anchor_paths = anchor_paths
        self._anchor_x = None
        self._anchor_v = None
        # Linear growth of the training half-width with the outer iteration,
        # Ltr_n = Ltr + ltr_growth * n.  This is the buffer schedule the
        # closed estimate of Theorem 5.x prescribes (buffer linear in the
        # number of policy-iteration steps); ltr_growth = 0 is the fixed box
        # used everywhere else.
        self.ltr_growth = float(ltr_growth)
        self._Ltr0 = self.Ltr
        # "const": policy_ema as given.  "invn": Cesaro averaging, the k-th
        # freeze averages with weight 1/k, so the frozen surrogate is the
        # running mean of all surrogates seen so far and the policy update is
        # damped at the Robbins-Monro rate.
        self.ema_schedule = ema_schedule
        self._freeze_count = 0
        # Rollout-monitored acceptance (accept="rollout"): after each freeze,
        # the candidate policy's return is estimated by model rollout and the
        # freeze is reverted if it falls below the best accepted return by more
        # than accept_tol.  This is modified policy iteration with a monotone
        # acceptance step: a rejected update keeps the previous policy, whose
        # evaluation the inner loop then simply continues to refine.  Uses the
        # same model-only rollouts as the stopping rule of Section 7.6, but
        # online, so the iteration cannot leave a good policy.
        self.accept = "none"
        self.accept_tol = 0.0
        self.accept_n0 = 128
        self.accept_paths = 8
        self._acc_state = None
        self._acc_ret = None
        self.policy = policy
        self.grad_clip = grad_clip
        self.verbose = verbose

        self.op_train = make_grad_lap(model, lap_mode, lap_chunk, n_probe, d=problem.d)
        self.op_exact = make_grad_lap(model, "exact")
        self.frozen = None
        self.K_fit = None                      # only for policy="linear_refit"
        # Initial policy for the first evaluation equation.  None means u = 0.
        # A callable x -> u lets the iteration start from any admissible
        # model-derived feedback (e.g. the LQR of a linearization), which is
        # the classical warm start for Howard/Kleinman iteration and uses no
        # reference solution.
        self.init_policy = None
        # damping factor for the policy update; 1.0 = plain Howard
        self.policy_ema = 1.0
        torch.manual_seed(seed)

    # -- policy ------------------------------------------------------------
    def _freeze(self):
        """Snapshot the surrogate that defines the next policy.

        With policy_ema = 1 this is the plain Howard update.  With
        policy_ema = a < 1 the snapshot is an exponential average of the
        surrogates seen so far, which damps the policy update: the greedy map
        is only Lipschitz with constant theta_D, so a full update can overshoot
        and the iteration can cycle rather than contract.  The average uses no
        information the plain update does not.
        """
        new = copy.deepcopy(self.model).eval()
        for q in new.parameters():
            q.requires_grad_(False)
        self._freeze_count += 1
        if getattr(self, "ema_schedule", "const") == "invn":
            a = 1.0 / self._freeze_count
        else:
            a = float(getattr(self, "policy_ema", 1.0))
        if self.frozen is not None and a < 1.0:
            with torch.no_grad():
                for pn, po in zip(new.parameters(), self.frozen.parameters()):
                    pn.mul_(a).add_(po, alpha=1.0 - a)
                for bn, bo in zip(new.buffers(), self.frozen.buffers()):
                    if bn.dtype.is_floating_point:
                        bn.mul_(a).add_(bo, alpha=1.0 - a)
        self.frozen = new

    def _frozen_grad(self, x):
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            v = self.frozen(xr)
            g = torch.autograd.grad(v, xr, torch.ones_like(v))[0]
        return g.detach()

    def _policy_at(self, x):
        """u = a*(x, grad of the frozen surrogate); u = 0 at the first iteration."""
        if self.policy == "optimal":
            # Freeze the analytically optimal feedback.  The fixed-policy
            # evaluation equation then has the *exact* solution V*, so the only
            # remaining error sources are the residual and whatever boundary
            # data is imposed -- which is what the attenuation probe needs.
            return (-(x @ self.p.Kstar.T)).clamp(-self.p.umax, self.p.umax)
        if self.frozen is None:
            if self.init_policy is not None:
                return self.init_policy(x)
            return torch.zeros(x.shape[0], self.p.m, device=x.device, dtype=x.dtype)
        if self.policy == "linear_refit":                     # ABLATION ONLY
            if self.K_fit is None:
                return torch.zeros(x.shape[0], self.p.m, device=x.device, dtype=x.dtype)
            return (-(x @ self.K_fit.T)).clamp(-self.p.umax, self.p.umax)
        return self.p.greedy(x, self._frozen_grad(x))

    def _refit_K(self, x):
        """ABLATION ONLY: least-squares projection of the greedy policy onto u = -Kx."""
        u = self.p.greedy(x, self._frozen_grad(x))
        XtX = x.T @ x + 1e-6 * torch.eye(self.p.d, device=x.device, dtype=x.dtype)
        self.K_fit = torch.linalg.solve(XtX, -(x.T @ u)).T

    # -- residuals ---------------------------------------------------------
    def _cache(self, x):
        """Policy-dependent terms; constant over the inner loop."""
        u = self._policy_at(x)
        return {"x": x, "drift": self.p.drift(x, u), "L": self.p.running_reward(x, u)}

    def residual_pi(self, cache, op=None):
        v, g, lap = (op or self.op_train)(cache["x"])
        return (self.p.lam * v
                - 0.5 * self.p.sigma2 * lap
                - (cache["drift"] * g).sum(-1, keepdim=True)
                - cache["L"])

    def residual_direct(self, x, op=None):
        v, g, lap = (op or self.op_train)(x)
        u = self.p.greedy(x, g)
        ham = (self.p.drift(x, u) * g).sum(-1, keepdim=True) + self.p.running_reward(x, u)
        return self.p.lam * v - 0.5 * self.p.sigma2 * lap - ham

    def residual_exact(self, x):
        """Exact pointwise residual under the current policy; used for all metrics."""
        if self.mode == "direct":
            return self.residual_direct(x, op=self.op_exact)
        return self.residual_pi(self._cache(x), op=self.op_exact)

    # -- anchor to the analytic constant (ABLATION ONLY) --------------------
    def _anchor_loss(self):
        """Penalize v(0) - V*(0).

        This reproduces the anchor used by the earlier implementation, which
        pinned the surrogate to c = tr(sigma sigma' P)/lambda -- a quantity read
        off the analytic Riccati solution.  It therefore leaks the reference
        into the training objective, and results obtained with it cannot be
        presented as recovering the analytic solution.  Provided only so that
        Section 7.5 can quantify how much it was worth.
        """
        if self.anchor == "none":
            return None
        if self.anchor == "rollout":
            if self._anchor_x is None:
                return None
            return ((self.model(self._anchor_x) - self._anchor_v) ** 2).mean()
        x0 = torch.zeros(1, self.p.d, device=self.p.device, dtype=self.p.dtype)
        return ((self.model(x0) - self.p.V_star(x0)) ** 2).mean()

    def _frozen_return(self, seed=0):
        """Model-rollout estimate of the return of the frozen policy."""
        gen = torch.Generator(device=self.p.device).manual_seed(4243 + seed)
        x0 = draw(self.p, self.accept_n0, self.Lev, generator=gen)
        # box_half_width follows the closed-loop evaluation convention (clip at
        # 3 x Lev): the rollout must not probe the policy far outside the box
        # the surrogate was ever trained on, or the estimate measures
        # extrapolation garbage rather than the policy.
        mean, _ = self.p.policy_value_mc(
            x0, lambda z: self._policy_at(z), n_paths=self.accept_paths,
            seed=4243, box_half_width=self.Lev)
        return float(mean.mean())

    def _refresh_anchor(self, n):
        """Rollout-anchored policy evaluation (anchor="rollout").

        The inner loop minimizes the fixed-policy residual with no boundary
        data, so the surrogate is determined only up to whatever the missing
        boundary information leaves free -- in practice an additive component
        that the greedy map ignores but that contaminates the gradient near
        the boundary and, through the policy update, the next iterate.  This
        pins the surrogate at interior points to a Monte-Carlo estimate of the
        *frozen policy's own value*, the exact solution v^{a_n} of the equation
        being minimized.  Uses model rollouts only: no reference solution, no
        grid, nothing the estimate of Section 5 does not already assume.
        Targets are recomputed once per outer iteration (the policy is frozen
        during the inner loop, so they are constants of the inner problem).
        """
        gen = torch.Generator(device=self.p.device).manual_seed(7919 * n + 13)
        x = draw(self.p, self.anchor_n, self.Lev, generator=gen)
        mean, _ = self.p.policy_value_mc(
            x, lambda z: self._policy_at(z), n_paths=self.anchor_paths,
            seed=1000 * n + 7, box_half_width=self.Lev)
        self._anchor_x = x.detach()
        self._anchor_v = mean.detach().unsqueeze(-1)

    # -- boundary penalty (ablation only) ----------------------------------
    def _bc_loss(self):
        if self.bc == "none":
            return None
        xb = sample_box_boundary(self.n_bc, self.p.d, self.Ltr, self.p.device, self.p.dtype)
        pred = self.model(xb)
        target = self.p.V_star(xb) if self.bc == "exact" else torch.zeros_like(pred)
        return ((pred - target) ** 2).mean()

    # -- measurement -------------------------------------------------------
    def sup_residual(self, n=32_768, chunk=8192, exact=True, hjb=False):
        """Sup-norm residual over the training domain.

        With hjb=False this is the residual of whatever equation the run is
        actually minimizing: the full HJB equation in direct mode, the
        fixed-policy evaluation equation in PI mode.  Those are different
        quantities -- they agree only once the policy iteration has converged,
        because only then is the frozen policy greedy for the surrogate -- so
        they must not be tabulated against each other.  Pass hjb=True for the
        HJB residual in both modes, which is the comparable one and the one the
        estimate of Theorem 5.x is stated in terms of.
        """
        m = 0.0
        left = n
        while left > 0:
            b = min(chunk, left)
            x = draw(self.p, b, self.Ltr)
            if hjb:
                r = self.residual_direct(x, op=self.op_exact if exact else None)
            else:
                r = self.residual_exact(x) if exact else (
                    self.residual_direct(x) if self.mode == "direct"
                    else self.residual_pi(self._cache(x)))
            m = max(m, float(r.detach().abs().max()))
            left -= b
        return m

    def lp_residual(self, n=32_768, p_exp=None, chunk=8192, exact=True, hjb=False):
        """Fresh-sample estimate of the L^p residual norm on the training box,

            p_hat = |D_train|^{1/p} ( (1/n) sum_j |r(X_j)|^p )^{1/p},
            X_j ~ Unif([-Ltr, Ltr]^d),

        the theorem-aligned statistic of the finite-p residual assumption.
        p defaults to d + 1, the smallest integer exponent with p > d.
        Accumulated in log space: |r|^p overflows float64 already at d ~ 50.
        The residual selection (exact / hjb) mirrors sup_residual.
        """
        p_exp = float(p_exp if p_exp is not None else self.p.d + 1)
        lse = []
        left = n
        while left > 0:
            b = min(chunk, left)
            x = draw(self.p, b, self.Ltr)
            if hjb:
                r = self.residual_direct(x, op=self.op_exact if exact else None)
            else:
                r = self.residual_exact(x) if exact else (
                    self.residual_direct(x) if self.mode == "direct"
                    else self.residual_pi(self._cache(x)))
            a = r.detach().abs().double().clamp_min(1e-300).log().mul(p_exp)
            lse.append(float(torch.logsumexp(a.flatten(), 0)))
            left -= b
        log_mean = float(torch.logsumexp(
            torch.tensor(lse, dtype=torch.float64), 0)) - math.log(n)
        log_vol = self.p.d * math.log(2.0 * self.Ltr)
        return math.exp((log_vol + log_mean) / p_exp)

    # -- training ----------------------------------------------------------
    def _inner_loop(self, opt, sched, steps):
        cache = None
        x = None
        w = None
        last = {}
        for step in range(steps):
            if step % self.resample_every == 0:
                x = draw(self.p, self.n_colloc, self.Ltr)
                if self.mode == "pi":
                    cache = self._cache(x)
                # Optional pointwise residual weight (set via self.weight_fn).
                # On problems whose running cost spans orders of magnitude the
                # plain MSE is dominated by the large-cost region and the
                # small-cost region -- where trajectories terminate -- is fit
                # worst; a 1/(1+cost)-type weight equalizes the scales.
                w = (self.weight_fn(x).detach()
                     if getattr(self, "weight_fn", None) is not None else None)
            r = (self.residual_direct(x) if self.mode == "direct"
                 else self.residual_pi(cache))
            loss = ((r * w) ** 2).mean() if w is not None else (r ** 2).mean()
            total = loss
            bc = self._bc_loss()
            if bc is not None:
                total = total + self.bc_weight * bc
            anc = self._anchor_loss()
            if anc is not None:
                total = total + self.anchor_weight * anc

            opt.zero_grad(set_to_none=True)
            total.backward()
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            opt.step()
            if sched is not None:
                sched.step()

            last = {"mse": float(loss)}
            if bc is not None:
                last["bc"] = float(bc)
            if anc is not None:
                last["anchor"] = float(anc)
            if self.residual_target is not None and (step + 1) % self.check_every == 0:
                if self.sup_residual(8192) <= self.residual_target:
                    last["early_stop_step"] = step + 1
                    break
        return last

    def run(self, callback=None):
        """Run the outer loop.  ``callback(n, solver)`` may return extra log fields."""
        hist = []
        t0 = time.time()
        # Both modes take outer_iters * inner_steps optimizer steps in total.  The
        # direct baseline has no policy to freeze, but it is still run in the same
        # outer/inner nesting so that it is evaluated at the same points and the
        # two learning curves can be compared against wall-clock.
        n_outer, steps = self.outer_iters, self.inner_steps

        # One optimizer and one schedule for the whole run.  Re-creating Adam at
        # every outer iteration discards the moment estimates and restarts the
        # cosine schedule at the peak learning rate, which kicks the surrogate
        # out of the solution it had just converged to -- the policy changes only
        # slightly between late iterations, so warm-starting is the natural
        # choice and converges substantially further.
        # NB: fused=True raises "params, grads, exp_avgs ... same dtype" here
        # (torch 2.4.1 / Windows); foreach is the fast path that works.
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, foreach=True)
        sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * n_outer)
                 if self.lr_schedule == "cosine" else None)

        for n in range(n_outer):
            t_it = time.time()
            if self.ltr_growth:
                self.Ltr = self._Ltr0 + self.ltr_growth * n
            if self.anchor == "rollout":
                self._refresh_anchor(n)
            last = self._inner_loop(opt, sched, steps)

            rec = {"iter": n + 1,
                   "train_time_s": time.time() - t_it,
                   "total_time_s": time.time() - t0,
                   **last}
            if callback is not None:
                rec.update(callback(n + 1, self) or {})
            hist.append(rec)

            if self.mode == "pi":
                self._freeze()
                if self.accept == "rollout":
                    if self._acc_ret is None:
                        # baseline: the initial policy's return, so that even
                        # the first update has to earn its acceptance
                        keep, self.frozen = self.frozen, None
                        self._acc_ret = self._frozen_return()
                        self.frozen = keep
                    cand = self._frozen_return()
                    rec["cand_ret"] = cand
                    if cand < self._acc_ret - self.accept_tol:
                        rec["accepted"] = False
                        if self._acc_state is None:
                            self.frozen = None   # fall back to the init policy
                        else:
                            self.frozen.load_state_dict(self._acc_state)
                    else:
                        rec["accepted"] = True
                        self._acc_ret = cand
                        self._acc_state = {k: v.detach().clone() for k, v in
                                           self.frozen.state_dict().items()}
                    rec["acc_ret"] = self._acc_ret
                if self.policy == "linear_refit":
                    self._refit_K(draw(self.p, 8192, self.Ltr))

            if self.verbose:
                msg = " ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}"
                               for k, v in rec.items() if v is not None)
                print(f"[{self.mode}] {msg}", flush=True)

        if self.mode == "pi" and self.accept == "rollout" and self._acc_state:
            # The deliverable is the last accepted surrogate, not the raw final
            # model: its greedy policy is the one the acceptance monitor vetted.
            self.model.load_state_dict(self._acc_state)
        return hist


def setup_backend(deterministic=False, tf32=False):
    """Backend configuration.

    TF32 is OFF by default.  It carries a 10-bit mantissa, i.e. a relative
    precision of ~1e-3, and with it enabled the residual of the *analytic*
    solution measures 2e-4 relative -- which would put a floor on every error we
    report well above the accuracies of interest.  The networks here are small
    enough that matmul throughput is not the bottleneck (the Laplacian is), so
    disabling TF32 costs little.  Pass tf32=True only for throughput
    experiments where reported accuracy does not matter.
    """
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cudnn.benchmark = not deterministic
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
