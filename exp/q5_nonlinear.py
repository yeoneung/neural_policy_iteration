"""Q5 -- nonlinear benchmarks, where the compact action set actually binds.

The LQR testbed of Sections 7.2-7.5 is chosen so that everything is checkable: a
closed-form value function, a linear greedy map, and a control box sized to be
inactive.  That last choice is what makes the Riccati solution a valid
reference, and it also means the compact-action machinery of Section 3 -- the
measurable greedy selector, theta_D, concavity dominance -- never does any work
there.  On the pendulum the torque limit binds at 98% of the domain.

Two benchmarks:

  pendulum (d = 2).  A grid solution of the HJB equation is available
    (exp/e0_pendulum_ref.py), validated to about 0.6% against a Monte-Carlo
    evaluation of the feedback it produces, so the *value* error of the
    surrogate can be measured and not just its closed-loop behaviour.

  quad2d (d = 6).  No reference.  We report the achieved sup-norm residual and
    the closed-loop return, the latter against two calibration points -- doing
    nothing, and (for the pendulum) the grid-optimal feedback -- so that the
    number means something on its own.

Both are run for PINN-PI and for direct nonlinear-HJB minimization, at matched
budget, which is the Section 7.4 comparison in a setting where the Hamiltonian
is genuinely nonlinear rather than a quadratic with a closed-form maximizer.

Usage:
    python exp/q5_nonlinear.py --env pendulum --seeds 0 1 2
    python exp/q5_nonlinear.py --env quad2d --seeds 0 1 2 --modes pi
"""

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from pinnpi import MLP, PINNPI, setup_backend
from pinnpi.problems import Pendulum, Quad2D

_spec = importlib.util.spec_from_file_location(
    "pref", os.path.join(_HERE, "e0_pendulum_ref.py"))
pref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pref)

RESULTS = os.path.join(os.path.dirname(_HERE), "results")


def make_problem(name, args, device):
    if name == "pendulum":
        return Pendulum(lam=args.lam, sigma0=args.sigma0, device=device)
    if name == "quad2d":
        return Quad2D(lam=args.lam, sigma0=args.sigma0, device=device)
    raise ValueError(name)


def surrogate_policy(problem, net):
    """u(x) = a*(x, grad v~(x)); the greedy map of the trained surrogate."""
    def pi(x):
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            v = net(xr)
            g = torch.autograd.grad(v, xr, torch.ones_like(v))[0]
        return problem.greedy(x, g.detach())
    return pi


def lqr_policy(problem):
    """Clipped linearized-LQR feedback (quad2d only); see Quad2D.linearized_lqr."""
    K, _ = problem.linearized_lqr()
    umax = torch.as_tensor(problem.umax, device=problem.device,
                           dtype=problem.dtype)
    return lambda x: (-(x @ K.T)).clamp(-umax, umax)


def zero_policy(problem):
    return lambda x: torch.zeros(x.shape[0], problem.m, device=x.device,
                                 dtype=x.dtype)


def grid_policy(problem, grid):
    """Feedback read off the grid solution (pendulum only)."""
    TH, WW, U = grid["TH"], grid["WW"], grid["U"]

    def pi(x):
        pts = x.detach().cpu().numpy()
        u = pref.interp(TH, WW, U, pts)
        return torch.as_tensor(u, device=x.device, dtype=x.dtype).unsqueeze(-1)
    return pi


def value_error_vs_grid(problem, net, grid, half_width, n=100_000, seed=0):
    """L^inf and relative L2 error of the surrogate against the grid solution."""
    gen = torch.Generator(device=problem.device).manual_seed(seed)
    x = problem.sample_states(n, half_width, generator=gen)
    with torch.no_grad():
        v = net(x).squeeze(-1).cpu().numpy()
    vg = pref.interp(grid["TH"], grid["WW"], grid["V"], x.cpu().numpy())
    e = v - vg
    return {"linf": float(np.max(np.abs(e))),
            "rel_l2": float(np.linalg.norm(e) / np.linalg.norm(vg)),
            "mean_abs": float(np.mean(np.abs(e)))}


def closed_loop(problem, policy, half_width, n0=256, n_paths=16, seed=0,
                net=None):
    gen = torch.Generator(device=problem.device).manual_seed(seed)
    x0 = problem.sample_states(n0, half_width, generator=gen)
    mean, se = problem.policy_value_mc(x0, policy, n_paths=n_paths, seed=seed,
                                       box_half_width=half_width)
    out = {"return": float(mean.mean()),
           "stderr": float((se ** 2).mean().sqrt() / np.sqrt(n0))}
    if net is not None:
        # Reference-free consistency check, available at any dimension: the
        # surrogate claims to solve the evaluation equation of its own greedy
        # policy, whose value can be estimated pointwise by rollout.  This
        # compares v~(x0) to that estimate; it needs no analytic solution and
        # no grid.
        with torch.no_grad():
            v0 = net(x0).squeeze(-1)
        m = mean.to(v0.device, v0.dtype)
        num = float(torch.linalg.norm(v0 - m))
        den = float(torch.linalg.norm(m)) or 1.0
        out["selfcheck_rel_l2"] = num / den
        out["selfcheck_mean_abs"] = float((v0 - m).abs().mean())
        out["selfcheck_mc_floor"] = float(se.mean())   # MC noise per point
    return out


class PeriodicPendulumNet(torch.nn.Module):
    """[theta, theta_dot] -> [sin theta, cos theta, theta_dot/s] -> MLP.

    Makes the surrogate periodic in the angle, removing the architectural
    boundary at theta = +-pi; used only for the attribution check of the
    buffer decomposition in Section 7.6.
    """

    def __init__(self, hidden, depth, w_scale, output_scale):
        super().__init__()
        self.mlp = MLP(3, hidden=hidden, depth=depth, input_scale=1.0,
                       output_scale=output_scale)
        self.register_buffer("w_scale", torch.tensor(float(w_scale)))

    def forward(self, x):
        th, w = x[..., :1], x[..., 1:]
        z = torch.cat([torch.sin(th), torch.cos(th), w / self.w_scale], -1)
        return self.mlp(z)


def swingup(problem, policy, n=128, T=8.0, dt=0.005, seed=0):
    """Swing-up test from the hanging state (theta = pi, theta_dot = 0).

    The torque bound (2.0) is far below the gravity torque scale (15), so
    reaching the upright band requires energy pumping -- success cannot be
    faked by a locally reasonable policy.  A path succeeds if, over the final
    second, it stays in the band |wrap(theta)| < 0.3, |theta_dot| < 1 at 90%
    of steps.  The angle fed to the policy is wrapped to (-pi, pi]: the
    physical state is periodic even though the surrogate is not.
    """
    dev, dt32 = problem.device, problem.dtype
    gen = torch.Generator(device=dev).manual_seed(10_000 + seed)
    th = np.pi + 0.05 * torch.randn(n, device=dev, dtype=dt32, generator=gen)
    x = torch.stack([th, torch.zeros_like(th)], 1)
    steps, window = int(T / dt), int(1.0 / dt)
    in_band = torch.zeros(n, window, device=dev, dtype=dt32)
    sq = np.sqrt(dt)
    for t in range(steps):
        xw = x.clone()
        xw[:, 0] = torch.atan2(torch.sin(x[:, 0]), torch.cos(x[:, 0]))
        with torch.no_grad():
            pass
        u = policy(xw)
        x = x + problem.drift(xw, u) * dt + problem.sigma0 * sq * torch.randn(
            x.shape, device=dev, dtype=dt32, generator=gen)
        band = ((xw[:, 0].abs() < 0.3) & (x[:, 1].abs() < 1.0)).to(dt32)
        in_band[:, t % window] = band
    frac = in_band.mean(1)
    return {"success_rate": float((frac > 0.9).to(dt32).mean()),
            "band_frac_final": float(frac.mean())}


def run_one(args, env, seed, mode, grid=None):
    device = args.device
    p = make_problem(env, args, device)
    if args.train_scale:
        p.train_scale = list(args.train_scale)
    torch.manual_seed(1000 * seed + 17)
    if args.periodic:
        if env != "pendulum":
            raise ValueError("--periodic is only defined for the pendulum")
        ts = args.train_scale[1] if args.train_scale else 1.0
        net = PeriodicPendulumNet(args.hidden, args.depth,
                                  w_scale=float(p.state_scale[1]) * args.Ltr * ts,
                                  output_scale=p.value_scale(args.Ltr)).to(device)
    else:
        # Input normalization.  "scalar" is the default used everywhere else in
        # the paper; "coord" divides each coordinate by its own box scale, and
        # "curv" additionally by the square root of the value function's
        # curvature in that direction.  The last one reads the reference and is
        # therefore a diagnostic upper bound, never a reported configuration:
        # it exists only to test whether the anisotropy of V is what limits the
        # quadrotor, where the curvature spans a factor of 216 across
        # directions and the coordinate that dominates the loss is not one the
        # greedy map reads.
        if args.in_scale == "scalar":
            isc = float(p.state_scale.max())
        elif args.in_scale == "coord":
            isc = p.state_scale.detach().cpu().tolist()
        elif args.in_scale == "curv":
            if env != "quad2d":
                raise ValueError("--in-scale curv is only wired for quad2d")
            _, P = p.linearized_lqr()
            w = torch.sqrt(torch.diagonal(P))
            w = w / w.mean()
            isc = (p.state_scale / w).detach().cpu().tolist()
        else:
            raise ValueError(args.in_scale)
        net = MLP(p.d, hidden=args.hidden, depth=args.depth,
                  input_scale=isc,
                  output_scale=p.value_scale(args.Ltr)).to(device)

    solver = PINNPI(p, net, train_half_width=args.Ltr, eval_half_width=args.Lev,
                    mode=mode, lap_mode="auto", n_probe=args.n_probe,
                    n_colloc=args.n_colloc, inner_steps=args.inner_steps,
                    outer_iters=args.outer_iters, lr=args.lr,
                    resample_every=args.resample_every, seed=seed,
                    anchor=(args.anchor if mode == "pi" else "none"),
                    anchor_weight=args.anchor_weight, anchor_n=args.anchor_n,
                    anchor_paths=args.anchor_paths, ltr_growth=args.ltr_growth,
                    ema_schedule=args.ema_schedule,
                    verbose=args.verbose)
    solver.policy_ema = args.policy_ema
    solver.accept = args.accept if mode == "pi" else "none"
    solver.accept_tol = args.accept_tol
    if args.init == "lqr":
        if env != "quad2d":
            raise ValueError("--init lqr is only defined for quad2d")
        solver.init_policy = lqr_policy(p)

    cb = None
    if args.bank and mode == "pi":
        # seed the bank from the initial policy before the first solve
        p.refresh_bank(lambda z: (solver._policy_at(z) if solver.frozen
                                  is not None else
                                  (solver.init_policy(z) if solver.init_policy
                                   else torch.zeros(z.shape[0], p.m,
                                                    device=p.device,
                                                    dtype=p.dtype))),
                       args.Ltr, seed=seed)

    if args.track_iters and mode == "pi":
        # Closed-loop return after every policy update.  This is the curve the
        # contraction condition of Proposition prop:closed_recursion is about:
        # where gamma > 1 effectively, the iteration can leave a good policy.
        # Uses only model rollouts -- no reference solution.
        ref_pol = (grid_policy(p, grid) if env == "pendulum" and grid is not None
                   else lqr_policy(p) if env == "quad2d" else None)
        base_zero = closed_loop(p, zero_policy(p), args.Lev, n0=128, n_paths=8,
                                seed=seed)["return"]
        base_ref = (closed_loop(p, ref_pol, args.Lev, n0=128, n_paths=8,
                                seed=seed)["return"]
                    if ref_pol is not None else None)

        best = {"ret": -float("inf"), "state": None, "iter": None}
        # With many small updates, evaluating every iteration would dominate
        # the run; ~12 evaluations across the run keeps the curve readable.
        cadence = max(1, args.outer_iters // 12)

        def cb(n, solver):
            if args.save_every:
                # per-update checkpoints: the closed-loop return saturates
                # after one update, so convergence has to be read off the
                # value and gradient errors instead
                torch.save(solver.model.state_dict(), os.path.join(
                    RESULTS, f"q5_{args.tag}_it{n+1}_s{seed}.pt"))
            if (n + 1) % cadence and (n + 1) != args.outer_iters:
                return {}
            r = closed_loop(p, surrogate_policy(p, solver.model), args.Lev,
                            n0=128, n_paths=8, seed=seed)["return"]
            if r > best["ret"]:
                best.update(ret=r, iter=n + 1, state={
                    k: v.detach().clone()
                    for k, v in solver.model.state_dict().items()})
            out = {"cl_return": r}
            if base_ref is not None and abs(base_ref - base_zero) > 1e-12:
                out["gap_ref"] = (r - base_zero) / (base_ref - base_zero)
            if env == "pendulum" and grid is not None:
                # the fine-grained convergence metric: the closed-loop gap
                # saturates as soon as the switching curve is right, but the
                # value error keeps contracting over further updates
                out["value_rel_l2"] = value_error_vs_grid(
                    p, solver.model, grid, args.Lev, n=20_000,
                    seed=seed)["rel_l2"]
            return out

    t0 = time.time()
    hist = solver.run(callback=cb)
    wall = time.time() - t0

    if (args.track_iters and mode == "pi" and best["state"] is not None
            and args.accept == "none"):
        # The stopping rule: evaluate everything at the iterate the rollout
        # monitor selected, not at the last one.  With the acceptance step the
        # solver already returns the last accepted surrogate, and applying the
        # post-hoc selection on top would confound the two mechanisms.
        net.load_state_dict(best["state"])

    rec = dict(env=env, mode=mode, seed=seed, d=p.d, m=p.m,
               best_iter=(best["iter"] if args.track_iters and mode == "pi"
                          else None),
               init=args.init, periodic=bool(args.periodic),
               in_scale=args.in_scale, policy_ema=args.policy_ema,
               ema_schedule=args.ema_schedule, anchor=args.anchor,
               anchor_weight=args.anchor_weight, anchor_n=args.anchor_n,
               anchor_paths=args.anchor_paths, ltr_growth=args.ltr_growth,
               accept=args.accept, accept_tol=args.accept_tol,
               train_scale=list(args.train_scale) if args.train_scale else None,
               lam=p.lam, sigma0=p.sigma0, umax=p.umax,
               Ltr=args.Ltr, Lev=args.Lev, wall_s=wall,
               total_steps=args.inner_steps * args.outer_iters,
               per_iter=([{k: h[k] for k in ("iter", "cl_return", "gap_ref",
                                             "value_rel_l2",
                                             "cand_ret", "acc_ret", "accepted")
                           if k in h} for h in hist] if args.track_iters else None),
               p_inf=solver.sup_residual(args.residual_n, exact=True),
               # the HJB residual, measured identically in both modes; the
               # mode-native p_inf above is a fixed-policy residual under PI and
               # is not comparable across modes before convergence
               p_inf_hjb=solver.sup_residual(args.residual_n, exact=True,
                                             hjb=True))

    # how much the control constraint is actually doing
    xs = p.sample_states(20_000, args.Lev).requires_grad_(True)
    v = net(xs)
    g = torch.autograd.grad(v, xs, torch.ones_like(v))[0]
    rec["sat_frac"] = p.saturation_fraction(xs.detach(), g.detach())

    if grid is not None:
        rec["value_err"] = value_error_vs_grid(p, net, grid, args.Lev)

    rec["cl_learned"] = closed_loop(p, surrogate_policy(p, net), args.Lev,
                                    n0=args.cl_points, n_paths=args.cl_paths,
                                    seed=seed, net=net)
    rec["cl_zero"] = closed_loop(p, zero_policy(p), args.Lev,
                                 n0=args.cl_points, n_paths=args.cl_paths,
                                 seed=seed)
    if env == "quad2d":
        rec["cl_lqr"] = closed_loop(p, lqr_policy(p), args.Lev,
                                    n0=args.cl_points, n_paths=args.cl_paths,
                                    seed=seed)
        num = rec["cl_learned"]["return"] - rec["cl_zero"]["return"]
        den = rec["cl_lqr"]["return"] - rec["cl_zero"]["return"]
        rec["gap_closed_vs_lqr"] = float(num / den) if abs(den) > 1e-12 else None

    if env == "pendulum":
        rec["swingup"] = {
            "learned": swingup(p, surrogate_policy(p, net), seed=seed),
            "zero": swingup(p, zero_policy(p), seed=seed)}
        if grid is not None:
            rec["swingup"]["grid"] = swingup(p, grid_policy(p, grid), seed=seed)

    if grid is not None:
        rec["cl_grid"] = closed_loop(p, grid_policy(p, grid), args.Lev,
                                     n0=args.cl_points, n_paths=args.cl_paths,
                                     seed=seed)
        # fraction of the achievable improvement over doing nothing
        num = rec["cl_learned"]["return"] - rec["cl_zero"]["return"]
        den = rec["cl_grid"]["return"] - rec["cl_zero"]["return"]
        rec["gap_closed"] = float(num / den) if abs(den) > 1e-12 else None

    if args.save_net:
        torch.save(net.state_dict(), os.path.join(
            RESULTS, f"q5_{args.tag}_net_{env}_s{seed}_{mode}.pt"))

    del solver, net, p
    if device == "cuda":
        torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", nargs="+", default=["pendulum"])
    ap.add_argument("--modes", nargs="+", default=["pi", "direct"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--sigma0", type=float, default=0.1)
    ap.add_argument("--Ltr", type=float, default=1.0)
    ap.add_argument("--Lev", type=float, default=0.6)
    ap.add_argument("--bank", action="store_true",
                    help="mix collocation with states the current policy "
                         "visits (model rollouts only)")
    ap.add_argument("--in-scale", choices=["scalar", "coord", "curv"],
                    default="scalar",
                    help="input normalization; 'curv' reads the reference and "
                         "is a diagnostic only")
    ap.add_argument("--save-net", action="store_true",
                    help="checkpoint the (selected) surrogate for forensics")
    ap.add_argument("--track-iters", action="store_true",
                    help="evaluate the closed loop after every policy update "
                         "(PI mode); records the per-iteration return curve")
    ap.add_argument("--periodic", action="store_true",
                    help="pendulum only: sin/cos angle embedding, removing the "
                         "architectural boundary at theta=+-pi")
    ap.add_argument("--init", choices=["zero", "lqr"], default="zero",
                    help="initial policy for the first evaluation equation; "
                         "'lqr' warm-starts from the clipped LQR feedback of "
                         "the hover linearization (quad2d only, model-derived)")
    ap.add_argument("--train-scale", type=float, nargs="+", default=None,
                    help="per-coordinate stretch of the TRAINING box only; the "
                         "evaluation box is fixed by --Lev.  For the pendulum "
                         "'--train-scale 1 3' widens theta_dot without "
                         "duplicating the periodic angle")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-colloc", type=int, default=8192)
    ap.add_argument("--inner-steps", type=int, default=1200)
    ap.add_argument("--outer-iters", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resample-every", type=int, default=25)
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--residual-n", type=int, default=65_536)
    ap.add_argument("--cl-points", type=int, default=256)
    ap.add_argument("--cl-paths", type=int, default=16)
    ap.add_argument("--grid", default="e0_pendulum_grid.npz",
                    help="pendulum reference produced by e0_pendulum_ref.py")
    ap.add_argument("--policy-ema", type=float, default=1.0,
                    help="damping of the policy update; 1.0 is plain Howard, "
                         "smaller values average the frozen surrogate")
    ap.add_argument("--ema-schedule", choices=["const", "invn"],
                    default="const",
                    help="'invn' averages surrogates at the Cesaro rate 1/n "
                         "instead of a fixed policy_ema")
    ap.add_argument("--anchor", choices=["none", "rollout"], default="none",
                    help="'rollout' pins the surrogate at interior points to "
                         "a Monte-Carlo estimate of the frozen policy's value "
                         "(model rollouts only; recomputed per outer iter)")
    ap.add_argument("--anchor-weight", type=float, default=1.0)
    ap.add_argument("--anchor-n", type=int, default=256)
    ap.add_argument("--anchor-paths", type=int, default=16)
    ap.add_argument("--accept", choices=["none", "rollout"], default="none",
                    help="'rollout' vets every policy update by a model-"
                         "rollout return estimate and reverts updates that "
                         "lose return (modified PI, monotone by construction)")
    ap.add_argument("--accept-tol", type=float, default=0.0)
    ap.add_argument("--ltr-growth", type=float, default=0.0,
                    help="linear growth of the training half-width per outer "
                         "iteration, the buffer schedule of the closed "
                         "estimate; 0 is the fixed box")
    ap.add_argument("--save-every", action="store_true",
                    help="checkpoint after every policy update (pendulum)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="q5")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_backend()
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"q5_{args.tag}.jsonl")

    grid = None
    gp = os.path.join(RESULTS, args.grid)
    if os.path.exists(gp):
        grid = dict(np.load(gp))
        print(f"loaded pendulum reference {gp} "
              f"({grid['V'].shape[0]}x{grid['V'].shape[1]} grid)")
    else:
        print(f"no pendulum reference at {gp}; value errors will be skipped "
              f"(run exp/e0_pendulum_ref.py first)")

    jobs = [(e, s, m) for e in args.env for s in args.seeds for m in args.modes]
    print(f"Q5: {len(jobs)} runs -> {out}", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for i, (env, seed, mode) in enumerate(jobs, 1):
            g = grid if env == "pendulum" else None
            rec = run_one(args, env, seed, mode, grid=g)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            ve = (f"vErr={rec['value_err']['rel_l2']:.3e} "
                  if "value_err" in rec else "")
            gc = (f"gap={rec['gap_closed']:.3f} "
                  if rec.get("gap_closed") is not None else
                  (f"gapLQR={rec['gap_closed_vs_lqr']:.3f} "
                   if rec.get("gap_closed_vs_lqr") is not None else ""))
            sc = rec["cl_learned"].get("selfcheck_rel_l2")
            sc = f"self={sc:.3f} " if sc is not None else ""
            if "swingup" in rec:
                sw = rec["swingup"]
                sc += (f"swing={sw['learned']['success_rate']:.2f}"
                       f"/g{sw.get('grid',{}).get('success_rate',-1):.2f} ")
            print(f"  [{i:3d}/{len(jobs)}] {env:9s} seed={seed} {mode:6s} | {sc}"
                  f"{ve}{gc}sat={rec['sat_frac']:.3f} "
                  f"p_inf={rec['p_inf']:.3e} "
                  f"hjb={rec['p_inf_hjb']:.3e} "
                  f"ret={rec['cl_learned']['return']:.3f} "
                  f"(zero {rec['cl_zero']['return']:.3f}) "
                  f"{rec['wall_s']:.0f}s (elapsed {(time.time()-t0)/60:.1f}m)",
                  flush=True)


if __name__ == "__main__":
    main()
