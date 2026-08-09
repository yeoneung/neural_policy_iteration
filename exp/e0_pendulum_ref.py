"""A grid reference for the stochastic pendulum, and a check that it is right.

The LQR testbed has a closed-form solution, which is what makes it useful and
also what makes it unrepresentative: the value function is quadratic, the greedy
map linear, and the control constraint inactive by construction.  The pendulum
is the smallest benchmark for which none of that holds -- the torque limit binds
almost everywhere, since the control cost coefficient is 1e-3 -- and it is still
two-dimensional, so the HJB equation can be solved on a grid and used as a
reference for the surrogate.

    lam v - 0.5 sigma^2 Lap v
        - max_{|u| <= umax} { (f(x) + g u).grad v - q(x) - R u^2 } = 0,
    f = (theta_dot, (3g/2l) sin theta),   g = (0, 3/(m l^2)),
    q = c_th theta^2 + c_thd theta_dot^2.

Two things make this more than a naive discretization.

*Periodicity.*  The angle is periodic and every coefficient is 2pi-periodic in
it, so we wrap the theta direction instead of imposing an artificial boundary
there.  Only the theta_dot direction carries a Dirichlet condition, and it is
placed far enough out that its influence is measured, not assumed.

*Independent validation.*  A grid solution can be self-consistently wrong.  We
therefore take the feedback the grid produces, evaluate it by Monte-Carlo
simulation of the SDE, and compare: the two computations share no code path
beyond the definition of the problem, so agreement is real evidence.  Howard's
algorithm on a monotone scheme also converges monotonically, which is checked.

Usage:
    python exp/e0_pendulum_ref.py --nth 256 --nw 256 --W 8
    python exp/e0_pendulum_ref.py --refine        # grid / domain / BC study
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pinnpi.problems import Pendulum


def grids(W, nth, nw):
    """theta on a periodic grid, theta_dot on an interior grid."""
    hth = 2.0 * np.pi / nth
    th = -np.pi + hth * np.arange(nth)
    hw = 2.0 * W / (nw + 1)
    w = -W + hw * np.arange(1, nw + 1)
    TH, WW = np.meshgrid(th, w, indexing="ij")
    return TH, WW, hth, hw


def assemble(lam, sigma, bth, bw, hth, hw, nth, nw):
    """Monotone upwind discretization, periodic in theta, Dirichlet in theta_dot.

    Central differences for the diffusion; the advection is upwinded so that all
    off-diagonal entries stay non-positive.  For the operator
    lam v - 0.5 s^2 Lap v - b.grad v a positive b puts its weight on the
    *downstream* neighbour, which is the convention verified in e1a.
    """
    s2 = 0.5 * sigma ** 2
    sth, sw = s2 / hth ** 2, s2 / hw ** 2
    bthp, bthm = np.maximum(bth, 0.0), np.maximum(-bth, 0.0)
    bwp, bwm = np.maximum(bw, 0.0), np.maximum(-bw, 0.0)

    diag = lam + 2 * sth + 2 * sw + (bthp + bthm) / hth + (bwp + bwm) / hw
    th_up = -(sth + bthp / hth)      # (i+1, j), periodic
    th_dn = -(sth + bthm / hth)      # (i-1, j), periodic
    w_up = -(sw + bwp / hw)          # (i, j+1)
    w_dn = -(sw + bwm / hw)          # (i, j-1)

    idx = np.arange(nth * nw).reshape(nth, nw)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [diag.ravel()]
    # periodic theta
    for coef, shift in ((th_up, 1), (th_dn, -1)):
        rows.append(idx.ravel())
        cols.append(np.roll(idx, -shift, axis=0).ravel())
        vals.append(coef.ravel())
    # Dirichlet theta_dot
    for coef, dj in ((w_up, 1), (w_dn, -1)):
        j0, j1 = max(0, -dj), nw - max(0, dj)
        src = idx[:, j0:j1]
        dst = idx[:, j0 + dj:j1 + dj]
        rows.append(src.ravel()); cols.append(dst.ravel())
        vals.append(coef[:, j0:j1].ravel())
    A = sp.csc_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nth * nw, nth * nw))
    return A, (w_up, w_dn)


def greedy_discrete(Dwp, Dwm, fw, gcol, R, umax):
    """Exact maximizer of the DISCRETE Hamiltonian.

    The scheme upwinds the advection, so the term the control enters is

        phi(b_w) = b_w * Dwp  if b_w >= 0,   b_w * Dwm  otherwise,

    with b_w = fw + g u.  Maximizing the continuous Hamiltonian instead, using a
    central difference, is inconsistent with the scheme: near the switching
    surface the two disagree about which neighbour the control should push
    toward, and Howard's algorithm then cycles between +umax and -umax without
    converging -- we observed exactly that, with |du| pinned at 2 umax.

    phi is piecewise linear in b_w with a kink at b_w = 0, so
    H(u) = phi(fw + g u) - R u^2 is piecewise concave with at most two
    stationary points.  Evaluating the two branch optima, the kink and the two
    endpoints and taking the best is therefore exact.
    """
    cands = [
        np.clip(gcol * Dwp / (2.0 * R), -umax, umax),
        np.clip(gcol * Dwm / (2.0 * R), -umax, umax),
        np.clip(-fw / gcol, -umax, umax),
        np.full_like(fw, -umax),
        np.full_like(fw, umax),
    ]
    best_u, best_H = None, None
    for u in cands:
        b = fw + gcol * u
        H = np.where(b >= 0.0, b * Dwp, b * Dwm) - R * u ** 2
        if best_H is None:
            best_u, best_H = u.copy(), H
        else:
            take = H > best_H
            best_u = np.where(take, u, best_u)
            best_H = np.where(take, H, best_H)
    return best_u


def solve(problem, W, nth, nw, bc="myopic", max_howard=80, tol=1e-12, verbose=False):
    """Howard's algorithm on the monotone scheme.  Returns (TH, WW, v, info)."""
    p = problem
    TH, WW, hth, hw = grids(W, nth, nw)
    th, wd = TH.ravel(), WW.ravel()
    thn = np.arctan2(np.sin(th), np.cos(th)) if p.normalize_angle else th
    q = p.c_theta * thn ** 2 + p.c_theta_dot * wd ** 2
    gcol = 3.0 / (p.mass * p.length ** 2)
    fth = wd
    fw = (3.0 * p.gravity / (2.0 * p.length)) * np.sin(th)
    R, umax, lam = float(p.R_diag[0]), p.umax, p.lam

    # Dirichlet data on the two theta_dot faces
    def face(sign):
        wv = sign * (W + hw)
        t = -np.pi + hth * np.arange(nth)
        tn = np.arctan2(np.sin(t), np.cos(t)) if p.normalize_angle else t
        qq = p.c_theta * tn ** 2 + p.c_theta_dot * wv ** 2
        return -qq / lam if bc == "myopic" else np.zeros(nth)

    gb = {"lo": face(-1.0), "hi": face(+1.0)}

    u = np.zeros(nth * nw)
    v = np.zeros(nth * nw)
    hist = []
    for it in range(max_howard):
        bw = fw + gcol * u
        A, (w_up, w_dn) = assemble(lam, p.sigma0, fth.reshape(nth, nw),
                                   bw.reshape(nth, nw), hth, hw, nth, nw)
        rhs = -(q + R * u ** 2).reshape(nth, nw).copy()
        rhs[:, 0] -= w_dn[:, 0] * gb["lo"]
        rhs[:, -1] -= w_up[:, -1] * gb["hi"]
        v_new = spla.spsolve(A, rhs.ravel())

        V = v_new.reshape(nth, nw)
        Vp = np.empty((nth, nw + 2))
        Vp[:, 1:-1] = V
        Vp[:, 0], Vp[:, -1] = gb["lo"], gb["hi"]
        Dwp = ((Vp[:, 2:] - Vp[:, 1:-1]) / hw).ravel()      # forward
        Dwm = ((Vp[:, 1:-1] - Vp[:, :-2]) / hw).ravel()     # backward
        u_new = greedy_discrete(Dwp, Dwm, fw, gcol, R, umax)

        du = float(np.max(np.abs(u_new - u)))
        dv = float(np.max(np.abs(v_new - v)))
        mono = bool(it == 0 or np.all(v_new >= v - 1e-9))
        hist.append(dict(iter=it + 1, du=du, dv=dv, monotone=mono))
        u, v = u_new, v_new
        if verbose:
            print(f"    howard {it+1:3d}: |du|={du:.3e} |dv|={dv:.3e} "
                  f"{'monotone' if mono else 'NOT monotone'}", flush=True)
        if dv < tol and it > 1:
            break
    info = dict(iters=it + 1, hist=hist, hth=hth, hw=hw,
                sat_frac=float(np.mean(np.abs(u) >= umax * (1 - 1e-9))))
    return TH, WW, v.reshape(nth, nw), u.reshape(nth, nw), info


def interp(TH, WW, V, pts):
    """Bilinear interpolation, periodic in theta, clamped in theta_dot."""
    nth, nw = V.shape
    th0, hth = TH[0, 0], TH[1, 0] - TH[0, 0]
    w0, hw = WW[0, 0], WW[0, 1] - WW[0, 0]
    a = (pts[:, 0] - th0) / hth
    b = np.clip((pts[:, 1] - w0) / hw, 0, nw - 1 - 1e-9)
    i0 = np.floor(a).astype(int) % nth
    i1 = (i0 + 1) % nth
    j0 = np.floor(b).astype(int)
    j1 = np.minimum(j0 + 1, nw - 1)
    fa, fb = a - np.floor(a), b - np.floor(b)
    return ((1 - fa) * (1 - fb) * V[i0, j0] + fa * (1 - fb) * V[i1, j0]
            + (1 - fa) * fb * V[i0, j1] + fa * fb * V[i1, j1])


def mc_check(problem, TH, WW, U, n=4096, horizon=None, dt=2e-3, seed=0,
             box=(np.pi, 3.0)):
    """Monte-Carlo value of the grid feedback, for comparison with the grid value.

    Shares nothing with the grid solve except the problem definition, so
    agreement is independent evidence that both are correct.
    """
    p = problem
    horizon = horizon or 12.0 / p.lam
    steps = int(horizon / dt)
    rng = np.random.default_rng(seed)
    x = np.stack([rng.uniform(-box[0], box[0], n),
                  rng.uniform(-box[1], box[1], n)], 1)
    x0 = x.copy()
    acc = np.zeros(n)
    disc, decay, sq = 1.0, float(np.exp(-p.lam * dt)), float(np.sqrt(dt))
    gcol = 3.0 / (p.mass * p.length ** 2)
    for _ in range(steps):
        u = interp(TH, WW, U, x)
        thn = np.arctan2(np.sin(x[:, 0]), np.cos(x[:, 0])) if p.normalize_angle else x[:, 0]
        q = p.c_theta * thn ** 2 + p.c_theta_dot * x[:, 1] ** 2
        acc += disc * (-(q + float(p.R_diag[0]) * u ** 2)) * dt
        dx = np.stack([x[:, 1],
                       (3 * p.gravity / (2 * p.length)) * np.sin(x[:, 0]) + gcol * u], 1)
        x = x + dx * dt + p.sigma0 * sq * rng.standard_normal((n, 2))
        x[:, 1] = np.clip(x[:, 1], -3 * box[1], 3 * box[1])
        disc *= decay
    return x0, acc


def mc_report(problem, TH, WW, V, U, n=8192, reps=4, **kw):
    """Compare the grid value with a Monte-Carlo evaluation of the grid feedback.

    Reports the mean difference over a common set of starting points together
    with its standard error, rather than a mean absolute difference: a single
    sample path is a high-variance estimate of the value, so |v_MC - v_grid|
    averaged pointwise is dominated by sampling noise and cannot discriminate.
    The mean difference, by contrast, has an error bar that shrinks with the
    number of paths, so agreement is testable.
    """
    diffs = []
    for r in range(reps):
        x0, mcv = mc_check(problem, TH, WW, U, n=n, seed=1000 + r, **kw)
        gv = interp(TH, WW, V, x0)
        diffs.append(mcv - gv)
    d = np.concatenate(diffs)
    scale = float(np.mean(np.abs(interp(TH, WW, V, x0))))
    return dict(mean_diff=float(d.mean()), stderr=float(d.std() / np.sqrt(d.size)),
                scale=scale, rel=float(abs(d.mean()) / scale),
                rel_stderr=float(d.std() / np.sqrt(d.size) / scale), n=int(d.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--sigma0", type=float, default=0.1)
    ap.add_argument("--nth", type=int, default=256)
    ap.add_argument("--nw", type=int, default=256)
    ap.add_argument("--W", type=float, default=8.0)
    ap.add_argument("--bc", default="myopic", choices=["myopic", "zero"])
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--mc", action="store_true")
    ap.add_argument("--eval-box", type=float, nargs=2, default=[np.pi, 3.0])
    ap.add_argument("--tag", default="e0_pendulum")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    p = Pendulum(lam=args.lam, sigma0=args.sigma0, device="cpu")
    out = []

    if args.refine:
        print("grid / domain / boundary-condition study")
        print(f"{'nth':>5}{'nw':>5}{'W':>5}{'bc':>8}{'how':>5}{'satFrac':>9}"
              f"{'v(0,0)':>12}{'|v-vref|_D':>12}{'MC rel diff':>16}")
        ref = None
        for (nth, nw, W, bc) in [(128, 128, 8.0, "myopic"), (256, 256, 8.0, "myopic"),
                                 (512, 512, 8.0, "myopic"), (256, 256, 12.0, "myopic"),
                                 (256, 256, 8.0, "zero")]:
            TH, WW, V, U, info = solve(p, W, nth, nw, bc=bc, verbose=args.verbose)
            gr = np.stack(np.meshgrid(np.linspace(-np.pi, np.pi, 97)[:-1],
                                      np.linspace(-args.eval_box[1],
                                                  args.eval_box[1], 65),
                                      indexing="ij"), -1).reshape(-1, 2)
            vv = interp(TH, WW, V, gr)
            if ref is None:
                ref = vv
            diff = float(np.max(np.abs(vv - ref)))
            v00 = float(interp(TH, WW, V, np.zeros((1, 2)))[0])
            m = mc_report(p, TH, WW, V, U, n=8192, reps=2,
                          box=tuple(args.eval_box))
            print(f"{nth:>5}{nw:>5}{W:>5g}{bc:>8}{info['iters']:>5}"
                  f"{info['sat_frac']:>9.3f}{v00:>12.5f}{diff:>12.3e}"
                  f"   {m['rel']:.4f}+-{m['rel_stderr']:.4f}", flush=True)
            out.append(dict(nth=nth, nw=nw, W=W, bc=bc, iters=info["iters"],
                            sat_frac=info["sat_frac"], v00=v00, diff_vs_first=diff,
                            monotone=all(h["monotone"] for h in info["hist"]), mc=m))
        print("\nnote: |v-vref| is measured against the first row, so it reports "
              "sensitivity to resolution, domain size and boundary data.")
    else:
        TH, WW, V, U, info = solve(p, args.W, args.nth, args.nw, bc=args.bc,
                                   verbose=args.verbose)
        print(f"Howard converged in {info['iters']} iterations; "
              f"monotone: {all(h['monotone'] for h in info['hist'])}; "
              f"saturating fraction {info['sat_frac']:.3f}")
        print(f"v(0,0) = {float(interp(TH, WW, V, np.zeros((1,2)))[0]):.6f}")
        np.savez(os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "results", f"{args.tag}_grid.npz"),
            TH=TH, WW=WW, V=V, U=U, lam=args.lam, sigma0=args.sigma0, W=args.W)
        out.append(dict(nth=args.nth, nw=args.nw, W=args.W, bc=args.bc,
                        iters=info["iters"], sat_frac=info["sat_frac"]))
        if args.mc:
            m = mc_report(p, TH, WW, V, U, box=tuple(args.eval_box))
            print(f"MC evaluation of the grid feedback vs the grid value "
                  f"({m['n']} paths):")
            print(f"  mean difference = {m['mean_diff']:+.4f} +- {m['stderr']:.4f}"
                  f"   (|v| scale {m['scale']:.3f})")
            print(f"  relative        = {m['rel']:.4f} +- {m['rel_stderr']:.4f}"
                  f"   -> {'consistent' if m['rel'] < 3*m['rel_stderr'] else 'DISCREPANT'}")
            out[-1]["mc"] = m

    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "results")
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, f"{args.tag}.json"), "w"))
    print("wrote", os.path.join(d, f"{args.tag}.json"))


if __name__ == "__main__":
    main()
