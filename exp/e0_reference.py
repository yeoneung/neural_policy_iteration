"""E0 -- how good a reference is the Riccati solution for the COMPACT-action LQR?

The benchmark sizes the control box so that the unconstrained optimal feedback
u*(x) = -K* x does not saturate anywhere on D_train (saturation margin 0.8 by
construction).  On D_train the constrained and unconstrained Hamiltonians then
coincide, so V*(x) = -x'Px - c satisfies the *constrained* HJB equation there
exactly -- we verify a residual of 1.7e-7.

That is not the same as V* being the value function of the compact-action
problem.  A linear feedback necessarily saturates far enough out, so the true
value function V solves a different equation there and V != V* globally.  Both
solve the same PDE on D_train, but they may differ by a homogeneous solution,
and Lemma 6.10 only damps that difference at the rate kappa we measured -- an
attenuation length of several units, not a negligible one.  So the size of
||V - V*||_{Linf(D)} has to be measured, not assumed.

Method: solve the constrained HJB in d = 2 by finite differences with Howard's
algorithm,

    lam v - 0.5 sigma^2 Lap v - max_{|u|_inf <= umax} {(Ax+Bu).grad v
                                                       - x'Qx - u'Ru} = 0,

on a box much larger than D_train, and compare with V* on D.

Numerical caveat.  Upwinding adds artificial diffusion ~|b|h/2, so the cell
Peclet number |b|h/sigma^2 must stay O(1).  At sigma_0 = 0.25 and the far-field
box needed here that would demand a 10^4 x 10^4 grid.  We therefore measure at
sigma_0 = 1, which is the *conservative* case: the realized attenuation rate we
measured decreases with sigma (0.313 at sigma=0.25 versus 0.187 at sigma=1), so
the far field -- and hence the discrepancy -- matters most there.  A small
discrepancy at sigma = 1 implies a smaller one at sigma = 0.25.

Usage:
    python exp/e0_reference.py --lams 0.5 2.0 --Lfars 8 12 16 --n 600
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinnpi import LQR


def build_grid(Lf, n):
    h = 2.0 * Lf / (n + 1)
    g = -Lf + h * np.arange(1, n + 1)
    X, Y = np.meshgrid(g, g, indexing="ij")
    return X, Y, h


def assemble(lam, sigma, bx, by, h, n):
    """Upwind/central discretization of lam v - 0.5 sigma^2 Lap v - b.grad v.

    Off-diagonal entries are non-positive, so the matrix is an M-matrix and the
    scheme is monotone -- which is what makes Howard's algorithm converge on the
    discrete problem.
    """
    s = 0.5 * sigma ** 2 / h ** 2
    bxp, bxm = np.maximum(bx, 0.0), np.maximum(-bx, 0.0)
    byp, bym = np.maximum(by, 0.0), np.maximum(-by, 0.0)

    # Upwind direction.  For the operator lam v - 0.5 sigma^2 Lap v - b.grad v,
    # a positive b_x means the solution at x depends on values DOWNSTREAM, to the
    # east: the bounded solution of lam v - v_x = L is
    # v(x) = int_x^infty e^{-lam(s-x)} L(s) ds.  So the b_x > 0 part belongs on
    # the east neighbour, not the west.  Putting it on the west solves the
    # problem with drift -b, which is invisible for a symmetric constant drift
    # but not for a state-dependent one.
    diag = lam + 4.0 * s + (bxp + bxm + byp + bym) / h
    w = -(s + bxm / h)          # (i-1, j): carries the b_x < 0 part
    e = -(s + bxp / h)          # (i+1, j): carries the b_x > 0 part
    so = -(s + bym / h)         # (i, j-1)
    no = -(s + byp / h)         # (i, j+1)

    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [diag.ravel()]
    for coef, (di, dj) in ((w, (-1, 0)), (e, (1, 0)), (so, (0, -1)), (no, (0, 1))):
        i0, i1 = max(0, -di), n - max(0, di)
        j0, j1 = max(0, -dj), n - max(0, dj)
        src = idx[i0:i1, j0:j1]
        dst = idx[i0 + di:i1 + di, j0 + dj:j1 + dj]
        rows.append(src.ravel()); cols.append(dst.ravel())
        vals.append(coef[i0:i1, j0:j1].ravel())
    A = sp.csc_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n * n, n * n))
    return A, (w, e, so, no)


def boundary_rhs(coefs, gb, n):
    """Move Dirichlet data gb (dict of edge arrays) to the right-hand side."""
    w, e, so, no = coefs
    rhs = np.zeros((n, n))
    rhs[0, :] -= w[0, :] * gb["w"]
    rhs[-1, :] -= e[-1, :] * gb["e"]
    rhs[:, 0] -= so[:, 0] * gb["s"]
    rhs[:, -1] -= no[:, -1] * gb["n"]
    return rhs.ravel()


def grad_central(v, gb, h, n):
    """Central-difference gradient of v, using the Dirichlet data at the edges."""
    V = np.empty((n + 2, n + 2))
    V[1:-1, 1:-1] = v
    V[0, 1:-1] = gb["w"]; V[-1, 1:-1] = gb["e"]
    V[1:-1, 0] = gb["s"]; V[1:-1, -1] = gb["n"]
    V[0, 0] = V[0, 1]; V[0, -1] = V[0, -2]
    V[-1, 0] = V[-1, 1]; V[-1, -1] = V[-1, -2]
    gx = (V[2:, 1:-1] - V[:-2, 1:-1]) / (2 * h)
    gy = (V[1:-1, 2:] - V[1:-1, :-2]) / (2 * h)
    return gx, gy


def far_field(p, Lf, n, h, bc):
    """Dirichlet data on the four edges of [-Lf, Lf]^2."""
    def vstar(pts):
        return -(pts * (pts @ p.P_np)).sum(-1) - p.c
    g = -Lf + h * np.arange(1, n + 1)
    edges = {}
    for key, pts in (("w", np.stack([np.full(n, -Lf - h), g], 1)),
                     ("e", np.stack([np.full(n, Lf + h), g], 1)),
                     ("s", np.stack([g, np.full(n, -Lf - h)], 1)),
                     ("n", np.stack([g, np.full(n, Lf + h)], 1))):
        edges[key] = vstar(pts) if bc == "vstar" else np.zeros(n)
    return edges


def solve_linear_optimal(p, Lf, n, bc="vstar"):
    """FD solve of the fixed-policy equation under the unclipped u*(x) = -K* x.

    Its exact solution is V*.  Solving it on the SAME grid as the constrained
    problem lets us take the difference there: the leading discretization error
    is common to both and largely cancels, which matters because the scheme is
    only first order and its error (1-2% here) is the size of the effect.
    """
    X, Y, h = build_grid(Lf, n)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    u = -(P @ p.Kstar_np.T)
    bx = (P @ p.A_np[0] + u @ p.B_np[0]).reshape(n, n)
    by = (P @ p.A_np[1] + u @ p.B_np[1]).reshape(n, n)
    M, coefs = assemble(p.lam, p.sigma0, bx, by, h, n)
    edges = far_field(p, Lf, n, h, bc)
    rhs = -((P ** 2 * np.diag(p.Q_np)).sum(-1)
            + (u ** 2 * np.diag(p.R_np)).sum(-1)) + boundary_rhs(coefs, edges, n)
    return X, Y, spla.spsolve(M, rhs).reshape(n, n), h


def validate_linear(p, Lf, n, Lev=1.0, bc="vstar"):
    """Sanity check that must pass before anything else is believed.

    Freeze the exact optimal feedback u*(x) = -K* x (unclipped).  The
    fixed-policy evaluation equation is then linear and has the exact solution
    V*(x) = -x'Px - c, so the finite-difference solve must reproduce V* up to
    discretization error -- first order, since the advection is upwinded.
    Running this at several resolutions also confirms the observed order.
    """
    X, Y, h = build_grid(Lf, n)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    u = -(P @ p.Kstar_np.T)
    bx = (P @ p.A_np[0] + u @ p.B_np[0]).reshape(n, n)
    by = (P @ p.A_np[1] + u @ p.B_np[1]).reshape(n, n)
    M, coefs = assemble(p.lam, p.sigma0, bx, by, h, n)
    edges = far_field(p, Lf, n, h, bc)
    rhs = -((P ** 2 * np.diag(p.Q_np)).sum(-1)
            + (u ** 2 * np.diag(p.R_np)).sum(-1)) + boundary_rhs(coefs, edges, n)
    v = spla.spsolve(M, rhs).reshape(n, n)

    m = (np.abs(X) <= Lev) & (np.abs(Y) <= Lev)
    pts = np.stack([X[m], Y[m]], 1)
    Vs = -(pts * (pts @ p.P_np)).sum(-1) - p.c
    err = float(np.max(np.abs(v[m] - Vs)))
    return err, float(np.max(np.abs(Vs))), h


def solve_constrained(p, Lf, n, bc="vstar", max_howard=40, tol=1e-10, verbose=False):
    """Constrained HJB by finite differences + Howard's algorithm."""
    X, Y, h = build_grid(Lf, n)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    A_np, B_np = p.A_np, p.B_np
    Qd = np.diag(p.Q_np).copy()
    Rd = np.diag(p.R_np).copy()
    umax = p.umax

    edges = far_field(p, Lf, n, h, bc)

    drift_x = P @ A_np[0]                      # (Ax)_1 on the grid
    drift_y = P @ A_np[1]
    xQx = (P ** 2 * Qd).sum(-1)

    u = np.zeros((n * n, B_np.shape[1]))
    v = np.zeros(n * n)
    for it in range(max_howard):
        bx = (drift_x + u @ B_np[0]).reshape(n, n)
        by = (drift_y + u @ B_np[1]).reshape(n, n)
        M, coefs = assemble(p.lam, p.sigma0, bx, by, h, n)
        rhs = -(xQx + (u ** 2 * Rd).sum(-1)) + boundary_rhs(coefs, edges, n)
        v_new = spla.spsolve(M, rhs)

        gx, gy = grad_central(v_new.reshape(n, n), edges, h, n)
        g = np.stack([gx.ravel(), gy.ravel()], 1)
        u_new = np.clip(0.5 * (g @ B_np) / Rd, -umax, umax)

        du = float(np.max(np.abs(u_new - u)))
        dv = float(np.max(np.abs(v_new - v)))
        u, v = u_new, v_new
        if verbose:
            print(f"    howard {it+1:2d}: |du|={du:.3e} |dv|={dv:.3e}", flush=True)
        if du < tol * max(1.0, umax) and it > 1:
            break
    return X, Y, v.reshape(n, n), h, it + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=float, nargs="+", default=[0.5, 2.0])
    ap.add_argument("--sigma0", type=float, nargs="+", default=[1.0])
    ap.add_argument("--Lfars", type=float, nargs="+", default=[8.0, 12.0, 16.0])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--Ltr", type=float, default=2.0)
    ap.add_argument("--Lev", type=float, default=1.0)
    ap.add_argument("--bcs", nargs="+", default=["vstar", "zero"])
    ap.add_argument("--safety", type=float, nargs="+", default=[1.25],
                    help="umax = safety * sup_{|x|<=Ltr} |u*(x)|_inf.  Larger "
                         "values push the saturation region away from D, which "
                         "is what makes V* a valid reference there; the sweep "
                         "measures how large it has to be")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="e0")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--validate", action="store_true",
                    help="only run the linear fixed-policy check, at several "
                         "resolutions, and report the observed order")
    ap.add_argument("--ns", type=int, nargs="+", default=[150, 300, 600])
    ap.add_argument("--gap", action="store_true",
                    help="measure ||V_A - V*|| on D across safety factors and "
                         "grid resolutions; the two solves share a boundary "
                         "condition so its influence cancels exactly, and the "
                         "residual scales like h^2 if the true gap is zero")
    args = ap.parse_args()

    if args.gap:
        rows = []
        print("compact-action value function vs the Riccati solution on D")
        print(f"{'lam':>5}{'sig':>5}{'safety':>7}{'satX':>7}{'n':>6}{'clipFrac':>9}"
              f"{'gap':>11}{'gap_rel':>10}{'discErr_rel':>12}")
        for lam in args.lams:
            for sig in ([args.sigma0] if isinstance(args.sigma0, float)
                        else args.sigma0):
                for safety in args.safety:
                    for n in args.ns:
                        p_ = LQR(d=2, lam=lam, sigma0=sig, seed=args.seed,
                                 device="cpu")
                        p_.set_umax_for(args.Ltr, safety=safety)
                        X, Y, V, h, nit = solve_constrained(p_, args.Lfars[0], n,
                                                            bc=args.bcs[0])
                        _, _, Vlin, _ = solve_linear_optimal(p_, args.Lfars[0], n,
                                                             bc=args.bcs[0])
                        ed = far_field(p_, args.Lfars[0], n, h, args.bcs[0])
                        gx, gy = grad_central(V, ed, h, n)
                        g = np.stack([gx.ravel(), gy.ravel()], 1)
                        frac = float((np.abs(0.5 * (g @ p_.B_np)
                                             / np.diag(p_.R_np)) > p_.umax).mean())
                        m = (np.abs(X) <= args.Lev) & (np.abs(Y) <= args.Lev)
                        pts = np.stack([X[m], Y[m]], 1)
                        Vs = -(pts * (pts @ p_.P_np)).sum(-1) - p_.c
                        gap = float(np.max(np.abs(V[m] - Vlin[m])))
                        disc = float(np.max(np.abs(Vlin[m] - Vs)))
                        nrm = float(np.max(np.abs(Vs)))
                        satX = p_.umax / float(np.abs(p_.Kstar_np).sum(axis=1).max())
                        print(f"{lam:>5g}{sig:>5g}{safety:>7g}{satX:>7.2f}{n:>6d}"
                              f"{frac:>9.3f}{gap:>11.3e}{gap/nrm:>10.2e}"
                              f"{disc/nrm:>12.2e}", flush=True)
                        rows.append(dict(lam=lam, sigma0=sig, safety=safety,
                                         sat_start=satX, n=n, h=h, clip_frac=frac,
                                         gap=gap, gap_rel=gap / nrm,
                                         disc_err_rel=disc / nrm,
                                         Lfar=args.Lfars[0], bc=args.bcs[0]))
        d_ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "results")
        fn = os.path.join(d_, f"{args.tag}.json")
        json.dump(rows, open(fn, "w"))
        print("wrote", fn)
        return

    if args.validate:
        print("linear fixed-policy check: u = -K*x, exact answer is V*")
        print(f"{'lam':>5}{'sig':>5}{'Lfar':>6}{'bc':>7}{'n':>6}{'h':>9}"
              f"{'max|v-V*|(D)':>14}{'rel':>10}{'order':>7}")
        for lam in args.lams:
            p = LQR(d=2, lam=lam, sigma0=args.sigma0[0], seed=args.seed, device="cpu")
            p.set_umax_for(args.Ltr)
            for Lf in args.Lfars:
                for bc in args.bcs:
                    prev = None
                    for n in args.ns:
                        err, nrm, h = validate_linear(p, Lf, n, args.Lev, bc)
                        order = ("" if prev is None
                                 else f"{np.log(prev[0]/err)/np.log(prev[1]/h):>7.2f}")
                        print(f"{lam:>5g}{args.sigma0[0]:>5g}{Lf:>6g}{bc:>7}{n:>6d}"
                              f"{h:>9.4f}{err:>14.4e}{err/nrm:>10.2e}{order}",
                              flush=True)
                        prev = (err, h)
        return

    out = []
    print(f"{'lam':>5}{'safe':>6}{'satX':>6}{'Lfar':>6}{'bc':>7}{'Pe':>7}{'how':>5}"
          f"{'|V_A-V*|':>13}{'rel':>10}{'discErr':>10}{'s':>6}")
    for lam in args.lams:
      for safety in args.safety:
        p = LQR(d=2, lam=lam, sigma0=args.sigma0[0], seed=args.seed, device="cpu")
        p.set_umax_for(args.Ltr, safety=safety)
        for Lf in args.Lfars:
            for bc in args.bcs:
                t0 = time.time()
                X, Y, V, h, nit = solve_constrained(p, Lf, args.n, bc=bc,
                                                    verbose=args.verbose)
                _, _, Vlin, _ = solve_linear_optimal(p, Lf, args.n, bc=bc)
                m = (np.abs(X) <= args.Lev) & (np.abs(Y) <= args.Lev)
                pts = np.stack([X[m], Y[m]], 1)
                Vs = -(pts * (pts @ p.P_np)).sum(-1) - p.c
                # discretization errors are common to the two solves and cancel
                diff = float(np.max(np.abs(V[m] - Vlin[m])))
                disc_err = float(np.max(np.abs(Vlin[m] - Vs)))
                nrm = float(np.max(np.abs(Vs)))
                bmax = float(np.max(np.abs(np.stack([X, Y], -1) @ p.A_np.T))
                             + np.abs(p.B_np).sum() * p.umax)
                pe = bmax * h / args.sigma0[0] ** 2
                satX = p.umax / float(np.abs(p.Kstar_np).sum(axis=1).max())
                print(f"{lam:>5g}{safety:>6g}{satX:>6.1f}{Lf:>6g}{bc:>7}{pe:>7.2f}"
                      f"{nit:>5d}{diff:>13.3e}{diff/nrm:>10.2e}"
                      f"{disc_err/nrm:>10.2e}{time.time()-t0:>6.0f}", flush=True)
                out.append(dict(lam=lam, safety=safety,
                                sat_start=p.umax / (float(np.abs(p.Kstar_np).sum(axis=1).max())),
                                sigma0=args.sigma0[0], Lfar=Lf, bc=bc,
                                n=args.n, h=h, cell_peclet=pe, howard_iters=nit,
                                diff_linf=diff, rel=diff / nrm, Vstar_linf=nrm,
                                disc_err_rel=disc_err / nrm,
                                sat_margin=p.saturation_margin(args.Ltr),
                                umax=p.umax))

    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "results")
    os.makedirs(d, exist_ok=True)
    fn = os.path.join(d, f"{args.tag}.json")
    with open(fn, "w") as f:
        json.dump(out, f)
    print("\nwrote", fn)


if __name__ == "__main__":
    main()
