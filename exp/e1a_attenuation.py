"""E1a -- is the interior attenuation estimate of Lemma 6.10 sharp?

Lemma 6.10 bounds the influence of boundary data by exp(-kappa_d * dist) with

    kappa  = ( -B_D + sqrt(B_D^2 + 2 Lambda lam) ) / Lambda ,   kappa_d = kappa / sqrt(d).

This is a statement about the linear operator
    T w = lam w - 0.5 tr(SS' D^2 w) - b . grad w,
so it should be tested on that operator directly, without a neural network in
the way.  Three settings, in increasing order of realism:

(a) ONE DIMENSION, CONSTANT DRIFT -- solvable in closed form.  Homogeneous
    solutions are exp(r x) with 0.5 sigma^2 r^2 + b r - lam = 0, i.e.

        r_pm = ( -b +- sqrt(b^2 + 2 sigma^2 lam) ) / sigma^2 ,

    and the slowest decay rate into the interior is exactly |r| of the slow
    mode, which equals the lemma's kappa for either sign of b.  So in 1d the
    lemma is SHARP, and this part verifies that (analytically and by finite
    differences).

(b) d DIMENSIONS, CONSTANT DRIFT, CUBE -- isolates the sqrt(d) introduced by the
    coordinatewise cosh barrier in the proof.

(c) LQR DRIFT b(x) = (A - B K*) x -- state dependent and pointing inward
    everywhere (the closed loop is Hurwitz).  The lemma must bound it by its
    worst-case magnitude B_D over the domain, which is attained only at the
    corners and in the worst direction.

MEASURED (see results/e1a_*.json):

  (a) kappa_lemma equals |r_slow| identically, and the realized rate matches it
      to three digits in 30/30 configurations with b != 0.  The bound itself
      holds with tightness 0.5-1.0.  In one dimension the estimate is SHARP.

  (b) the realized rate is kappa, not kappa/sqrt(d): kappa_deep/kappa =
      0.98-1.02 across 12 configurations, while the lemma claims only
      kappa/sqrt(2) = 0.707 kappa.  The sqrt(d) is pure slack.

  (c) for the LQR closed loop the realized rate exceeds kappa_d by a factor
      4.5-8.8 -- bounding a dissipative, state-dependent drift by its sup norm
      over the box (attained only at the corners) is pessimistic, but only by
      about one order of magnitude, NOT by the two orders that the diffusive
      rate sqrt(2 lam)/sigma_0 would suggest (that hypothesis is refuted here:
      the realized rate is 0.08-0.35 times the diffusive one).

Everything here is finite differences plus dense/sparse linear algebra on CPU.
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# the quantity under test
# ---------------------------------------------------------------------------
def kappa_lemma(B_D, Lam, lam):
    return (-B_D + np.sqrt(B_D ** 2 + 2.0 * Lam * lam)) / Lam


def kappa_diffusive(lam, sigma):
    return np.sqrt(2.0 * lam) / sigma


# ---------------------------------------------------------------------------
# (a) 1d
# ---------------------------------------------------------------------------
def solve_1d_analytic(lam, sigma, b, L, x):
    """w with T w = 0 on [-L,L], w(+-L) = 1, in closed form.

    Written in the scaled basis exp(r_+ (x-L)), exp(r_- (x+L)), each of which is
    bounded by 1 on the interval.  The naive basis exp(r_+ x), exp(r_- x)
    overflows: with sigma = 0.25 the fast root is r ~ -32, so exp(-r L) ~ e^195.
    """
    s2 = sigma ** 2
    disc = np.sqrt(b ** 2 + 2.0 * s2 * lam)
    rp, rm = (-b + disc) / s2, (-b - disc) / s2          # rp > 0 > rm
    e_p = np.exp(-rp * 2.0 * L)                          # <= 1
    e_m = np.exp(rm * 2.0 * L)                           # <= 1
    M = np.array([[1.0, e_m], [e_p, 1.0]])
    c = np.linalg.solve(M, np.ones(2))
    w = c[0] * np.exp(rp * (x - L)) + c[1] * np.exp(rm * (x + L))
    return w, rp, rm


def solve_1d_fd(lam, sigma, b, L, n):
    """Same problem by central finite differences on n interior points.

        lam w - 0.5 sigma^2 w'' - b w' = 0
    =>  (lam + s2/h^2) w_i
        + (-0.5 s2/h^2 + b/(2h)) w_{i-1}
        + (-0.5 s2/h^2 - b/(2h)) w_{i+1}  = 0
    """
    h = 2.0 * L / (n + 1)
    x = -L + h * np.arange(1, n + 1)
    s2 = sigma ** 2
    lo = -0.5 * s2 / h ** 2 + b / (2 * h)
    di = lam + s2 / h ** 2
    up = -0.5 * s2 / h ** 2 - b / (2 * h)
    A = sp.diags([lo * np.ones(n - 1), di * np.ones(n), up * np.ones(n - 1)],
                 [-1, 0, 1], format="csc")
    rhs = np.zeros(n)
    rhs[0] -= lo * 1.0                  # w(-L) = 1
    rhs[-1] -= up * 1.0                 # w(+L) = 1
    return x, spla.spsolve(A, rhs), h


def measure_rate(dist, w, lo=0.15, hi=0.6):
    """Decay rate of w against distance to the boundary, fitted in the interior."""
    m = np.isfinite(w) & (w > 0)
    dist, w = np.asarray(dist)[m], np.asarray(w)[m]
    if dist.size < 5:
        return np.nan
    a, bq = dist.max() * lo, dist.max() * hi
    k = (dist >= a) & (dist <= bq)
    if k.sum() < 4:
        k = np.ones_like(dist, bool)
    return -float(np.polyfit(dist[k], np.log(w[k]), 1)[0])


def observed_rate(dist, w, w_sup=1.0, min_dist=None):
    """Worst-case decay rate actually realized, with no curve fitting.

    Lemma 6.10 states  |w(x)| <= 2d exp(-kappa_d dist(x)) ||w||_inf, i.e. that
    the *effective* rate

        kappa_eff(x) = -log( |w(x)| / ||w||_inf ) / dist(x)

    is at least kappa_d everywhere (up to the 2d prefactor).  Reporting
    min_x kappa_eff(x) therefore tests the lemma directly and avoids fitting a
    slope, which is unreliable here: with nonzero drift the two ends of the
    interval carry modes of very different rates and any single fit window
    mixes them.

    Returns (kappa_observed, tightness) where tightness is the largest value of
    |w| / (2d exp(-kappa_d dist) ||w||_inf) -- below 1 iff the bound holds.
    """
    dist = np.asarray(dist, float)
    a = np.abs(np.asarray(w, float)) / max(w_sup, 1e-300)
    # Points within an attenuation length of the boundary must be excluded: there
    # w ~ 1 and dist ~ h, so -log(w)/dist is arbitrarily small and has nothing to
    # do with the decay rate.  In 1d this did not matter because a single
    # exponential mode dominates and the ratio is exactly constant; in 2d the
    # superposition of four faces breaks that.
    if min_dist is None:
        min_dist = 0.25 * float(dist.max())
    m = np.isfinite(a) & (a > 1e-12) & (dist >= min_dist)
    if m.sum() < 3:
        return np.nan
    return float(np.min(-np.log(a[m]) / dist[m]))


def deepest_rate(dist, w, w_sup=1.0, frac=0.98, floor=1e-12):
    """-log(|w|/||w||)/dist at the deepest points where |w| is still resolved.

    A direct sparse solve carries a relative residual of order 1e-16, so values
    below `floor` * ||w|| are numerical noise, not solution.  For a dissipative
    drift the profile crosses that floor well inside the domain -- measuring the
    slope beyond it returns the decay rate of the roundoff, which is meaningless
    and happens to look like a very fast decay.  We therefore evaluate at the
    deepest points that are still above the floor.
    """
    dist = np.asarray(dist, float)
    a = np.abs(np.asarray(w, float)) / max(w_sup, 1e-300)
    ok = np.isfinite(a) & (a > floor)
    if ok.sum() < 3:
        return np.nan
    dmax = dist[ok].max()
    m = ok & (dist >= frac * dmax)
    if not m.any():
        return np.nan
    return float(np.mean(-np.log(a[m]) / dist[m]))


def bound_tightness(dist, w, kappa_d, d, w_sup=1.0):
    """max |w| / (2d e^{-kappa_d dist} ||w||_inf); <= 1 iff Lemma 6.10 holds."""
    dist = np.asarray(dist, float)
    a = np.abs(np.asarray(w, float)) / max(w_sup, 1e-300)
    rhs = 2.0 * d * np.exp(-kappa_d * dist)
    m = np.isfinite(a) & (rhs > 0)
    return float(np.max(a[m] / rhs[m]))


def part_a(args, out):
    print("=" * 92)
    print("(a) 1d, constant drift: is the lemma's kappa the true rate?")
    print("=" * 92)
    print(f"{'lam':>6}{'sigma':>7}{'b':>7}{'kappa_lemma':>13}{'|r_slow|':>11}"
          f"{'kappa_obs':>11}{'obs/lemma':>11}{'tightness':>11}{'FDvsExact':>11}")
    rows = []
    for lam in args.lams:
        for sigma in args.sigmas:
            for b in args.drifts:
                L = args.L1d
                x, w_fd, h = solve_1d_fd(lam, sigma, b, L, args.n1d)
                w_an, rp, rm = solve_1d_analytic(lam, sigma, b, L, x)
                r_slow = min(abs(rp), abs(rm))
                kl = kappa_lemma(abs(b), sigma ** 2, lam)     # kappa_d = kappa in 1d
                dist = L - np.abs(x)
                kobs = observed_rate(dist, w_fd)
                tight = bound_tightness(dist, w_fd, kl, d=1)
                err = float(np.max(np.abs(w_fd - w_an)))
                print(f"{lam:>6g}{sigma:>7g}{b:>7g}{kl:>13.4f}{r_slow:>11.4f}"
                      f"{kobs:>11.4f}{kobs/kl:>11.3f}{tight:>11.3f}{err:>11.2e}")
                rows.append(dict(part="a", lam=lam, sigma=sigma, b=float(b), d=1,
                                 kappa_lemma=float(kl), r_slow=float(r_slow),
                                 kappa_obs=float(kobs), obs_over_lemma=float(kobs / kl),
                                 tightness=float(tight), fd_vs_analytic_abs=err,
                                 cell_peclet=float(abs(b) * h / sigma ** 2)))
    out.extend(rows)


# ---------------------------------------------------------------------------
# (b)/(c) 2d finite differences
# ---------------------------------------------------------------------------
def solve_2d_fd(lam, sigma, drift_fn, L, n, bc_fn):
    """T w = 0 on [-L,L]^2 with Dirichlet data bc_fn on the boundary.

    Central differences for the diffusion, upwind for the advection so the
    scheme stays monotone at the cell Peclet numbers reached here.
    """
    h = 2.0 * L / (n + 1)
    g = -L + h * np.arange(1, n + 1)
    X, Y = np.meshgrid(g, g, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], 1)
    b = drift_fn(P)                                  # (n^2, 2)
    s2 = sigma ** 2
    N = n * n
    idx = lambda i, j: i * n + j

    rows, cols, vals = [], [], []
    rhs = np.zeros(N)
    bx, by = b[:, 0].reshape(n, n), b[:, 1].reshape(n, n)

    for i in range(n):
        for j in range(n):
            k = idx(i, j)
            diag = lam + 2.0 * s2 / h ** 2
            nb = {}
            # diffusion
            for (di, dj) in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb[(di, dj)] = nb.get((di, dj), 0.0) - 0.5 * s2 / h ** 2
            # Upwind advection for -b.grad v.  A positive b_x means the solution
            # depends on values DOWNSTREAM (east): the bounded solution of
            # lam v - v_x = L is v(x) = int_x^inf e^{-lam(s-x)} L(s) ds.  So the
            # b_x > 0 part goes on the east neighbour.  Putting it on the west
            # instead solves the problem with drift -b -- invisible for a
            # symmetric constant drift, but not for a state-dependent one.
            bxx, byy = bx[i, j], by[i, j]
            if bxx > 0:
                diag += bxx / h
                nb[(1, 0)] = nb.get((1, 0), 0.0) - bxx / h
            else:
                diag -= bxx / h
                nb[(-1, 0)] = nb.get((-1, 0), 0.0) + bxx / h
            if byy > 0:
                diag += byy / h
                nb[(0, 1)] = nb.get((0, 1), 0.0) - byy / h
            else:
                diag -= byy / h
                nb[(0, -1)] = nb.get((0, -1), 0.0) + byy / h

            rows.append(k); cols.append(k); vals.append(diag)
            for (di, dj), c in nb.items():
                ii, jj = i + di, j + dj
                if 0 <= ii < n and 0 <= jj < n:
                    rows.append(k); cols.append(idx(ii, jj)); vals.append(c)
                else:
                    px = -L + h * (ii + 1)
                    py = -L + h * (jj + 1)
                    rhs[k] -= c * bc_fn(np.array([[px, py]]))[0]

    A = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
    w = spla.spsolve(A, rhs)
    dist = np.minimum(L - np.abs(X), L - np.abs(Y)).ravel()
    return P, w, dist, h


def part_b(args, out):
    print()
    print("=" * 92)
    print("(b) 2d cube, constant drift: how much slack is the sqrt(d)?")
    print("=" * 92)
    print(f"{'lam':>6}{'sigma':>7}{'|b|':>7}{'kappa':>10}{'kappa_d':>10}"
          f"{'kappa_obs':>11}{'kappa_deep':>11}{'deep/kappa':>11}{'tightness':>11}")
    seen = set()
    for lam in args.lams:
        for sigma in args.sigmas:
            for bm in sorted({abs(x) for x in args.drifts if x != 0}):
                key = (lam, sigma, bm)
                if key in seen:
                    continue
                seen.add(key)
                bvec = np.array([bm, 0.0])
                drift = lambda P, v=bvec: np.broadcast_to(v, P.shape).copy()
                P, w, dist, h = solve_2d_fd(lam, sigma, drift, args.L2d, args.n2d,
                                            lambda Q: np.ones(len(Q)))
                kl = kappa_lemma(bm, sigma ** 2, lam)
                kd = kl / np.sqrt(2)                    # d = 2
                kobs = observed_rate(dist, w)
                kdeep = deepest_rate(dist, w)
                tight = bound_tightness(dist, w, kd, d=2)
                print(f"{lam:>6g}{sigma:>7g}{bm:>7g}{kl:>10.4f}{kd:>10.4f}"
                      f"{kobs:>11.4f}{kdeep:>11.4f}{kdeep/kl:>11.3f}{tight:>11.4f}")
                out.append(dict(part="b", lam=lam, sigma=sigma, b=float(bm), d=2,
                                kappa_lemma=float(kl), kappa_d=float(kd),
                                kappa_obs=float(kobs), kappa_deep=float(kdeep),
                                deep_over_kappa=float(kdeep / kl),
                                deep_over_kappa_d=float(kdeep / kd),
                                tightness=float(tight)))


def part_c(args, out):
    from pinnpi import LQR
    print()
    print("=" * 92)
    print("(c) 2d LQR closed-loop drift b(x) = (A - B K*) x  (dissipative, inward)")
    print("=" * 92)
    print(f"{'lam':>6}{'sigma':>7}{'B_D':>8}{'kappa_d':>10}{'kap_diff':>10}"
          f"{'kappa_deep':>11}{'deep/kappa_d':>13}{'deep/kap_diff':>14}{'tightness':>11}")
    for lam in args.lams:
        for sigma in args.sigmas:
            p = LQR(d=2, lam=lam, sigma0=sigma, seed=0, device="cpu")
            p.set_umax_for(args.L2d)
            Acl = p.A_np - p.B_np @ p.Kstar_np          # Hurwitz: drift points inward
            drift = lambda P, M=Acl: P @ M.T
            P, w, dist, h = solve_2d_fd(lam, sigma, drift, args.L2d, args.n2d,
                                        lambda Q: np.ones(len(Q)))
            c = p.constants(args.L2d, 1.0)
            kd, kdiff = c["kappa_d"], c["kappa_diffusive"]
            kobs = observed_rate(dist, w)
            kdeep = deepest_rate(dist, w)
            tight = bound_tightness(dist, w, kd, d=2)
            # profile kept for the figure
            nb_ = 40
            edges = np.linspace(0, dist.max(), nb_ + 1)
            b_i = np.clip(np.digitize(dist, edges[1:-1]), 0, nb_ - 1)
            prof = np.full(nb_, np.nan)
            for q in range(nb_):
                m = b_i == q
                if m.any():
                    prof[q] = float(np.max(np.abs(w[m])))
            ctr = 0.5 * (edges[:-1] + edges[1:])
            print(f"{lam:>6g}{sigma:>7g}{c['B_D']:>8.2f}{kd:>10.4f}{kdiff:>10.4f}"
                  f"{kdeep:>11.4f}{kdeep/kd:>13.2f}{kdeep/kdiff:>14.3f}{tight:>11.3f}")
            out.append(dict(part="c", lam=lam, sigma=sigma, d=2, B_D=c["B_D"],
                            kappa_d=kd, kappa_diffusive=kdiff, kappa_obs=float(kobs),
                            kappa_deep=float(kdeep),
                            deep_over_kappa_d=float(kdeep / kd),
                            deep_over_diffusive=float(kdeep / kdiff),
                            tightness=float(tight),
                            profile_dist=ctr.tolist(), profile=prof.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["a", "b", "c"])
    ap.add_argument("--lams", type=float, nargs="+", default=[0.5, 2.0])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--drifts", type=float, nargs="+", default=[-1.0, 0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--L1d", type=float, default=6.0)
    ap.add_argument("--n1d", type=int, default=4000)
    ap.add_argument("--L2d", type=float, default=4.0)
    ap.add_argument("--n2d", type=int, default=220)
    ap.add_argument("--tag", default="fd")
    args = ap.parse_args()

    out = []
    if "a" in args.parts:
        part_a(args, out)
    if "b" in args.parts:
        part_b(args, out)
    if "c" in args.parts:
        part_c(args, out)

    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(d, exist_ok=True)
    fn = os.path.join(d, f"e1a_{args.tag}.json")
    with open(fn, "w") as f:
        json.dump(out, f)
    print(f"\nwrote {fn}")


if __name__ == "__main__":
    main()
