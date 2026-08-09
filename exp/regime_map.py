"""Where does a training buffer actually buy anything?

Sections 7.2 measures, on the benchmark parameters, that the boundary influence
is already negligible at zero buffer -- so widening the training domain cannot
help.  That is a statement about one corner of parameter space, and it would be
cherry-picking either to present it as universal or to go hunting for a corner
where the buffer wins and show only that.

This script maps the crossover instead, with finite differences and no neural
network, so the PINN sweep afterwards is a *prediction test* rather than a
search.  For each configuration it solves

    lam w - 0.5 sigma^2 Lap w - b_cl(x).grad w = 0  on [-L,L]^2,   w = 1 on the
    boundary,

with b_cl(x) = (A - B K*) x the closed-loop drift, and reports

    ell_6  = distance over which the boundary influence falls to 1e-6,

against the domain half-width.  A buffer can only matter where ell_6 is an
appreciable fraction of the domain.

The controlling quantities are the noise level sigma_0, the discount lambda, and
the closed-loop dissipativity

    mu = -lambda_max( (A_cl + A_cl') / 2 ),

which is what the estimate's worst case is really about.  LQR always stabilizes,
so reaching small mu needs both a weak open loop (`beta`) and weak control
authority (`b_scale`); mu is reported rather than the knobs, since it is the
physically meaningful axis.

Usage:
    python exp/regime_map.py --lams 0.5 2.0 --sigmas 0.25 0.5 1.0 2.0 \\
        --betas 1.0 0.3 0.1 --bscales 1.0 0.3 0.1
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import scipy.sparse.linalg as spla

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from pinnpi import LQR

_spec = importlib.util.spec_from_file_location(
    "e1a", os.path.join(_HERE, "e1a_attenuation.py"))
e1a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e1a)

THRESH = 1e-6


_spec0 = importlib.util.spec_from_file_location(
    "e0", os.path.join(_HERE, "e0_reference.py"))
e0 = importlib.util.module_from_spec(_spec0)
_spec0.loader.exec_module(e0)


def solve_probe(lam, sigma, Acl, L, n):
    """Homogeneous equation on [-L,L]^2 with unit Dirichlet data.

    Uses the vectorized assembly of e0_reference rather than the per-cell loop
    of e1a_attenuation: the loop costs n^2 Python iterations, which makes the
    resolutions needed to keep the cell Peclet number below one impractical.
    """
    X, Y, h = e0.build_grid(L, n)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    b = P @ Acl.T
    M, coefs = e0.assemble(lam, sigma, b[:, 0].reshape(n, n),
                           b[:, 1].reshape(n, n), h, n)
    ones = {k: np.ones(n) for k in ("w", "e", "s", "n")}
    w = spla.spsolve(M, e0.boundary_rhs(coefs, ones, n))
    dist = np.minimum(L - np.abs(X), L - np.abs(Y)).ravel()
    return P, w, dist, h


def profile(lam, sigma, Acl, L, n, nbins=60):
    P, w, dist, h = solve_probe(lam, sigma, Acl, L, n)
    edges = np.linspace(0.0, dist.max(), nbins + 1)
    bi = np.clip(np.digitize(dist, edges[1:-1]), 0, nbins - 1)
    prof = np.array([np.max(np.abs(w[bi == q])) if (bi == q).any() else np.nan
                     for q in range(nbins)])
    return 0.5 * (edges[:-1] + edges[1:]), prof, h


def ell(centers, prof, thresh=THRESH):
    ok = np.isfinite(prof)
    below = np.where(ok & (prof < thresh))[0]
    return float(centers[below[0]]) if len(below) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=float, nargs="+", default=[0.5, 2.0])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--betas", type=float, nargs="+", default=[1.0, 0.3, 0.1])
    ap.add_argument("--bscales", type=float, nargs="+", default=[1.0, 0.3, 0.1])
    ap.add_argument("--L", type=float, default=4.0)
    ap.add_argument("--Lev", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="regime_map")
    args = ap.parse_args()

    rows = []
    print(f"domain half-width L = {args.L}, evaluation half-width = {args.Lev}")
    print(f"{'lam':>5}{'sig':>6}{'beta':>6}{'bscl':>6}{'mu_cl':>8}{'Pe':>7}"
          f"{'kap_d':>8}{'l6_bound':>10}{'l6':>8}{'ratio':>8}  buffer?")
    for lam in args.lams:
        for sig in args.sigmas:
            for beta in args.betas:
                for bs in args.bscales:
                    p = LQR(d=2, lam=lam, sigma0=sig, beta=beta, b_scale=bs,
                            seed=args.seed, device="cpu")
                    p.set_umax_for(args.L)
                    Acl = p.A_np - p.B_np @ p.Kstar_np
                    mu = float(-np.max(np.linalg.eigvalsh((Acl + Acl.T) / 2)))
                    ctr, prof, h = profile(lam, sig, Acl, args.L, args.n)
                    l6 = ell(ctr, prof)
                    kd = p.constants(args.L, args.Lev)["kappa_d"]
                    l6b = float(np.log(1 / THRESH) / kd)
                    pe = float(np.abs(Acl).sum() * args.L * h / sig ** 2)
                    # a buffer helps only if the influence is still appreciable
                    # at the evaluation domain, i.e. ell_6 exceeds the gap
                    # between the evaluation domain and the training boundary
                    helps = (not np.isfinite(l6)) or l6 > (args.L - args.Lev) * 0.25
                    print(f"{lam:>5g}{sig:>6g}{beta:>6g}{bs:>6g}{mu:>8.3f}{pe:>7.2f}"
                          f"{kd:>8.4f}{l6b:>10.1f}"
                          f"{l6:>8.3f}{l6b / l6 if l6 == l6 else float('nan'):>8.0f}"
                          f"  {'YES' if helps else 'no'}", flush=True)
                    rows.append(dict(lam=lam, sigma0=sig, beta=beta, b_scale=bs,
                                     mu_closedloop=mu, cell_peclet=pe, kappa_d=kd,
                                     ell6_bound=l6b, ell6=l6,
                                     ratio=(l6b / l6) if l6 == l6 else None,
                                     buffer_helps=bool(helps), L=args.L,
                                     Lev=args.Lev, n=args.n,
                                     profile_dist=ctr.tolist(),
                                     profile=[None if not np.isfinite(v) else float(v)
                                              for v in prof]))

    out = os.path.join(os.path.dirname(_HERE), "results", f"{args.tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"))
    n_yes = sum(r["buffer_helps"] for r in rows)
    print(f"\n{n_yes}/{len(rows)} configurations where a buffer could matter")
    if n_yes:
        print("candidates (largest ell_6 first):")
        cand = sorted([r for r in rows if r["buffer_helps"]],
                      key=lambda r: -(r["ell6"] if r["ell6"] == r["ell6"] else 1e9))
        for r in cand[:8]:
            print(f"  lam={r['lam']:g} sigma={r['sigma0']:g} beta={r['beta']:g} "
                  f"b_scale={r['b_scale']:g} mu={r['mu_closedloop']:.3f} "
                  f"ell_6={r['ell6']:.3f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
