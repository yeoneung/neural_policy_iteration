"""Aggregate the pendulum diagnostic sweeps.

Two sweeps feed this:

  q5_diag_L*_it*.jsonl   uniform training box (both coordinates) x budget
  q5_wsweep_k*.jsonl     theta_dot side only, theta held at [-pi, pi]

The second exists because the angle is 2*pi-periodic: widening it re-samples
states the network has already seen, so a uniform sweep confounds a genuine
buffer in theta_dot with a no-op in theta.
"""
import glob, json, re
import numpy as np


def load(pat, key):
    out = []
    for fn in sorted(glob.glob(pat)):
        m = key(fn)
        if m is None:
            continue
        for line in open(fn):
            if line.strip():
                r = json.loads(line); r["_key"] = m; out.append(r)
    return out


def agg(v):
    a = np.asarray(v, float)
    return a.mean(), (a.std(ddof=1) / np.sqrt(a.size) if a.size > 1 else 0.0)


def table(rows, klabel, boxfn):
    if not rows:
        print("  (no data)"); return
    print(f"  {klabel:>16s} {'th_dot box':>10s} {'n':>2s} {'rel-L2':>15s} "
          f"{'gap_closed':>15s} {'return':>15s} {'p_inf':>9s}")
    for k in sorted({r["_key"] for r in rows}):
        g = [r for r in rows if r["_key"] == k]
        e, es = agg([r["value_err"]["rel_l2"] for r in g])
        c, cs = agg([r["gap_closed"] for r in g])
        q, qs = agg([r["cl_learned"]["return"] for r in g])
        p, _ = agg([r["p_inf"] for r in g])
        print(f"  {str(k):>16s} {boxfn(k, g[0]):10.2f} {len(g):2d} "
              f"{e:7.3f} +-{es:5.3f} {c:7.3f} +-{cs:5.3f} "
              f"{q:7.2f} +-{qs:5.2f} {p:9.2e}")
    z, _ = agg([r["cl_zero"]["return"] for r in rows])
    gr, _ = agg([r["cl_grid"]["return"] for r in rows])
    print(f"  calibration: zero control {z:.2f}   grid-optimal {gr:.2f}")


print("uniform box x budget  (theta and theta_dot scaled together)")
d = load("results/q5_diag_L*_it*.jsonl",
         lambda fn: (lambda m: (float(m.group(1)), int(m.group(2))) if m else None)(
             re.search(r"_L([\d.]+)_it(\d+)\.jsonl", fn)))
table(d, "(L_tr, steps)", lambda k, r: np.pi * k[0])

print("\ntheta_dot only  (theta held at [-pi, pi], budget fixed at 12k)")
w = load("results/q5_wsweep_k*.jsonl",
         lambda fn: (lambda m: float(m.group(1)) if m else None)(
             re.search(r"_k([\d.]+)\.jsonl", fn)))
table(w, "theta_dot scale", lambda k, r: np.pi * k * r["Ltr"])
print("\n(the FD reference grid covers theta_dot in [-7.97, 7.97] = +-2.54 pi)")
