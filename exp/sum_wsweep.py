"""Summarize the theta_dot-only training-box sweep.

The pendulum angle is 2*pi-periodic, so widening the theta side of the training
box re-samples states the network has already seen; only the theta_dot side is a
genuine buffer.  This tabulates what happens when the two are separated.
"""
import glob, json, os, re, sys
import numpy as np

rows = []
for fn in sorted(glob.glob("results/q5_wsweep_k*.jsonl")):
    k = float(re.search(r"_k([\d.]+)\.jsonl", fn).group(1))
    for line in open(fn):
        if line.strip():
            r = json.loads(line); r["k"] = k; rows.append(r)
if not rows:
    sys.exit("no results yet")

def agg(v):
    a = np.asarray(v, float)
    return a.mean(), (a.std(ddof=1) / np.sqrt(a.size) if a.size > 1 else 0.0)

ks = sorted({r["k"] for r in rows})
print(f"{'k(th_dot)':>9s} {'box th_dot':>10s} {'n':>2s} "
      f"{'relL2 err':>18s} {'gap_closed':>16s} {'return':>16s} {'p_inf':>10s}")
for k in ks:
    g = [r for r in rows if r["k"] == k]
    e, es = agg([r["value_err"]["rel_l2"] for r in g])
    c, cs = agg([r["gap_closed"] for r in g])
    q, qs = agg([r["cl_learned"]["return"] for r in g])
    p, _ = agg([r["p_inf"] for r in g])
    print(f"{k:9.1f} {np.pi*k*g[0]['Ltr']:10.2f} {len(g):2d} "
          f"{e:9.3f} +-{es:6.3f} {c:8.3f} +-{cs:5.3f} "
          f"{q:8.2f} +-{qs:5.2f} {p:10.2e}")
z, _ = agg([r["cl_zero"]["return"] for r in rows])
gr, _ = agg([r["cl_grid"]["return"] for r in rows])
print(f"\ncalibration: zero control {z:.2f}   grid-optimal {gr:.2f}")
