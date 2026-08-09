#!/usr/bin/env bash
# Full experiment sequence for the redesigned Section 7.
#
#   ./run_all.sh smoke     one tiny run of each script, to catch breakage before
#                          committing hours of GPU time
#   ./run_all.sh full      the grids that produce the figures
#
# Everything appends to results/*.jsonl and is safe to re-run; delete the file
# first if you want a clean sweep.

set -u
PY="${PYTHON:-python}"
cd "$(dirname "$0")"
mkdir -p results logs

run () {                      # run <name> <args...>
  local name=$1; shift
  echo "=== $name ==="
  "$PY" -u "$@" 2>&1 | tee "logs/$name.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "!! $name FAILED (exit $rc)"; return "$rc"; fi
}

MODE=${1:-smoke}

if [ "$MODE" = "smoke" ]; then
  # one run each, tiny budget: syntax, shapes, metrics, logging
  run smoke_e1 exp/e1_buffer.py --d 2 --lam 0.5 --sigma0 0.25 --seeds 0 \
      --rho 0 1.0 --inner-grid 100 --outer-iters 2 --n-colloc 2048 \
      --eval-n 20000 --residual-n 8192 --tag smoke
  run smoke_e1bc exp/e1_buffer.py --d 2 --lam 0.5 --sigma0 0.25 --seeds 0 \
      --rho 1.0 --bc-ablation --inner-grid 100 --outer-iters 2 \
      --n-colloc 2048 --eval-n 20000 --residual-n 8192 --tag smokebc
  run smoke_e2r exp/e2_recursion.py --sweep residual --d 5 --lam 0.5 --seeds 0 \
      --inner-grid 100 --outer-iters 3 --n-colloc 2048 --eval-n 20000 \
      --residual-n 8192 --tag smoke
  run smoke_e2g exp/e2_recursion.py --sweep gamma --d 5 --lam 0.5 --seeds 0 \
      --r-scales 1.0 0.1 --inner-steps 100 --outer-iters 3 --n-colloc 2048 \
      --eval-n 20000 --residual-n 8192 --tag smoke
  run smoke_q3 exp/q3_pi_vs_direct.py --dims 5 --seeds 0 --inner-steps 100 \
      --outer-iters 3 --n-colloc 2048 --eval-n 20000 --residual-n 8192 --tag smoke
  run smoke_q4s exp/q4_highdim.py --mode scaling --dims 5 --seeds 0 \
      --inner-steps 100 --outer-iters 3 --n-colloc 2048 --eval-n 20000 \
      --residual-n 8192 --tag smoke
  run smoke_q4a exp/q4_highdim.py --mode ansatz --dims 5 --seeds 0 \
      --inner-steps 100 --outer-iters 3 --n-colloc 2048 --eval-n 20000 \
      --residual-n 8192 --tag smoke
  echo "=== smoke complete ==="
  exit 0
fi

if [ "$MODE" = "diag" ]; then
  # Two diagnostics, prompted by the d=10 lever result: shrinking the training
  # box and raising the budget together improved the LQR error at d=10 by a
  # factor of 38, from 3.1e-1 to 8.3e-3.  Both settings were also the ones used
  # for the failing runs elsewhere.
  #
  # (1) Pendulum.  Training box x budget.  --Ltr scales the training box only;
  #     the evaluation domain is fixed by --Lev, so the sweep is comparable.
  #     Note that theta is 2pi-periodic while the surrogate is not told so: at
  #     Ltr = 2 the training box covers two periods, which is redundant rather
  #     than informative, and is included only to bracket the trend.
  for L in 1.0 1.5 2.0; do
    for IT in 1200 4000; do
      run "q5pend_L${L}_it${IT}" exp/q5_nonlinear.py --env pendulum --modes pi           --seeds 0 1 2 --Ltr "$L" --Lev 0.6 --inner-steps "$IT"           --outer-iters 10 --tag "diag_L${L}_it${IT}"
    done
  done
  # (2) d = 50 with the lever that worked at d = 10.  L = 2.0 / 1200 steps is
  #     already measured (4.3e-1) by q4_scaling, so only the improved settings
  #     are run here.
  for IT in 1200 4000; do
    run "d50_L1.25_it${IT}" exp/q4_highdim.py --mode scaling --dims 50         --seeds 0 1 2 --Ltr 1.25 --inner-steps "$IT" --outer-iters 10         --tag "lever50_it${IT}"
  done
  echo "=== diagnostics complete ==="
  exit 0
fi

if [ "$MODE" = "gamma2" ]; then
  # Re-measure the contraction with a longer decay phase.  At the budget used in
  # Section 7.3 the gradient error reaches its floor after one or two policy
  # iterations, so only one or two ratios are available above the floor and the
  # exponent cannot be estimated precisely.  A larger inner budget lowers the
  # floor and lengthens the geometric phase; the r_scale grid is thinned to keep
  # the cost bounded, since what matters is the trend across theta_D.
  run q2_gamma_long exp/e2_recursion.py --sweep gamma --d 5 --lam 0.5       --seeds 0 1 2 --r-scales 4.0 1.0 0.25 0.05 --inner-steps 3000       --outer-iters 16 --tag long
  echo "=== long-decay contraction sweep complete ==="
  exit 0
fi

if [ "$MODE" = "extra" ]; then
  # (1) Does the PI-vs-direct conclusion depend on the function class?  Repeat
  # the comparison with the quadratic ansatz.  If PI still wins, the advantage
  # belongs to the training structure and not to the architecture.
  run q3_quad exp/q3_pi_vs_direct.py --dims 2 5 10 --seeds 0 1 2       --net quadplusnn --inner-steps 1200 --outer-iters 10 --tag quadansatz
  # (2) Is the d=10 accuracy a limit of the method or of the budget?  The buffer
  # study showed a wide training domain buys nothing, which licenses shrinking
  # it: at d=10 going from L=2 to L=1.25 raises the collocation density by
  # (2/1.25)^10 ~ 100.  Crossed with the optimizer budget.
  for L in 1.25 2.0; do
    for IT in 1200 4000; do
      run "d10_L${L}_it${IT}" exp/q4_highdim.py --mode scaling --dims 10           --seeds 0 1 2 --Ltr "$L" --inner-steps "$IT" --outer-iters 10           --tag "lever_L${L}_it${IT}"
    done
  done
  echo "=== extra experiments complete ==="
  exit 0
fi

if [ "$MODE" = "q5" ]; then
  # Nonlinear benchmarks.  These are the only ones where the compact action set
  # is active (the pendulum's torque limit binds at ~98% of the domain), and the
  # pendulum additionally has a grid reference validated to ~0.6%, so the value
  # error of the surrogate can be measured rather than inferred from return.
  run q5_pendulum exp/q5_nonlinear.py --env pendulum --modes pi direct \
      --seeds 0 1 2 --Ltr 1.0 --Lev 0.6 --inner-steps 1200 --outer-iters 10 \
      --tag main
  run q5_quad2d exp/q5_nonlinear.py --env quad2d --modes pi direct \
      --seeds 0 1 2 --Ltr 1.0 --Lev 0.6 --inner-steps 1200 --outer-iters 10 \
      --tag main
  echo "=== nonlinear benchmarks complete ==="
  exit 0
fi

if [ "$MODE" = "predict" ]; then
  # Prediction test for Q1.  The finite-difference regime map (regime_map.py,
  # results/regime_map_n800.json) says that for this system, holding everything
  # fixed except the noise level,
  #
  #   sigma_0 = 0.25 -> ell_6 = 0.23  -> a buffer should NOT help
  #   sigma_0 = 1.0  -> ell_6 = 3.23  -> a buffer SHOULD help
  #
  # because the evaluation domain sits 3 units inside the training boundary.
  # Running the same buffer sweep at both noise levels therefore tests a
  # prediction made in advance rather than searching for a regime where the
  # buffer wins.  Both are reported whatever the outcome.
  run e1_predict_lo exp/e1_buffer.py --d 2 --lam 0.5 --sigma0 0.25 --seeds 0 1 2 \
      --rho 0 0.5 1.0 2.0 3.0 --match-density --n-colloc 4096 --max-colloc 65536 \
      --inner-steps 2000 --outer-iters 8 --tag predict_lo
  run e1_predict_hi exp/e1_buffer.py --d 2 --lam 0.5 --sigma0 1.0 --seeds 0 1 2 \
      --rho 0 0.5 1.0 2.0 3.0 --match-density --n-colloc 4096 --max-colloc 65536 \
      --inner-steps 2000 --outer-iters 8 --tag predict_hi
  echo "=== prediction test complete ==="
  exit 0
fi

if [ "$MODE" = "prio" ]; then
  # Highest-value first, so the three figures that carry the argument exist
  # before the long tail runs:
  #   q3        -- why policy iteration at all (only smoke evidence so far)
  #   q4_ansatz -- how much of the previous high-dimensional accuracy came from
  #                the solution-specific ansatz; the most exposed claim
  #   q2_*      -- the error recursion and the gamma < 1 threshold
  run q3 exp/q3_pi_vs_direct.py --dims 2 5 10 --seeds 0 1 2 \
      --inner-steps 1200 --outer-iters 10 --tag main
  run q4_ansatz exp/q4_highdim.py --mode ansatz --dims 10 50 --seeds 0 1 2 \
      --inner-steps 1200 --outer-iters 10 --tag main
  run q2_residual exp/e2_recursion.py --sweep residual --d 5 --lam 0.5 \
      --seeds 0 1 2 --inner-grid 100 250 600 1500 3500 --outer-iters 12 --tag main
  run q2_gamma exp/e2_recursion.py --sweep gamma --d 5 --lam 0.5 --seeds 0 1 2 \
      --r-scales 4.0 2.0 1.0 0.5 0.25 0.1 0.05 --inner-steps 1200 \
      --outer-iters 12 --tag main
  echo "=== priority grids complete ==="
  exit 0
fi

# ---------------------------------------------------------------- full grids
# Q2: the error recursion.  Residual sweep gives the geometric decay and the
# floor; the r_scale sweep moves theta_D = ||B||/(2 lambda_min(R)) across the
# gamma = 1 threshold.
run q2_residual exp/e2_recursion.py --sweep residual --d 5 --lam 0.5 \
    --seeds 0 1 2 --inner-grid 100 250 600 1500 3500 --outer-iters 12 --tag main
run q2_gamma exp/e2_recursion.py --sweep gamma --d 5 --lam 0.5 --seeds 0 1 2 \
    --r-scales 4.0 2.0 1.0 0.5 0.25 0.1 0.05 --inner-steps 1200 \
    --outer-iters 12 --tag main

# Q3: policy iteration versus direct nonlinear-HJB minimization, matched budget.
run q3 exp/q3_pi_vs_direct.py --dims 2 5 10 --seeds 0 1 2 \
    --inner-steps 1200 --outer-iters 10 --tag main

# Q4: scaling with dimension, then the ansatz ablation.
run q4_scaling exp/q4_highdim.py --mode scaling --dims 2 5 10 20 50 \
    --seeds 0 1 2 --inner-steps 1200 --outer-iters 10 --tag main
run q4_ansatz exp/q4_highdim.py --mode ansatz --dims 10 50 --seeds 0 1 2 \
    --inner-steps 1200 --outer-iters 10 --tag main

# Q1 (PINN side): buffer x budget, plus the boundary-condition ablation.
run e1_budget exp/e1_buffer.py --d 2 --lam 0.5 --sigma0 0.25 --seeds 0 1 2 \
    --rho 0 0.5 1.0 2.0 --match-density --n-colloc 4096 --max-colloc 65536 \
    --inner-grid 300 800 2000 --outer-iters 8 --tag budget
run e1_bc exp/e1_buffer.py --d 2 --lam 0.5 --sigma0 0.25 --seeds 0 1 2 \
    --rho 0.5 1.0 2.0 --bc-ablation --match-density --n-colloc 4096 \
    --max-colloc 65536 --inner-steps 2000 --outer-iters 8 --tag bc

echo "=== all grids complete ==="
