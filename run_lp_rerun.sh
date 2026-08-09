#!/usr/bin/env bash
# L^p-residual reruns for main_Lp_residual_full.tex: identical seeds/args to the
# original run_all.sh grids, plus the p_hat = |D|^{1/p}(mean|r|^p)^{1/p} logging
# (p = d+1).  Fresh tags (*_lp) so the original jsonl files are left untouched.
set -u
PY="${PYTHON:-python}"
cd "$(dirname "$0")"
mkdir -p results logs

run () {
  local name=$1; shift
  echo "=== $name ($(date +%H:%M:%S)) ==="
  "$PY" -u "$@" 2>&1 | tee "logs/$name.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "!! $name FAILED (exit $rc)"; fi
}

# 1) tab:recursion + fig e2_recursion_lp (a),(b)
run q2_residual_lp exp/e2_recursion.py --sweep residual --d 5 --lam 0.5 \
    --seeds 0 1 2 --inner-grid 100 250 600 1500 3500 --outer-iters 12 --tag main_lp

# 2) tab:scaling
run q4_scaling_lp exp/q4_highdim.py --mode scaling --dims 2 5 10 20 50 \
    --seeds 0 1 2 --inner-steps 1200 --outer-iters 10 --tag main_lp

# 3) fig e1_buffer_decay_lp
run e1_predict_lo_lp exp/e1_buffer.py --d 2 --lam 0.5 --sigma0 0.25 --seeds 0 1 2 \
    --rho 0 0.5 1.0 2.0 3.0 --match-density --n-colloc 4096 --max-colloc 65536 \
    --inner-steps 2000 --outer-iters 8 --tag predict_lo_lp
run e1_predict_hi_lp exp/e1_buffer.py --d 2 --lam 0.5 --sigma0 1.0 --seeds 0 1 2 \
    --rho 0 0.5 1.0 2.0 3.0 --match-density --n-colloc 4096 --max-colloc 65536 \
    --inner-steps 2000 --outer-iters 8 --tag predict_hi_lp

# 4) d=10 lever configs quoted in the Q4 lever paragraph
#    (L2.0/it1200 is the d=10 row of the scaling grid above)
run d10_L2.0_it4000_lp exp/q4_highdim.py --mode scaling --dims 10 \
    --seeds 0 1 2 --Ltr 2.0 --inner-steps 4000 --outer-iters 10 \
    --tag lever_L2.0_it4000_lp
run d10_L1.25_it1200_lp exp/q4_highdim.py --mode scaling --dims 10 \
    --seeds 0 1 2 --Ltr 1.25 --inner-steps 1200 --outer-iters 10 \
    --tag lever_L1.25_it1200_lp
run d10_L1.25_it4000_lp exp/q4_highdim.py --mode scaling --dims 10 \
    --seeds 0 1 2 --Ltr 1.25 --inner-steps 4000 --outer-iters 10 \
    --tag lever_L1.25_it4000_lp

echo "=== lp reruns complete ($(date +%H:%M:%S)) ==="
