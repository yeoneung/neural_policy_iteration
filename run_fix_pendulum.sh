#!/usr/bin/env bash
# Interventions against the policy-iteration degradation on the pendulum
# (Section 7.6).  Baselines already on disk: q5_pend_final (plain Howard,
# Ltr=1.5, peak 0.98 -> erodes to 0.6-0.7, period-2 cycle) and
# q5_pend_ema025 (weight-EMA 0.25, hovers ~0.9).
#
#   anchor   rollout-anchored evaluation: pin v at interior points to the
#            MC value of the frozen policy (model-only)
#   invn     Cesaro (1/n) averaging of the frozen surrogate
#   growth   training buffer grows linearly with the iteration, as the
#            closed estimate prescribes
set -u
PY="${PYTHON:-python}"
cd "$(dirname "$0")"
mkdir -p results logs

run () {
  local name=$1; shift
  echo "=== $name ==="
  "$PY" -u exp/q5_nonlinear.py --env pendulum --modes pi --seeds 0 1 2 \
      --Ltr 1.5 --track-iters "$@" --tag "$name" 2>&1 | tee "logs/$name.log"
}

run fix_anchor       --anchor rollout --anchor-weight 1.0
run fix_invn         --ema-schedule invn
run fix_anchor_invn  --anchor rollout --anchor-weight 1.0 --ema-schedule invn
run fix_growth       --ltr-growth 0.06
echo "=== all done ==="
