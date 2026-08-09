#!/usr/bin/env bash
# Second wave, after fixing the rollout clip box (policy_value_mc must clip at
# 3 x Lev, the closed-loop convention, not 3 x Ltr -- the wider clip probed the
# policy far outside the training box and biased every estimate low).
#   fix2_anchor          rollout-anchored evaluation, corrected targets
#   fix2_accept          rollout-monitored acceptance (modified PI)
#   fix2_anchor_accept   both; expected: jump to ~1 at update 1, then flat
#   fix2_aia             anchor + Cesaro damping + acceptance
#   fix2_anchor_accept20 winner's long-horizon check, 20 updates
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

run fix2_anchor          --anchor rollout --anchor-weight 1.0
run fix2_accept          --accept rollout
run fix2_anchor_accept   --accept rollout --anchor rollout --anchor-weight 1.0
run fix2_aia             --accept rollout --anchor rollout --anchor-weight 1.0 \
                         --ema-schedule invn
run fix2_anchor_accept20 --accept rollout --anchor rollout --anchor-weight 1.0 \
                         --outer-iters 20
echo "=== all done ==="
