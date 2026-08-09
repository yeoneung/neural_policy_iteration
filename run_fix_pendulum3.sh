#!/usr/bin/env bash
# Third wave: where does the multi-step monotone improvement live?
#   fix3_L1.5  anchored PI on the buffered box, tracking the per-update value
#              error -- the gap saturates at update 1, the value error should
#              keep contracting
#   fix3_L1.0  anchored PI on the base box, where one update was NOT enough
#              (peak 0.57 without the anchor): does the gap now climb
#              monotonically over updates?
set -u
PY="${PYTHON:-python}"
cd "$(dirname "$0")"
mkdir -p results logs

run () {
  local name=$1; shift
  echo "=== $name ==="
  "$PY" -u exp/q5_nonlinear.py --env pendulum --modes pi --seeds 0 1 2 \
      --track-iters --accept rollout --anchor rollout --anchor-weight 1.0 \
      "$@" --tag "$name" 2>&1 | tee "logs/$name.log"
}

run fix3_L1.5 --Ltr 1.5
run fix3_L1.0 --Ltr 1.0
echo "=== all done ==="
