#!/usr/bin/env bash
# Second ablation: the user's own robot and arm settings (Isaac Franka Robotiq variant, stiff gains, gravity on,
# 32/1 solver) with the joint-position checkpoint, inside the reference harness. Each condition reverts one harness
# piece to the user's original; all_orig reverts all five (= the original failing setup). N episodes each (default 5).
#   ./ablation2.sh                    # all conditions
#   ./ablation2.sh h_no_extcam h_base # only these
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
N="${N:-5}"
BASE=(--match-reference --actions position --robot-model stage --arm-gains orig --gravity on --solver orig)
declare -A COND=(
  [h_base]="--ref-ext-cam"
  [h_no_extcam]=""
  [h_no_wristcam]="--ref-ext-cam --wrist-cam-source stage"
  [h_no_gripper]="--ref-ext-cam --gripper stage"
  [h_no_physics]="--ref-ext-cam --physics-hz 60"
  [h_no_openloop]="--ref-ext-cam --open-loop 8"
  [h_all_orig]="--wrist-cam-source stage --gripper stage --physics-hz 60 --open-loop 8"
)
ORDER=(h_base h_no_extcam h_no_wristcam h_no_gripper h_no_physics h_no_openloop h_all_orig)
[ $# -gt 0 ] && ORDER=("$@")
for c in "${ORDER[@]}"; do
  echo "=== $c: ${COND[$c]}"
  # shellcheck disable=SC2086
  ./run_batch.sh "abl2_$c" "$N" "${BASE[@]}" ${COND[$c]}
done
