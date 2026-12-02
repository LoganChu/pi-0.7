#!/usr/bin/env bash
# Leave-one-out ablation of the Isaac Lab-Arena reference setup with the joint-position checkpoint on the server.
# Each condition reverts one factor to the user's original stage setting; N episodes per condition (default 5).
#   ./ablation.sh                 # all jointpos conditions
#   ./ablation.sh no_mount full   # only these
# The joint-velocity condition needs the pi05_droid server: ./run_batch.sh abl_no_ckpt 5 $BASE_VEL (see below).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
N="${N:-5}"
BASE=(--match-reference --ref-ext-cam --actions position)
declare -A COND=(
  [full]=""
  [no_gains]="--arm-gains orig"
  [no_gravity]="--gravity on"
  [no_solver]="--solver orig"
  [no_arm]="--arm-gains orig --gravity on --solver orig"
  [no_mount]="--robot-model stage"
)
ORDER=(full no_gains no_gravity no_solver no_arm no_mount)
[ $# -gt 0 ] && ORDER=("$@")
for c in "${ORDER[@]}"; do
  echo "=== $c: ${COND[$c]}"
  # shellcheck disable=SC2086
  ./run_batch.sh "abl_$c" "$N" "${BASE[@]}" ${COND[$c]}
done
# Joint-velocity checkpoint (pi05_droid server), run separately:
#   ./run_batch.sh abl_no_ckpt 5 --match-reference --ref-ext-cam --actions velocity --open-loop 8
