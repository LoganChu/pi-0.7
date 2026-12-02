#!/usr/bin/env bash
# Prompt tests on the three-cube, two-bin stage, in the reference harness (NVIDIA's DROID robot, Arena's cameras).
# N episodes per prompt (default 5). POLICY=openpi (default; serve_droid.sh with the joint-position checkpoint)
# logs to logs/pt_<name>_<i>.log; POLICY=cosmos (serve_cosmos.sh, Cosmos3-Edge-Policy-DROID) to
# logs/pt_cosmos_<name>_<i>.log, and CFG=<scale> sets its CFG per request.
#   ./prompt_tests.sh                       # all prompts
#   ./prompt_tests.sh s_tower b_two         # only these
#   POLICY=cosmos ./prompt_tests.sh s_tower
# Both bins are the same magenta KLT. In the external camera, small_KLT (farther from the robot) is on the left and
# small_KLT_01 (nearer) is on the right.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
N="${N:-5}"
POLICY="${POLICY:-openpi}"
BASE=(--match-reference --ref-ext-cam --actions position --policy "$POLICY")
PREFIX=pt_
if [ "$POLICY" != openpi ]; then PREFIX="pt_${POLICY}${CFG:+_cfg$CFG}_"; fi
[ -n "${CFG:-}" ] && BASE+=(--cfg "$CFG")
declare -A PROMPT GOALS STEPS
add() { PROMPT[$1]="$2"; GOALS[$1]="$3"; STEPS[$1]="${4:-450}"; ORDER+=("$1"); }
ORDER=()
add s_red_on_green  "stack the red cube on top of the green cube"           "on:red_block:green_block"
add s_blue_on_red   "put the blue cube on top of the red cube"              "on:blue_block:red_block"
add s_green_on_blue "stack the green cube on the blue cube"                 "on:green_block:blue_block"
add s_tower         "stack all three cubes on top of each other"            "tower" 900
add b_green_left    "put the green cube in the left bin"                    "in:green_block:small_KLT"
add b_blue_right    "put the blue cube in the right bin"                    "in:blue_block:small_KLT_01"
add b_red_right     "put the red cube in the right bin"                     "in:red_block:small_KLT_01"
add b_blue_near     "put the blue cube in the bin closest to the robot"     "in:blue_block:small_KLT_01"
add b_two           "put the red cube in the left bin and the blue cube in the right bin" \
                    "in:red_block:small_KLT in:blue_block:small_KLT_01" 900
add k_stack_bins      "stack one bin on top of the other bin"                 "binstack" 900
add k_left_into_right "put the left bin into the right bin"                   "on:small_KLT:small_KLT_01" 900
[ $# -gt 0 ] && ORDER=("$@")
for c in "${ORDER[@]}"; do
  goal_args=()
  for g in ${GOALS[$c]}; do goal_args+=(--goal "$g"); done
  echo "=== $c: \"${PROMPT[$c]}\" goals ${GOALS[$c]}, ${STEPS[$c]} steps"
  ./run_batch.sh "$PREFIX$c" "$N" "${BASE[@]}" --prompt "${PROMPT[$c]}" "${goal_args[@]}" --max-steps "${STEPS[$c]}"
done
