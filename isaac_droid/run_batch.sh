#!/usr/bin/env bash
# Run N episodes back to back: ./run_batch.sh <name> <N> [run_droid.py args...]
# Each run is tagged <name>_<i> (its folder and summary.json); python3 organize_runs.py files it under runs/<group>/.
# Each episode waits until the GUI Isaac Sim is closed and >= 13 GB RAM is free (11 GB cgroup cap + 2 GB margin),
# so a reopened GUI pauses the batch instead of risking an out-of-memory crash.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
name="$1"; n="$2"; shift 2
free_gb() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
for i in $(seq 1 "$n"); do
  waited=0
  until ! pgrep -f "[i]saacsim.exp.full" >/dev/null && [ "$(free_gb)" -ge 13 ]; do
    [ $waited -eq 0 ] && echo "episode $i: waiting for the GUI to close / 13 GB free ($(free_gb) GB now)"
    waited=1; sleep 5
  done
  log="logs/${name}_${i}.log"
  echo "episode $i: start $(date +%T), $(free_gb) GB free"
  systemd-run --user --scope --quiet -p MemoryMax=11G -p MemorySwapMax=0 choom -n 1000 -- \
    ~/isaacsim/python.sh run_droid.py --tag "${name}_${i}" "$@" > "$log" 2>&1
  echo "episode $i: exit $? $(date +%T): $(grep -E 'SUCCESS|no success|ERROR' "$log" | tail -1 | sed 's/\[run_droid\] //')"
done
