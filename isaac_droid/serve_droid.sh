#!/usr/bin/env bash
# Serve openpi's pi05_droid checkpoint over a websocket on :8000 for run_droid.py.
# First run downloads the 12.4 GB checkpoint to ~/.cache/openpi.
#
# XLA_PYTHON_CLIENT_PREALLOCATE=false: JAX would otherwise reserve 75 % of the (shared) GPU at startup.
# XLA_PYTHON_CLIENT_ALLOCATOR=platform: JAX's default pool keeps its high-water mark, and loading
# (fp32 params + their bf16 copies) leaves it holding 24.6 GB of GPU for 6.4 GB of params, which
# starves Isaac Sim. The platform allocator returns freed memory to the driver.
# serve_droid.py reworks the checkpoint restore (see its docstring): the server's host RAM peaks at
# 15.6 GB (anon + pinned) for ~10 s, then holds ~3.7 GB. Start it with ~18 GB free (close the GUI
# Isaac Sim first on this 30 GB box).
# The cgroup cap (MEM, default 18G, no swap) gets a runaway load OOM-killed on its own instead of
# swapping the desktop to death; choom makes it the first pick if the whole machine runs out.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../libero_sim/openpi"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-platform}"
exec systemd-run --user --scope --quiet -p MemoryMax="${MEM:-18G}" -p MemorySwapMax=0 \
  choom -n 1000 -- uv run python "$HERE/serve_droid.py" --env DROID "$@"
