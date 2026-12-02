#!/usr/bin/env bash
# Serve NVIDIA's Cosmos3-Edge-Policy-DROID (4B) over a websocket on :8000 for run_droid.py --policy cosmos.
#
# This runs the cosmos-cookbook's server, scripts/sim_policy_server.py: NVIDIA's reference RoboLab DROID
# policy server (cosmos_framework.scripts.action_policy_server_robolab), plus per-request CFG, steps and seed.
# It runs in the cookbook's cosmos-framework environment (`make sim-setup` there builds it), and its
# defaults are NVIDIA's: CFG 3 on the first denoising step only, 4 steps. Pass e.g. --guidance 1 to change
# the default; run_droid.py --cfg overrides it per request.
#
# Memory (cookbook docs/sim.md): 4.3 GB RAM (5.5 GB while loading) and 9 GB VRAM. It is capped at
# 12 GB RAM (MEM) and 14 GB VRAM (COSMOS_VRAM_CAP_GIB), so a runaway fails on its own instead of
# crowding out Isaac Sim. Stop the openpi server first: both listen on :8000.
set -euo pipefail
COOKBOOK="${COOKBOOK:-$HOME/Projects/cosmos-cookbook}"
cd "$COOKBOOK"
export COSMOS_VRAM_CAP_GIB="${COSMOS_VRAM_CAP_GIB:-14}"
exec systemd-run --user --scope --quiet -p MemoryMax="${MEM:-12G}" -p MemorySwapMax=0 \
  choom -n 1000 -- third_party/cosmos-framework/.venv/bin/python scripts/sim_policy_server.py "$@"
