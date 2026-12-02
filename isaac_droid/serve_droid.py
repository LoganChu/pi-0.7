"""Run openpi's scripts/serve_policy.py with a checkpoint restore that fits next to Isaac Sim.

Stock openpi restores pi05_droid with orbax's default budget (96 GB in flight) and casts fp32 -> bf16
on the host, so the whole 11.6 GB checkpoint plus cast copies land in host RAM: the load passes 14 GB.
Two patches, applied at import time (the openpi checkout is not modified):

  1. restore_params loads each array in its stored dtype and casts to bf16 on the GPU afterwards
     (same final params as openpi's dtype=bfloat16 restore).
  2. orbax's restore budget is capped at RESTORE_CONCURRENT_GB (default 5). It must exceed the largest
     single array, 4.8 GB in fp32 (18 stacked Gemma MLP layers).

Measured on this machine: the server process peaks at 15.6 GB (anon + pinned) for ~10 s, and the
server then holds ~3.7 GB of host RAM and ~6.4 GB of GPU memory for the params.

Run from the openpi checkout with its venv (serve_droid.sh does this):
    uv run python /path/to/serve_droid.py --env DROID
"""

import os
import runpy
import sys
from pathlib import Path

import jax
from openpi.models import model as _model
from orbax.checkpoint._src.handlers import pytree_checkpoint_handler as _handler

RESTORE_GB = int(os.environ.get("RESTORE_CONCURRENT_GB", "5"))
_orig_handler_init = _handler.PyTreeCheckpointHandler.__init__


def _throttled_init(self, *args, restore_concurrent_gb=None, **kwargs):
    _orig_handler_init(self, *args, restore_concurrent_gb=restore_concurrent_gb or RESTORE_GB, **kwargs)


_orig_restore_params = _model.restore_params


def _restore_then_cast_on_device(params_path, *, restore_type=jax.Array, dtype=None, sharding=None):
    if restore_type is not jax.Array or dtype is None:
        return _orig_restore_params(params_path, restore_type=restore_type, dtype=dtype, sharding=sharding)
    params = _orig_restore_params(params_path, restore_type=restore_type, dtype=None, sharding=sharding)
    return jax.tree.map(lambda x: x.astype(dtype), params)


_handler.PyTreeCheckpointHandler.__init__ = _throttled_init
_model.restore_params = _restore_then_cast_on_device  # policy_config calls _model.restore_params at load time

serve_policy = Path.cwd() / "scripts" / "serve_policy.py"
if not serve_policy.exists():
    sys.exit(f"run this from the openpi checkout (no {serve_policy})")
sys.argv = [str(serve_policy), *sys.argv[1:]]
runpy.run_path(str(serve_policy), run_name="__main__")
