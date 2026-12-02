"""Tabulate ablation episodes: logs/abl_<condition>_<i>.log -> the run's summary.json (found through runs/index.json
after organize_runs.py moved it).

    python3 summarize_ablation.py [prefix]   # default prefix "abl_"
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from organize_runs import resolve_summary

HERE = Path(__file__).resolve().parent
prefix = sys.argv[1] if len(sys.argv) > 1 else "abl_"
rows = defaultdict(list)
for log in sorted((HERE / "logs").glob(f"{prefix}*_*.log")):
    cond = re.sub(rf"^{re.escape(prefix)}|_\d+$", "", log.stem)
    m = re.findall(r"(?:SUCCESS|no success) after [\d.]+ s; (\S+)", log.read_text(errors="replace"))
    if not m:
        rows[cond].append(None)  # crashed or still running
        continue
    rows[cond].append(json.loads(resolve_summary(m[-1]).read_text()))

def flung(e):  # cube ended off the table (physics ejected it), so its max height is not a lift
    x, y, z = e.get("block_final") or (0, 0, 0)
    return z < 0 or abs(x) > 1.5 or abs(y) > 1.5


print(f"{'condition':12s} {'success':>8s} {'lifted':>7s} {'flung':>6s} {'time to success (s)':>26s}  notes")
for cond, eps in rows.items():
    done = [e for e in eps if e]
    ok = [e for e in done if e["success"]]
    lifted = [e for e in done if (e.get("block_max_z") or 0) > 0.10 and not flung(e)]
    times = ", ".join(f"{e['sim_seconds']:.1f}" for e in ok) or "-"
    notes = f"{len(eps) - len(done)} without result" if len(done) < len(eps) else ""
    print(f"{cond:12s} {len(ok):>3d} / {len(done):<3d} {len(lifted):>3d} / {len(done):<2d} "
          f"{sum(map(flung, done)):>5d} {times:>26s}  {notes}")
    for i, e in enumerate(eps, 1):  # multi-object runs: where every block ended up
        if e and "placements" in e:
            where = ", ".join(f"{b.removesuffix('_block')}: {p}" for b, p in e["placements"].items())
            print(f"    {i}: {'ok  ' if e['success'] else 'fail'} {e['sim_seconds']:5.1f} s  {where}")
