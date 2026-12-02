"""Order in which blocks first landed in a bin, per prompt-test log (from run_droid.py's 1 Hz position lines).

    python3 bin_order.py [prefix]   # default pt_b_ (openpi); pt_cosmos_b_ for the Cosmos runs

L = small_KLT (farther from the robot, left in the external camera), R = small_KLT_01 (nearer, right).
"""
import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
prefix = sys.argv[1] if len(sys.argv) > 1 else "pt_b_"
for log in sorted((HERE / "logs").glob(f"{prefix}*_*.log")):
    text = log.read_text(errors="replace")
    bins = {m[0]: (ast.literal_eval(m[1]), ast.literal_eval(m[2]))
            for m in re.findall(r"bin (\S+): box (\[[^\]]*\]) \.\. (\[[^\]]*\])", text)}
    seq, seen = [], set()
    for t, rest in re.findall(r"t=\s*([\d.]+)s gripper \S+ (.*?) goals", text):
        for cube, p in re.findall(r"(\w+) (\[[^\]]*\])", rest):
            if cube in bins:  # bin positions, logged when a goal involves bins
                continue
            p = ast.literal_eval(p)
            for b, (lo, hi) in bins.items():
                inside = all(lo[i] + 0.01 < p[i] < hi[i] - 0.01 for i in (0, 1)) and p[2] < hi[2]
                if cube not in seen and inside:
                    seen.add(cube)
                    seq.append(f"{t}s {cube}->{'L' if b == 'small_KLT' else 'R'}")
    print(f"{log.stem:28s} {', '.join(seq) or '-'}")
