"""Group and label the episodes in runs/.

run_droid.py writes runs/<timestamp>[_<tag>]/{video.mp4, summary.json}; run_batch.sh logs each episode to
logs/<batch>_<i>.log. This script files every finished episode under runs/<group>/ and names its files after what
the episode was, e.g.

    runs/03_ablation_reference_setup/revert_arm_gains__ep3__OK_8.1s__20261125_143846.mp4   (+ .json, + any PNGs)

<group> and the condition slug come from the batch name (summary.json's "tag", else the log that recorded the
episode, else UNLOGGED below); the outcome from summary.json. Previews go to runs/previews/<what>__<timestamp>/.
It also rewrites runs/README.md (one table per group) and runs/index.json (original run id -> new files), which
resolve_summary() uses so summarize_ablation.py can still follow the paths written in old logs.

    python3 organize_runs.py --dry-run   # show what would move
    python3 organize_runs.py             # move, then rewrite README.md and index.json (safe to rerun after new batches)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
LOGS = HERE / "logs"
RUN_ID = re.compile(r"^(\d{8}_\d{6})(_preview)?(?:_(.+))?$")

# ----------------------------------------------------------------------------------------------- what the runs were
GROUPS = OrderedDict([
    ("01_original_stage_setup", (
        "Original stage setup, before matching the reference",
        "robot_pick_and_place.usd as saved: the stock Isaac Franka + Robotiq 2F-85, stiff arm gains, gravity on, "
        "60 Hz physics and the stage's own cameras. One red cube, prompt \"pick up the red cube and put it in the "
        "purple box\". No episode succeeded.")),
    ("02_reference_setup_first_batch", (
        "Reference setup, first five episodes",
        "First batch with `--match-reference --ref-ext-cam --actions position`: NVIDIA's DROID robot model, Isaac "
        "Lab-Arena's cameras and gains, the joint-position checkpoint. Same single-cube prompt. 5/5.")),
    ("03_ablation_reference_setup", (
        "Ablation 1: leave one reference factor out",
        "ablation.sh. Starting from the reference setup, each condition reverts one factor to the original stage "
        "setting; the two `velocity_ckpt` conditions swap the joint-position checkpoint for the joint-velocity "
        "pi05_droid checkpoint. Single-cube prompt, 5 episodes each.")),
    ("04_ablation_user_robot_in_harness", (
        "Ablation 2: the user's robot inside the reference harness",
        "ablation2.sh. The stage's robot model and arm settings (stiff gains, gravity on, original solver) with the "
        "joint-position checkpoint, inside the reference harness (Arena's external camera, wrist camera, gripper "
        "drive, 120 Hz physics, 15-step open loop). Each condition reverts one harness piece; `all_original` reverts "
        "all five, which is the original failing setup. Single-cube prompt, 5 episodes each.")),
    ("05_prompt_tests_openpi_jointpos", (
        "Prompt tests, openpi pi05_droid joint-position checkpoint",
        "prompt_tests.sh. Three cubes (red, green, blue) and two identical magenta bins on the table, reference "
        "harness, 11 prompts x 5 episodes (plus one unlogged smoke test per stage change). Left bin = small_KLT "
        "(farther from the robot, left in the external camera); right bin = small_KLT_01 (nearer).")),
    ("06_prompt_tests_cosmos3_edge_droid", (
        "Prompt tests, NVIDIA Cosmos3-Edge-Policy-DROID",
        "POLICY=cosmos prompt_tests.sh with serve_cosmos.sh: the same 11 prompts and stage. RoboLab-style inputs "
        "(wrist + both shoulder cameras tiled), CFG 3 on the first denoising step, 4 steps, 32 joint targets per "
        "plan.")),
    ("previews", (
        "Camera previews",
        "`--preview` runs: both camera views and the 224x224 policy inputs at the start pose, no policy call.")),
])

PROMPTS = OrderedDict([  # prompt_tests.sh condition -> (slug, prompt, goal)
    ("s_red_on_green", ("stack_red_on_green", "stack the red cube on top of the green cube", "on:red_block:green_block")),
    ("s_blue_on_red", ("stack_blue_on_red", "put the blue cube on top of the red cube", "on:blue_block:red_block")),
    ("s_green_on_blue", ("stack_green_on_blue", "stack the green cube on the blue cube", "on:green_block:blue_block")),
    ("s_tower", ("stack_tower_of_three", "stack all three cubes on top of each other", "tower")),
    ("b_green_left", ("bin_green_cube_left_bin", "put the green cube in the left bin", "in:green_block:small_KLT")),
    ("b_blue_right", ("bin_blue_cube_right_bin", "put the blue cube in the right bin", "in:blue_block:small_KLT_01")),
    ("b_red_right", ("bin_red_cube_right_bin", "put the red cube in the right bin", "in:red_block:small_KLT_01")),
    ("b_blue_near", ("bin_blue_cube_nearest_bin", "put the blue cube in the bin closest to the robot",
                     "in:blue_block:small_KLT_01")),
    ("b_two", ("bin_red_left_and_blue_right", "put the red cube in the left bin and the blue cube in the right bin",
               "in:red_block:small_KLT + in:blue_block:small_KLT_01")),
    ("k_stack_bins", ("bins_stack_one_on_other", "stack one bin on top of the other bin", "binstack")),
    ("k_left_into_right", ("bins_left_into_right", "put the left bin into the right bin", "on:small_KLT:small_KLT_01")),
])

# batch name (log prefix without the _<i>) -> (group, condition slug, description)
CONDITIONS = {
    "episode1": ("01_original_stage_setup", "velocity_ckpt_generic_prompt",
                 "joint-velocity pi05_droid checkpoint, first try, prompt \"pick up the cube and put it in the box\""),
    "episode2": ("01_original_stage_setup", "velocity_ckpt", "joint-velocity pi05_droid checkpoint"),
    "batch": ("01_original_stage_setup", "velocity_ckpt", "joint-velocity pi05_droid checkpoint"),
    "episode_jointpos": ("01_original_stage_setup", "jointpos_ckpt", "joint-position checkpoint, same stage"),
    "episode_jointpos_widefov": ("01_original_stage_setup", "jointpos_ckpt_wide_fov",
                                 "joint-position checkpoint, external camera with a wider field of view"),
    "ref_jointpos": ("02_reference_setup_first_batch", "reference_setup",
                     "NVIDIA DROID robot, Arena cameras and gains, joint-position checkpoint"),
    "abl_full": ("03_ablation_reference_setup", "full_reference", "every reference factor in place"),
    "abl_no_gains": ("03_ablation_reference_setup", "revert_arm_gains",
                     "original stiff arm gains (22918 instead of Arena's 400 per rad)"),
    "abl_no_gravity": ("03_ablation_reference_setup", "revert_gravity_on", "gravity on the robot's links"),
    "abl_no_solver": ("03_ablation_reference_setup", "revert_solver", "the stage's original solver settings"),
    "abl_no_arm": ("03_ablation_reference_setup", "revert_gains_gravity_solver",
                   "original gains, gravity on and original solver together"),
    "abl_no_mount": ("03_ablation_reference_setup", "revert_robot_model",
                     "the stage's Franka + Robotiq model (gripper mounted on the flange at 45 deg) instead of NVIDIA's"),
    "abl_no_ckpt": ("03_ablation_reference_setup", "velocity_ckpt_openloop15",
                    "joint-velocity pi05_droid checkpoint, 15 actions per chunk"),
    "abl_no_ckpt_ol8": ("03_ablation_reference_setup", "velocity_ckpt_openloop8",
                        "joint-velocity pi05_droid checkpoint, 8 actions per chunk"),
    "abl2_h_base": ("04_ablation_user_robot_in_harness", "harness_full", "all five harness pieces from the reference"),
    "abl2_h_no_extcam": ("04_ablation_user_robot_in_harness", "revert_ext_camera",
                         "the stage's /World/Camera as the external camera"),
    "abl2_h_no_wristcam": ("04_ablation_user_robot_in_harness", "revert_wrist_camera",
                           "the stage's wrist camera (panda_hand/Camera) instead of Arena's placement"),
    "abl2_h_no_gripper": ("04_ablation_user_robot_in_harness", "revert_gripper",
                          "the asset's own gripper drive and close limit"),
    "abl2_h_no_physics": ("04_ablation_user_robot_in_harness", "revert_physics_60hz", "60 Hz physics instead of 120"),
    "abl2_h_no_openloop": ("04_ablation_user_robot_in_harness", "revert_openloop_8",
                           "8 actions per chunk instead of 15"),
    "abl2_h_all_orig": ("04_ablation_user_robot_in_harness", "all_original",
                        "all five reverted: the original setup that never succeeded"),
}
for _k, (_slug, _prompt, _goal) in PROMPTS.items():
    CONDITIONS[f"pt_{_k}"] = ("05_prompt_tests_openpi_jointpos", _slug, f"\"{_prompt}\" (goal {_goal})")
    CONDITIONS[f"pt_cosmos_{_k}"] = ("06_prompt_tests_cosmos3_edge_droid", _slug, f"\"{_prompt}\" (goal {_goal})")

# finished episodes that no log recorded (run by hand before a batch): run id -> (batch name, episode token)
UNLOGGED = {
    "20261125_171234": ("pt_s_red_on_green", "smoke"),
    "20261125_181916": ("pt_k_stack_bins", "smoke"),
    "20261127_141351": ("pt_cosmos_s_blue_on_red", "smoke"),
}

PREVIEWS = {  # preview log name -> folder slug
    "preview": "original_stage_cameras",
    "preview_reference": "reference_robot_and_arena_cameras",
    "preview_stage_model": "stage_robot_model_with_arena_cameras",
    "preview_v2": "three_cubes_two_bins_stage",
    "preview_cosmos": "cosmos_three_cameras_and_tiled_input",
}

# loose files that were dropped straight into runs/ -> (group, new name)
LOOSE_FILES = {
    "batch_red_cube_external.png": ("01_original_stage_setup",
                                    "velocity_ckpt__ep1-5__external_camera_contact_sheet.png"),
}


# ----------------------------------------------------------------------------------------------- helpers
def log_index() -> dict[str, str]:
    """run id -> log stem, from the result line every run_droid.py log ends with."""
    out = {}
    for log in LOGS.glob("*.log"):
        text = log.read_text(errors="replace")
        m = re.findall(r"(?:SUCCESS|no success) after [\d.]+ s; (\S+)|images in (\S+)", text)
        if m:
            path = m[-1][0] or m[-1][1]
            out[Path(path).name] = log.stem
    return out


def split_batch(stem: str) -> tuple[str, str]:
    """'abl_no_gains_3' -> ('abl_no_gains', 'ep3'); 'episode2' -> ('episode2', 'single')."""
    m = re.match(r"^(.*?)_(\d+)$", stem)
    return (m.group(1), f"ep{m.group(2)}") if m else (stem, "single")


def outcome(s: dict) -> str:
    t = s["sim_seconds"]
    tok = f"{'OK' if s['success'] else 'FAIL'}_{round(t, 1):g}s"
    if not s["success"]:
        for g in s.get("goals") or []:
            parts = g.split(":")
            if parts[0] == "in" and len(parts) == 3:
                where = (s.get("placements") or {}).get(parts[1], "")
                if where.startswith("in ") and where != f"in {parts[2]}":
                    tok += "_wrong_bin"
    return tok


def where_things_ended(s: dict) -> str:
    bits = []
    for b, p in (s.get("placements") or {}).items():
        bits.append(f"{b.removesuffix('_block')}: {p}")
    for b, p in (s.get("bin_placements") or {}).items():
        if p != "table":
            bits.append(f"{b}: {p}")
    if not bits and s.get("block_max_z") is not None:
        bits.append(f"cube lifted to {s['block_max_z']:.2f} m" if s["block_max_z"] > 0.10 else "cube not lifted")
    return "; ".join(bits) or "-"


def plan(dry_run: bool) -> list[tuple[Path, Path]]:
    """Return (src, dst) moves for everything still sitting unorganised in runs/."""
    logs = log_index()
    moves: list[tuple[Path, Path]] = []
    for d in sorted(RUNS.iterdir()):
        m = RUN_ID.match(d.name)
        if d.is_file():
            if d.name in LOOSE_FILES:
                group, new = LOOSE_FILES[d.name]
                moves.append((d, RUNS / group / new))
            elif d.name not in ("README.md", "index.json"):
                print(f"skip  {d.name}: loose file not in LOOSE_FILES", file=sys.stderr)
            continue
        if not m:
            continue  # a group folder
        run_id, is_preview, tag = m.group(1), m.group(2), m.group(3)
        if is_preview:
            slug = PREVIEWS.get(logs.get(d.name, ""), "preview")
            moves.append((d, RUNS / "previews" / f"{slug}__{run_id}"))
            continue
        summary_path = d / "summary.json"
        if not summary_path.exists():
            print(f"skip  {d.name}: no summary.json (crashed or still running)", file=sys.stderr)
            continue
        s = json.loads(summary_path.read_text())
        log = f"logs/{logs[d.name]}.log" if d.name in logs else None
        if tag or s.get("tag"):
            batch, ep = split_batch(tag or s["tag"])
        elif log:
            batch, ep = split_batch(logs[d.name])
        elif run_id in UNLOGGED:
            batch, ep = UNLOGGED[run_id]
        else:
            batch, ep = None, "single"
        if batch in CONDITIONS:
            group, slug, _ = CONDITIONS[batch]
        else:
            group = "unsorted"
            slug = re.sub(r"[^a-z0-9]+", "_", f"{s.get('policy', 'openpi')}_{s['prompt']}".lower()).strip("_")[:60]
            print(f"note  {d.name}: batch {batch!r} not in CONDITIONS -> runs/unsorted/", file=sys.stderr)
        label = f"{slug}__{ep}__{outcome(s)}__{run_id}"
        dst_dir = RUNS / group
        for f in sorted(d.iterdir()):
            if f.name == "summary.json":
                moves.append((f, dst_dir / f"{label}.json"))
            elif f.name.startswith("video."):
                moves.append((f, dst_dir / f"{label}{f.suffix}"))
            else:
                moves.append((f, dst_dir / f"{label}__{f.name}"))
        if not dry_run:
            s.update(label=label, group=group, condition=slug, batch=batch, episode=ep, log=log,
                     original_run_id=run_id, video=(dst_dir / f"{label}.mp4").relative_to(HERE).as_posix())
            summary_path.write_text(json.dumps(s, indent=2))
    return moves


def apply(moves: list[tuple[Path, Path]]) -> None:
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            sys.exit(f"refusing to overwrite {dst}")
        src.rename(dst)
    for src, _ in moves:  # drop the emptied run folders
        if src.parent != RUNS and src.parent.exists() and not any(src.parent.iterdir()):
            src.parent.rmdir()


def episodes() -> list[dict]:
    """Organised episodes; also rewrites a sidecar whose video path is still absolute to one relative to this folder."""
    out = []
    for f in sorted(RUNS.glob("*/*.json")):
        s = json.loads(f.read_text())
        if "label" in s:
            if Path(s["video"]).is_absolute():
                s["video"] = f.with_suffix(".mp4").relative_to(HERE).as_posix()
                f.write_text(json.dumps({k: v for k, v in s.items() if not k.startswith("_")}, indent=2))
            s["_json"] = f.relative_to(RUNS).as_posix()
            s["_video"] = f.with_suffix(".mp4").relative_to(RUNS).as_posix()
            out.append(s)
    return out


def write_index(eps: list[dict]) -> None:
    runs = {e["original_run_id"]: {"group": e["group"], "condition": e["condition"], "label": e["label"],
                                   "summary": e["_json"], "video": e["_video"], "log": e["log"]} for e in eps}
    for p in sorted((RUNS / "previews").glob("*__*")) if (RUNS / "previews").exists() else []:
        runs[p.name.rsplit("__", 1)[1] + "_preview"] = {"group": "previews", "dir": p.relative_to(RUNS).as_posix()}
    (RUNS / "index.json").write_text(json.dumps({"runs": dict(sorted(runs.items()))}, indent=1))


def resolve_summary(run_dir: str | Path) -> Path:
    """summary.json of a run directory as a log names it, following the move organize_runs.py made."""
    p = Path(run_dir)
    if (p / "summary.json").exists():
        return p / "summary.json"
    index = json.loads((RUNS / "index.json").read_text())["runs"]
    return RUNS / index[p.name]["summary"]


def anchor(title: str) -> str:
    return re.sub(r"[^a-z0-9 _-]", "", title.lower()).replace(" ", "-")


def write_readme(eps: list[dict]) -> None:
    by_group: dict[str, list[dict]] = {g: [] for g in GROUPS}
    for e in eps:
        by_group.setdefault(e["group"], []).append(e)
    lines = ["# Runs", "",
             "Every finished episode of run_droid.py, filed by experiment. File names read",
             "`<condition>__<episode>__<OK|FAIL>_<sim seconds>[_wrong_bin]__<original run id>` and each `.mp4` has a",
             "`.json` of the same name (run_droid.py's summary plus `group`, `condition`, `batch`, `log`; paths relative to",
             "isaac_droid/). `smoke` is an",
             "episode run by hand before its batch; `single` an early one-off. Regenerate with `python3 organize_runs.py`",
             "after new batches; logs stay in `logs/<batch>_<episode>.log`.", "", "| group | episodes | succeeded |",
             "|---|---:|---:|"]
    for g, (title, _) in GROUPS.items():
        if g == "previews":
            continue
        n = by_group.get(g, [])
        lines.append(f"| [{title}](#{anchor(title)}) | {len(n)} | {sum(e['success'] for e in n)} |")
    for g, lst in by_group.items():
        if g not in GROUPS and lst:
            lines.append(f"| [Unsorted](#unsorted) | {len(lst)} | {sum(e['success'] for e in lst)} |")
    for g, (title, desc) in list(GROUPS.items()) + [("unsorted", ("Unsorted", "Batches not in organize_runs.py's CONDITIONS."))]:
        lst = by_group.get(g, [])
        if g == "previews":
            prev = sorted((RUNS / "previews").glob("*__*")) if (RUNS / "previews").exists() else []
            if not prev:
                continue
            lines += ["", f"## {title}", "", desc, ""]
            for p in prev:
                files = ", ".join(f"[{f.name}]({f.relative_to(RUNS).as_posix()})" for f in sorted(p.iterdir()))
                lines.append(f"- `{p.name}`: {files}")
            continue
        if not lst:
            continue
        lines += ["", f"## {title}", "", desc]
        conds: dict[str, list[dict]] = OrderedDict()
        for e in sorted(lst, key=lambda e: e["original_run_id"]):
            conds.setdefault(e["condition"], []).append(e)
        for slug, ces in conds.items():
            batch_names = sorted({e["batch"] for e in ces if e["batch"]})
            desc_c = next((CONDITIONS[b][2] for b in batch_names if b in CONDITIONS), "")
            ok = sum(e["success"] for e in ces)
            lines += ["", f"### `{slug}` ({ok}/{len(ces)} succeeded)", "",
                      (f"{desc_c.rstrip('.')}. " if desc_c else "")
                      + (f"Batch `{'`, `'.join(batch_names)}`." if batch_names else ""), "",
                      "| episode | result | sim time | where things ended | video |", "|---|---|---:|---|---|"]
            for e in sorted(ces, key=lambda e: (e["episode"] != "smoke", e["original_run_id"])):
                res = "OK" if e["success"] else ("FAIL (wrong bin)" if "wrong_bin" in e["label"] else "FAIL")
                lines.append(f"| {e['episode']} | {res} | {round(e['sim_seconds'], 1):g} s | {where_things_ended(e)} | "
                             f"[{e['original_run_id']}]({e['_video']}) |")
    (RUNS / "README.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the moves and exit")
    args = ap.parse_args()
    moves = plan(dry_run=args.dry_run)
    for src, dst in moves:
        print(f"{src.relative_to(RUNS)}  ->  {dst.relative_to(RUNS)}")
    print(f"{len(moves)} files", file=sys.stderr)
    if args.dry_run:
        return
    apply(moves)
    eps = episodes()
    write_index(eps)
    write_readme(eps)
    print(f"{len(eps)} episodes indexed; wrote runs/README.md and runs/index.json", file=sys.stderr)


if __name__ == "__main__":
    main()
