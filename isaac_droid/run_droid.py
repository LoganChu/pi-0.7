"""Drive the Franka + Robotiq 2F-85 in Isaac Sim with openpi's pi05_droid policy.

The policy gets what DROID's policy got on the real robot: one external camera, one wrist camera,
the 7 arm joint angles, the gripper closure (0 = open, 1 = closed) and a language instruction. It
returns a chunk of 8-D actions: 7 normalised joint velocities and a gripper position. Actions are
applied the way DROID's robot code applies them (droid/franka/robot.py, robot_ik_solver.py): clip
to [-1, 1], joint target = current joints + 0.2 rad * velocity, 15 Hz, gripper binarised at 0.5.

With --actions position the server runs a joint-position checkpoint (pi05_droid_jointpos, served with
the pi05_droid_jointpos_polaris config, as sim-evals and Isaac Lab-Arena do): its 7 arm actions are
absolute joint targets (openpi turns the model's deltas back into absolute angles on the server).

With --policy cosmos the server is NVIDIA's Cosmos3-Edge-Policy-DROID (serve_cosmos.sh). It is called the
way RoboLab calls it: the wrist camera and both shoulder cameras tiled into one 540x640 image, and 32
absolute joint targets back per plan. RoboLab's right shoulder camera is added for it.

Simulation time only advances between policy calls, so the policy's latency does not matter.

    ./serve_droid.sh                                    # terminal 1: policy server on :8000
    ~/isaacsim/python.sh run_droid.py --preview         # save both camera views + joint info, no policy
    ~/isaacsim/python.sh run_droid.py --prompt "pick up the red cube and put it in the purple box"

Each run writes runs/<timestamp>[_<tag>]/video.mp4 (external | wrist) and summary.json; organize_runs.py then files
finished episodes under runs/<group>/ with descriptive names (see runs/README.md).

Success is one or more --goal conditions held together for 1 s, e.g. --goal in:red_block:small_KLT (a block in a bin),
--goal on:red_block:green_block (stacked and released; two bins work too: on:small_KLT:small_KLT_01), --goal tower
(every block in one released stack) or --goal binstack (either bin on the other, released). Every /World child named
*block* or *KLT*/*bin* is tracked, and summary.json reports where each block and bin ended up.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPENPI_CLIENT = HERE.parent / "libero_sim" / "openpi" / "packages" / "openpi-client" / "src"
# .deps holds msgpack (pip --target), which Isaac Sim's Python lacks; openpi_client is used from source.
sys.path[:0] = [str(HERE / ".deps"), str(OPENPI_CLIENT)]

# DROID constants: droid/robot_env.py (reset_joints, control_hz), droid/robot_ik/robot_ik_solver.py.
CONTROL_HZ = 15
MAX_JOINT_DELTA = 0.2  # rad per control step at |velocity| = 1
DROID_HOME = [0.0, -math.pi / 5, 0.0, -4 * math.pi / 5, 0.0, 3 * math.pi / 5, 0.0]
# The Franka asset's drive targets (degrees, Robots_Multiphysics franka physics.usda): the pose its motors pull it into.
RELAXED_DEG = [0.68754935, -32.658596, 0.0, -161.00114, 0.0, 174.00728, 42.456173]
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
GRIPPER_JOINT = "finger_joint"  # Robotiq 2F-85 driver joint; the other finger joints mimic it

# --match-reference: NVIDIA Isaac Lab-Arena's DROID setup (isaaclab_arena/embodiments/droid/droid.py, embodiment
# droid_abs_joint_pos; sim-evals / PolaRiS use the same robot, gains and cameras). Its robot USD mounts the Robotiq
# like DROID does: fingers open along panda_link7's y axis, base 1.8 cm past the flange (the stock Isaac Franka
# variant has them at 45 degrees and on the flange). Gains are Isaac Lab ImplicitActuator values, per radian.
# Loaded from NVIDIA's asset bucket: its finger-pad material is a relative path into that bucket. A copy for
# reference is in assets/droid_robot/ (its pad material does not resolve locally).
REF_ROBOT_USD = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/IsaacLab/"
                 "Arena/assets/robot_library/droid/franka_robotiq_2f_85_flattened.usd")
REF_ROBOT_PRIM = "/DroidRef"
REF_STIFFNESS, REF_DAMPING = 400.0, 80.0
ORIG_STIFFNESS, ORIG_DAMPING = 400.0 * 180 / math.pi, 80.0 * 180 / math.pi  # Isaac Franka asset: 400 / 80 per degree
REF_SOLVER, ORIG_SOLVER = (64, 0), (32, 1)  # articulation (position, velocity) iterations; ORIG = Isaac Franka asset
REF_MAX_VEL = [2.175] * 4 + [2.61] * 3
REF_MAX_EFFORT = [87.0] * 4 + [12.0] * 3
# NVIDIA's finger_joint drive (USD 100 / 0.0002 per degree, 16.5 N m); applied to either robot model with
# --match-reference so an ablation of the robot model does not also change the gripper drive.
REF_GRIPPER_STIFFNESS, REF_GRIPPER_DAMPING = 100.0 * 180 / math.pi, 0.0002 * 180 / math.pi
REF_GRIPPER_EFFORT = 16.5
REF_GRIPPER_MAX_VEL = 5.0
REF_GRIPPER_CLOSED = math.pi / 4  # close command; gripper state is reported as finger_joint / (pi / 4)
REF_PHYSICS_HZ = 120  # Arena: sim.dt = 1 / (15 * 8), decimation 8
REF_OPEN_LOOP = 15  # Arena's open_loop_horizon for pi05
# Camera mounts (USD/OpenGL camera convention, quaternions w, x, y, z), 16:9 sensor 5.376 x 3.024 mm.
REF_CAMERAS = {
    "wrist": ("Gripper/Robotiq_2F_85/base_link", (0.011, -0.031, -0.074), (-0.420, 0.570, 0.576, -0.409), 2.8),
    "exterior": ("panda_link0", (0.05, 0.57, 0.66), (-0.393, -0.195, 0.399, 0.805), 2.1),  # Arena's external_camera
    # RoboLab's over_shoulder_right_camera (robolab/variations/camera.py): the left one mirrored to -y.
    "exterior_2": ("panda_link0", (0.05, -0.57, 0.66), (0.805, 0.399, -0.195, -0.393), 2.1),
}
# --policy cosmos: RoboLab's Cosmos3Client (policies/cosmos3/client.py) sends one 540x640 image, the wrist view
# at 360x640 over the two shoulder views at 180x320, and executes all 32 actions of a plan.
COSMOS_VIEW_H, COSMOS_VIEW_W = 360, 640
COSMOS_OPEN_LOOP = 32

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--prompt", default="pick up the red cube and put it in the purple box")
parser.add_argument("--usd", default=str(Path.home() / "Desktop" / "robot_pick_and_place.usd"))
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--max-steps", type=int, default=450, help="control steps at 15 Hz (450 = 30 s of sim time)")
parser.add_argument("--open-loop", type=int, default=None,
                    help="actions executed per policy call (default 8 as in DROID's example; 15 with --match-reference)")
parser.add_argument("--match-reference", action="store_true",
                    help="Isaac Lab-Arena's DROID setup: 120 Hz physics, pi/4 gripper and its drive, Arena's wrist "
                         "camera mount, open loop 15, and the four settings below at their ref values unless given "
                         "(session layer only, the stage file is not changed)")
parser.add_argument("--robot-model", choices=["ref", "stage"], default=None,
                    help="ref = NVIDIA's DROID robot in place of --robot; stage = --robot as saved (default without "
                         "--match-reference). The Isaac Franka Robotiq variant mounts the gripper 45 deg off DROID's and "
                         "1.8 cm closer to the flange")
parser.add_argument("--arm-gains", choices=["ref", "orig"], default=None,
                    help="arm drive per rad: ref = 400 / 80 (Arena); orig = 22918 / 4584 (Isaac Franka's 400 / 80 per deg)")
parser.add_argument("--gravity", choices=["off", "on"], default=None, help="gravity on the robot's links")
parser.add_argument("--solver", choices=["ref", "orig"], default=None,
                    help="articulation solver iterations: ref = 64 position / 0 velocity; orig = 32 / 1")
parser.add_argument("--ref-ext-cam", action="store_true",
                    help="use Arena's external camera (robot's left, +y) instead of --ext-cam (implied by --policy cosmos)")
parser.add_argument("--wrist-cam-source", choices=["ref", "stage"], default=None,
                    help="ref = Arena's wrist camera mount on the Robotiq base (default with --match-reference); "
                         "stage = --wrist-cam as saved (needs --robot-model stage)")
parser.add_argument("--gripper", choices=["ref", "stage"], default=None,
                    help="ref = close at pi/4 with NVIDIA's finger_joint drive (default with --match-reference); "
                         "stage = close at finger_joint's upper limit with the asset's drive")
parser.add_argument("--physics-hz", type=int, default=None, help="physics rate (default 120 with --match-reference, else 60)")
parser.add_argument("--actions", choices=["velocity", "position"], default="velocity",
                    help="velocity = pi05_droid's joint velocities; position = a jointpos checkpoint's joint targets")
parser.add_argument("--policy", choices=["openpi", "cosmos"], default="openpi",
                    help="openpi = serve_droid.sh (pi05_droid or a jointpos checkpoint); cosmos = serve_cosmos.sh "
                         "(Cosmos3-Edge-Policy-DROID: position actions, open loop 32, both shoulder cameras)")
parser.add_argument("--cfg", type=float, default=None,
                    help="--policy cosmos: CFG scale sent with each request (default: the server's, NVIDIA's 3)")
parser.add_argument("--start-pose", choices=["droid", "relaxed", "stage"], default="droid",
                    help="droid = DROID's reset pose; relaxed = the asset's drive targets; stage = as saved")
parser.add_argument("--robot", default="/Franka")
parser.add_argument("--ext-cam", default="/World/Camera")
parser.add_argument("--wrist-cam", default="/Franka/panda_hand/Camera")
parser.add_argument("--block", default="/World/red_block", help="block for the default goal in:BLOCK:BIN")
parser.add_argument("--bin", default="/World/small_KLT", help="bin for the default goal in:BLOCK:BIN")
parser.add_argument("--goal", action="append", default=None, metavar="SPEC",
                    help="success condition, repeatable, all must hold for 1 s: in:BLOCK:BIN, on:TOP:BOTTOM (two blocks "
                         "or two bins, gripper open), tower (all blocks in one stack, gripper open) or binstack (either "
                         "bin on the other, gripper open). Names are prim paths or /World children, e.g. "
                         "on:red_block:green_block (default: in:--block:--bin)")
parser.add_argument("--resolution", type=int, nargs=2, default=[360, 640], metavar=("H", "W"),
                    help="render size; 16:9 like DROID's ZED cameras, resized with padding to 224x224 for the policy")
parser.add_argument("--out", default=str(HERE / "runs"))
parser.add_argument("--tag", default=None, metavar="BATCH_EPISODE",
                    help="suffix for the run folder, recorded in summary.json (run_batch.sh passes <name>_<i>); "
                         "organize_runs.py groups and labels runs by it")
parser.add_argument("--preview", action="store_true", help="save both camera views and joint info, then exit")
parser.add_argument("--gui", action="store_true", help="open an Isaac Sim window instead of running headless")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui})

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics  # noqa: E402

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
from openpi_client import image_tools, websocket_client_policy  # noqa: E402


def to_np(x) -> np.ndarray:
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def fail(msg: str) -> None:
    print(f"[run_droid] ERROR: {msg}", flush=True)
    simulation_app.close()
    sys.exit(1)


def log(msg: str) -> None:
    print(f"[run_droid] {msg}", flush=True)


# ---------------------------------------------------------------- stage
if not Path(args.usd).exists():
    fail(f"stage not found: {args.usd}")
log(f"opening {args.usd}")
t_open = time.perf_counter()
open_stage(usd_path=args.usd)
n_updates = 0
while is_stage_loading():
    simulation_app.update()
    n_updates += 1
    if n_updates % 200 == 0:
        log(f"  still loading assets after {time.perf_counter() - t_open:.0f} s")
log(f"stage loaded in {time.perf_counter() - t_open:.0f} s")
stage = omni.usd.get_context().get_stage()

def world_path(name: str) -> str:
    return name if name.startswith("/") else f"/World/{name}"


def short(path: str) -> str:
    return path.rsplit("/", 1)[-1]


goal_specs = args.goal or [f"in:{args.block}:{args.bin}"]
goal_full = []  # (kind, *prim paths)
for spec in goal_specs:
    kind, *names = spec.split(":")
    if (kind, len(names)) not in (("in", 2), ("on", 2), ("tower", 0), ("binstack", 0)):
        fail(f"bad --goal {spec!r}: use in:BLOCK:BIN, on:TOP:BOTTOM, tower or binstack")
    goal_full.append((kind, *[world_path(n) for n in names]))
for path in (args.robot, args.ext_cam, args.wrist_cam, *[p for g in goal_full for p in g[1:]]):
    if not stage.GetPrimAtPath(path).IsValid():
        fail(f"prim {path} not in the stage (pass the right path with the matching --flag)")
world_children = [c.GetPath().pathString for c in stage.GetPrimAtPath("/World").GetChildren()] \
    if stage.GetPrimAtPath("/World").IsValid() else []


def is_bin(path: str) -> bool:  # bins are found by name: *KLT* or a "bin" word
    return "klt" in short(path).lower() or "bin" in short(path).lower().split("_")


bin_paths = sorted({p for p in world_children if is_bin(p)} | {g[2] for g in goal_full if g[0] == "in"})
block_paths = sorted({p for p in world_children if "block" in short(p).lower()}
                     | {p for g in goal_full for p in g[1:] if p not in bin_paths})
for g in goal_full:
    if g[0] == "on" and (g[1] in bin_paths) != (g[2] in bin_paths):
        fail(f"--goal on:... needs two blocks or two bins, got {g[1]} and {g[2]}")
goals = [(g[0], *[short(p) for p in g[1:]]) for g in goal_full]  # objects are keyed by their prim name


def add_ref_camera(parent: str, name: str, frame_rot: Gf.Quatd | None = None) -> str:
    """Arena's camera `name` under prim `parent`; frame_rot re-expresses its pose in a relabelled parent frame."""
    if not stage.GetPrimAtPath(parent).IsValid():
        fail(f"camera parent {parent} not found")
    _, translate, orient, focal = REF_CAMERAS[name]
    t, q = Gf.Vec3d(*translate), Gf.Quatd(orient[0], Gf.Vec3d(*orient[1:]))
    if frame_rot is not None:
        t, q = Gf.Rotation(frame_rot).TransformDir(t), frame_rot * q
    cam = UsdGeom.Camera.Define(stage, f"{parent}/ref_{name}_camera")
    xf = UsdGeom.Xformable(cam)
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(t)
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q.GetNormalized())
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(5.376)
    cam.CreateVerticalApertureAttr(3.024)
    cam.CreateFocusDistanceAttr(28.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    return str(cam.GetPath())


def configure_robot() -> None:
    """Apply --robot-model, --gravity, --solver and (with --match-reference) Arena's cameras in the session layer."""
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        if args.robot_model == "ref":
            ours = stage.GetPrimAtPath(args.robot)
            base = UsdGeom.Xformable(ours).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            ours.SetActive(False)
            prim = stage.DefinePrim(REF_ROBOT_PRIM, "Xform")
            prim.GetReferences().AddReference(REF_ROBOT_USD)
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "droidref").Set(base)  # same base pose as ours
            if not any(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in Usd.PrimRange(prim)):
                fail(f"reference robot did not load from {REF_ROBOT_USD}")
            log(f"robot model: NVIDIA's DROID robot at {REF_ROBOT_PRIM}, placed at {args.robot}'s base pose "
                f"({args.robot} deactivated for this run only)")
            args.robot = REF_ROBOT_PRIM
        else:
            log(f"robot model: {args.robot} as saved in the stage")
        n_bodies = 0
        for p in Usd.PrimRange(stage.GetPrimAtPath(args.robot)):
            if args.gravity and p.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(args.gravity == "off")
                n_bodies += 1
            if args.solver and p.HasAPI(UsdPhysics.ArticulationRootAPI):
                pos_iters, vel_iters = REF_SOLVER if args.solver == "ref" else ORIG_SOLVER
                art = PhysxSchema.PhysxArticulationAPI.Apply(p)
                art.CreateSolverPositionIterationCountAttr(pos_iters)
                art.CreateSolverVelocityIterationCountAttr(vel_iters)
                art.CreateEnabledSelfCollisionsAttr(False)
        if args.gravity:
            log(f"gravity {args.gravity} on {n_bodies} robot bodies")
        if args.wrist_cam_source == "stage" and args.robot_model == "ref":
            fail("--wrist-cam-source stage needs --robot-model stage (the saved wrist camera is on the stage's robot)")
        if args.match_reference:
            if args.wrist_cam_source == "stage":
                pass  # keep --wrist-cam
            elif args.robot_model == "ref":
                args.wrist_cam = add_ref_camera(f"{args.robot}/Gripper/Robotiq_2F_85/base_link", "wrist")
            else:
                # The stage's Robotiq base_link is NVIDIA's with relabelled axes (x_ref -> z, y_ref -> -y,
                # z_ref -> x: finger_joint sits at (0.0547, 0.0306, 0) in theirs and (0, -0.0306, 0.0547) in ours),
                # so the camera keeps the same pose relative to the gripper.
                relabel = Gf.Quatd(0.0, Gf.Vec3d(math.sqrt(0.5), 0.0, math.sqrt(0.5)))
                args.wrist_cam = add_ref_camera(f"{args.robot}/Robotiq_2F_85/base_link", "wrist", relabel)
        if args.ref_ext_cam:
            args.ext_cam = add_ref_camera(f"{args.robot}/panda_link0", "exterior")
        if args.policy == "cosmos":
            args.ext_cam_2 = add_ref_camera(f"{args.robot}/panda_link0", "exterior_2")
        log(f"cameras: exterior {args.ext_cam}, wrist {args.wrist_cam}"
            + (f", exterior 2 {args.ext_cam_2}" if args.policy == "cosmos" else ""))


if args.match_reference:
    for name, value in (("robot_model", "ref"), ("arm_gains", "ref"), ("gravity", "off"), ("solver", "ref"),
                        ("wrist_cam_source", "ref"), ("gripper", "ref"), ("physics_hz", REF_PHYSICS_HZ)):
        if getattr(args, name) is None:
            setattr(args, name, value)
args.robot_model = args.robot_model or "stage"
args.wrist_cam_source = args.wrist_cam_source or "stage"
args.gripper = args.gripper or "stage"
args.physics_hz = args.physics_hz or 60
if args.policy == "cosmos":
    if args.actions == "velocity" and "--actions" in sys.argv:
        fail("--policy cosmos returns joint positions; drop --actions velocity")
    args.actions = "position"
    args.ref_ext_cam = True  # RoboLab's left shoulder camera is Arena's external camera
    args.open_loop = args.open_loop or COSMOS_OPEN_LOOP
configure_robot()
while is_stage_loading():
    simulation_app.update()
if args.open_loop is None:
    args.open_loop = REF_OPEN_LOOP if args.match_reference else 8

SimulationManager.set_physics_dt(1.0 / args.physics_hz)

H, W = args.resolution
camera_paths = {"exterior": args.ext_cam, "wrist": args.wrist_cam}
if args.policy == "cosmos":
    camera_paths["exterior_2"] = args.ext_cam_2
cams = {name: CameraSensor(RtxCamera(path), resolution=(H, W), annotators=["rgb"])
        for name, path in camera_paths.items()}

robot = Articulation(args.robot)
dof_names = list(robot.dof_names)
missing = [n for n in ARM_JOINTS + [GRIPPER_JOINT] if n not in dof_names]
if missing:
    fail(f"robot has no DOF(s) {missing}; its DOFs are {dof_names} (is the Gripper variant robotiq_2f_85?)")
arm_idx = [dof_names.index(n) for n in ARM_JOINTS]
grip_idx = [dof_names.index(GRIPPER_JOINT)]

# Objects. Blocks are tracked through physics. A bin is its USD box from before play, shifted with its rigid body if
# it has one (assumes the bin is not tipped over).
bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])


def usd_box(path: str) -> tuple[np.ndarray, np.ndarray]:
    r = bbox_cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def rigid_body(path: str):
    body = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies())
                 if p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
    if body is None:
        return None, None
    p0 = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    return RigidPrim(str(body.GetPath())), np.array(p0)


blocks, bins = {}, {}
for path in block_paths:
    body, _ = rigid_body(path)
    if body is None:
        fail(f"no rigid body under block {path}")
    lo, hi = usd_box(path)
    blocks[short(path)] = {"body": body, "size": hi - lo}
for path in bin_paths:
    body, p0 = rigid_body(path)
    lo, hi = usd_box(path)
    bins[short(path)] = {"body": body, "p0": p0, "lo": lo, "hi": hi}


def block_positions() -> dict[str, np.ndarray]:
    return {n: to_np(b["body"].get_world_poses()[0]).reshape(-1)[:3].astype(float) for n, b in blocks.items()}


def bin_box(name: str) -> tuple[np.ndarray, np.ndarray]:
    b = bins[name]
    if b["body"] is None:
        return b["lo"], b["hi"]
    shift = to_np(b["body"].get_world_poses()[0]).reshape(-1)[:3].astype(float) - b["p0"]
    return b["lo"] + shift, b["hi"] + shift


def in_bin(p: np.ndarray, name: str) -> bool:
    lo, hi = bin_box(name)
    return bool(np.all(p[:2] > lo[:2] + 0.01) and np.all(p[:2] < hi[:2] - 0.01) and lo[2] - 0.01 < p[2] < hi[2])


def on_block(pos: dict, top: str, bottom: str) -> bool:
    """top rests on bottom: centres within half a block width sideways and one block height (+-30%) apart."""
    st, sb = blocks[top]["size"], blocks[bottom]["size"]
    h = (st[2] + sb[2]) / 2
    dz = pos[top][2] - pos[bottom][2]
    return bool(np.linalg.norm(pos[top][:2] - pos[bottom][:2]) < 0.25 * (st[0] + sb[0]) and 0.7 * h < dz < 1.3 * h)


def bin_pose(name: str) -> tuple[np.ndarray, float]:
    """Position of the bin's rigid body and its tilt from upright in degrees."""
    b = bins[name]
    if b["body"] is None:
        return (b["lo"] + b["hi"]) / 2, 0.0
    p, q = b["body"].get_world_poses()
    _, x, y, _ = to_np(q).reshape(-1)[:4].astype(float)  # (w, x, y, z)
    return to_np(p).reshape(-1)[:3].astype(float), math.degrees(math.acos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def bin_on(top: str, bottom: str) -> bool:
    """top bin stacked on (or nested in) bottom: upright, raised by 30-130% of the bottom's height and centred
    within 30% of the smaller footprint side."""
    (pt, tilt), (pb, _) = bin_pose(top), bin_pose(bottom)
    st, sb = bins[top]["hi"] - bins[top]["lo"], bins[bottom]["hi"] - bins[bottom]["lo"]
    side = min(st[0], st[1], sb[0], sb[1])
    return bool(tilt < 20 and np.linalg.norm(pt[:2] - pb[:2]) < 0.3 * side and 0.3 * sb[2] < pt[2] - pb[2] < 1.3 * sb[2])


def goal_met(goal: tuple, pos: dict) -> bool:
    if goal[0] == "in":
        return in_bin(pos[goal[1]], goal[2])
    if goal[0] == "on":
        return bin_on(goal[1], goal[2]) if goal[1] in bins else on_block(pos, goal[1], goal[2])
    if goal[0] == "binstack":
        return any(bin_on(a, b) for a in bins for b in bins if a != b)
    order = sorted(pos, key=lambda n: pos[n][2])  # tower: every block on the one below it
    return all(on_block(pos, upper, lower) for lower, upper in zip(order, order[1:]))


def bin_placement(name: str, start: dict) -> str:
    p, tilt = bin_pose(name)
    for other in bins:
        if other != name and bin_on(name, other):
            return f"on {other}"
    if tilt > 20:
        return f"tipped {tilt:.0f} deg"
    moved = np.linalg.norm(p - start[name])
    return "table" if moved < 0.01 else f"table, moved {moved * 100:.0f} cm"


def placement(name: str, pos: dict, start: dict) -> str:
    p = pos[name]
    for b in bins:
        if in_bin(p, b):
            return f"in {b}"
    for other in blocks:
        if other != name and on_block(pos, name, other):
            return f"on {other}"
    if p[2] < start[name][2] - 0.03 or np.any(np.abs(p[:2]) > 1.5):
        return "off table"
    moved = np.linalg.norm(p - start[name])
    return "table" if moved < 0.01 else f"table, moved {moved * 100:.0f} cm"


bin_goals = any(g[0] == "binstack" or (g[0] == "on" and g[1] in bins) for g in goals)
# for block_max_z / block_final
primary = next((g[1] for g in goals if g[0] in ("in", "on") and g[1] in blocks), next(iter(blocks), None))

# ---------------------------------------------------------------- start
app_utils.play()
simulation_app.update()
t0 = SimulationManager.get_simulation_time()
simulation_app.update()
dt_update = SimulationManager.get_simulation_time() - t0
if dt_update <= 0:
    dt_update = 1.0 / 60.0
    log("WARNING: simulation time did not advance during an update; assuming 1/60 s per update")
updates_per_step = max(1, round((1.0 / CONTROL_HZ) / dt_update))

arm_lo, arm_hi = (to_np(x).reshape(-1) for x in robot.get_dof_limits(dof_indices=arm_idx))
grip_hi = float(to_np(robot.get_dof_limits(dof_indices=grip_idx)[1]).reshape(-1)[0])
if args.arm_gains:
    k, d = (REF_STIFFNESS, REF_DAMPING) if args.arm_gains == "ref" else (ORIG_STIFFNESS, ORIG_DAMPING)
    robot.set_dof_gains(stiffnesses=np.full(7, k, np.float32), dampings=np.full(7, d, np.float32), dof_indices=arm_idx)
if args.match_reference:
    robot.set_dof_max_velocities(np.array(REF_MAX_VEL, np.float32), dof_indices=arm_idx)
    robot.set_dof_max_efforts(np.array(REF_MAX_EFFORT, np.float32), dof_indices=arm_idx)
if args.gripper == "ref":
    robot.set_dof_gains(stiffnesses=np.array([REF_GRIPPER_STIFFNESS], np.float32),
                        dampings=np.array([REF_GRIPPER_DAMPING], np.float32), dof_indices=grip_idx)
    robot.set_dof_max_efforts(np.array([REF_GRIPPER_EFFORT], np.float32), dof_indices=grip_idx)
    robot.set_dof_max_velocities(np.array([REF_GRIPPER_MAX_VEL], np.float32), dof_indices=grip_idx)
    grip_hi = REF_GRIPPER_CLOSED
arm_k, arm_d = (np.round(to_np(x).reshape(-1).astype(float), 3).tolist() for x in robot.get_dof_gains(dof_indices=arm_idx))
log(f"arm gains (per rad): stiffness {arm_k} damping {arm_d}; solver iterations (pos, vel) "
    f"{[to_np(x).reshape(-1).tolist() for x in robot.get_solver_iteration_counts()]}")

if args.start_pose != "stage":
    pose = np.array(DROID_HOME if args.start_pose == "droid" else np.deg2rad(RELAXED_DEG), dtype=np.float32)
    robot.set_dof_positions(pose, dof_indices=arm_idx)
    robot.set_dof_velocities(np.zeros(7, dtype=np.float32), dof_indices=arm_idx)
    robot.set_dof_position_targets(pose, dof_indices=arm_idx)
robot.set_dof_position_targets(0.0, dof_indices=grip_idx)  # open
for _ in range(30):  # 0.5 s: let the arm settle and the block land
    simulation_app.update()


def grab(name: str) -> np.ndarray | None:
    data, _ = cams[name].get_data("rgb")
    return None if data is None else np.ascontiguousarray(to_np(data)[..., :3]).astype(np.uint8)


def observe():
    q = to_np(robot.get_dof_positions(dof_indices=arm_idx)).reshape(-1)
    g = float(to_np(robot.get_dof_positions(dof_indices=grip_idx)).reshape(-1)[0])
    return q, float(np.clip(g / grip_hi, 0.0, 1.0)), {name: grab(name) for name in cams}


def cosmos_image(imgs: dict) -> np.ndarray:
    """RoboLab's Cosmos3Client layout: wrist view on top, the two shoulder views at half size side by side below."""
    wrist = image_tools.resize_with_pad(imgs["wrist"], COSMOS_VIEW_H, COSMOS_VIEW_W)
    halves = [cv2.resize(image_tools.resize_with_pad(imgs[n], COSMOS_VIEW_H, COSMOS_VIEW_W),
                         (COSMOS_VIEW_W // 2, COSMOS_VIEW_H // 2), interpolation=cv2.INTER_LINEAR)
              for n in ("exterior", "exterior_2")]
    return np.concatenate([wrist, np.concatenate(halves, axis=1)])


for _ in range(60):  # the first rendered frames can lag behind the first updates
    if all(grab(name) is not None for name in cams):
        break
    simulation_app.update()
else:
    fail("cameras returned no images after 60 updates")

log(f"{len(dof_names)} DOFs: {dof_names}")
log(f"arm limits (rad): lo {np.round(arm_lo.astype(float), 3).tolist()} hi {np.round(arm_hi.astype(float), 3).tolist()}; "
    f"{GRIPPER_JOINT} closed at {grip_hi:.3f} rad")
log(f"physics dt {SimulationManager.get_physics_dt() * 1000:.2f} ms; {dt_update * 1000:.2f} ms sim time per update "
    f"-> {updates_per_step} updates per 15 Hz control step")
start_pos = block_positions()
bin_start = {n: bin_pose(n)[0] for n in bins}
for name in bins:
    lo, hi = bin_box(name)
    log(f"bin {name}: box {np.round(lo, 3).tolist()} .. {np.round(hi, 3).tolist()}, "
        + (f"rigid body at {np.round(bin_start[name], 3).tolist()}, orientation (w, x, y, z) "
           f"{np.round(to_np(bins[name]['body'].get_world_poses()[1]).reshape(-1).astype(float), 3).tolist()}, "
           f"tilt {bin_pose(name)[1]:.1f} deg" if bins[name]["body"] else "static"))
for name, p in start_pos.items():
    log(f"block {name}: at {np.round(p, 3).tolist()}, size {np.round(blocks[name]['size'], 3).tolist()}")
log(f"goals: {goal_specs}")

run_dir = Path(args.out) / (time.strftime("%Y%m%d_%H%M%S") + ("_preview" if args.preview else "")
                            + (f"_{args.tag}" if args.tag else ""))
run_dir.mkdir(parents=True, exist_ok=True)

if args.preview:
    q, grip, imgs = observe()
    for name, img in imgs.items():
        cv2.imwrite(str(run_dir / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(run_dir / f"{name}_policy224.png"),
                    cv2.cvtColor(image_tools.resize_with_pad(img, 224, 224), cv2.COLOR_RGB2BGR))
    if args.policy == "cosmos":
        cv2.imwrite(str(run_dir / "cosmos_input.png"), cv2.cvtColor(cosmos_image(imgs), cv2.COLOR_RGB2BGR))
    log(f"joints {np.round(q, 3).tolist()} gripper {grip:.2f}; images in {run_dir}")
    app_utils.stop()
    simulation_app.close()
    sys.exit(0)

# ---------------------------------------------------------------- policy loop
log(f"connecting to policy server {args.host}:{args.port} (waits until it is up)")
client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
log(f"server metadata: {client.get_server_metadata()}")

video_avi = run_dir / "video.avi"
video_views = [n for n in ("exterior", "wrist", "exterior_2") if n in cams]  # left shoulder | wrist | right
video = cv2.VideoWriter(str(video_avi), cv2.VideoWriter_fourcc(*"MJPG"), CONTROL_HZ, (len(video_views) * W, H))
session_id = f"run_droid-{run_dir.name}"
chunk, used, infer_ms = None, 0, []
streak, success_step = 0, None
max_z = {n: float(p[2]) for n, p in start_pos.items()}
bin_max_lift = {n: 0.0 for n in bins}
pos, met = start_pos, []
log(f'prompt: "{args.prompt}", start pose: {args.start_pose}, {args.actions} actions, up to {args.max_steps} steps')
log(f"setup: robot {args.robot_model}, arm gains {args.arm_gains or 'as saved'}, gravity {args.gravity or 'as saved'}, "
    f"solver {args.solver or 'as saved'}, wrist cam {args.wrist_cam_source} ({args.wrist_cam}), exterior cam "
    f"{args.ext_cam}, gripper {args.gripper} (closes at {grip_hi:.3f} rad), physics {args.physics_hz} Hz, "
    f"open loop {args.open_loop}, policy {args.policy}" + (f" (cfg {args.cfg})" if args.policy == "cosmos" else ""))
server_settings = None

for step in range(args.max_steps):
    q, grip, imgs = observe()
    video.write(cv2.cvtColor(np.concatenate([imgs[n] for n in video_views], axis=1), cv2.COLOR_RGB2BGR))

    if chunk is None or used >= min(args.open_loop, len(chunk)):
        t = time.perf_counter()
        if args.policy == "cosmos":
            request = {
                "observation/image": cosmos_image(imgs),
                "observation/joint_position": q.astype(np.float32),
                "observation/gripper_position": np.array([grip], dtype=np.float32),
                "prompt": args.prompt,
                "session_id": session_id,
            }
            if args.cfg is not None:
                request["guidance"] = args.cfg
            reply = client.infer(request)
            if reply.get("type") == "error":
                fail(f"policy server error: {reply.get('message')}")
            chunk = np.asarray(reply["action"])
            if server_settings is None:
                server_settings = reply.get("settings")
                log(f"server sampling settings: {server_settings}; chunk {chunk.shape}")
        else:
            chunk = np.asarray(client.infer({
                "observation/exterior_image_1_left": image_tools.resize_with_pad(imgs["exterior"], 224, 224),
                "observation/wrist_image_left": image_tools.resize_with_pad(imgs["wrist"], 224, 224),
                "observation/joint_position": q.astype(np.float64),
                "observation/gripper_position": np.array([grip], dtype=np.float64),
                "prompt": args.prompt,
            })["actions"])
        infer_ms.append((time.perf_counter() - t) * 1000)
        used = 0
        if args.actions == "position" and len(infer_ms) == 1:
            # Absolute targets start next to the current pose; deltas or velocities would not.
            log(f"first chunk, first target - current joints (rad): {np.round(chunk[0, :7] - q, 3).tolist()}")

    if args.actions == "position":
        action = chunk[used]
        target = np.clip(action[:7], arm_lo, arm_hi).astype(np.float32)
    else:
        action = np.clip(chunk[used], -1.0, 1.0)
        target = np.clip(q + MAX_JOINT_DELTA * action[:7], arm_lo, arm_hi).astype(np.float32)
    used += 1
    robot.set_dof_position_targets(target, dof_indices=arm_idx)
    robot.set_dof_position_targets(grip_hi if action[7] > 0.5 else 0.0, dof_indices=grip_idx)
    for _ in range(updates_per_step):
        simulation_app.update()

    pos = block_positions()
    for n, p in pos.items():
        max_z[n] = max(max_z[n], float(p[2]))
    if bin_goals:
        for n in bins:
            bin_max_lift[n] = max(bin_max_lift[n], float(bin_pose(n)[0][2] - bin_start[n][2]))
    met = [goal_met(g, pos) for g in goals]
    # Stacks only count once released; a block in a bin counts as before (it is below the rim either way).
    released = action[7] <= 0.5 or all(g[0] == "in" for g in goals)
    streak = streak + 1 if all(met) and released else 0
    if streak >= CONTROL_HZ:  # held for a full second
        success_step = step
    if step % CONTROL_HZ == 0 or success_step is not None:
        log(f"t={step / CONTROL_HZ:5.1f}s gripper {grip:.2f} "
            + " ".join(f"{n.removesuffix('_block')} {np.round(p, 2).tolist()}" for n, p in pos.items())
            + ("".join(f" {n} {np.round(bin_pose(n)[0], 2).tolist()} tilt {bin_pose(n)[1]:.0f}" for n in bins)
               if bin_goals else "")
            + f" goals {''.join('1' if m else '0' for m in met)} policy {infer_ms[-1]:.0f} ms")
    if success_step is not None:
        break

video.release()
video_out = video_avi
if shutil.which("ffmpeg"):
    mp4 = run_dir / "video.mp4"
    if subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_avi), "-c:v", "libx264",
                       "-pix_fmt", "yuv420p", str(mp4)]).returncode == 0:
        video_avi.unlink()
        video_out = mp4

summary = {
    "tag": args.tag,
    "prompt": args.prompt,
    "usd": args.usd,
    "start_pose": args.start_pose,
    "actions": args.actions,
    "match_reference": args.match_reference,
    "robot_model": args.robot_model,
    "arm_gains_setting": args.arm_gains,
    "gravity": args.gravity,
    "solver": args.solver,
    "wrist_cam_source": args.wrist_cam_source,
    "gripper": args.gripper,
    "gripper_closed_rad": round(grip_hi, 3),
    "physics_hz": args.physics_hz,
    "goals": goal_specs,
    "goals_met_final": met,
    "placements": {n: placement(n, pos, start_pos) for n in blocks},
    "blocks_final": {n: np.round(p, 3).tolist() for n, p in pos.items()},
    "blocks_max_z": {n: round(z, 3) for n, z in max_z.items()},
    "bin_placements": {n: bin_placement(n, bin_start) for n in bins},
    "bins_final": {n: np.round(bin_pose(n)[0], 3).tolist() for n in bins},
    "bins_max_lift": {n: round(z, 3) for n, z in bin_max_lift.items()} if bin_goals else None,
    "block_max_z": round(max_z[primary], 3) if primary else None,
    "block_final": np.round(pos[primary], 3).tolist() if primary else None,
    "robot": args.robot,
    "cameras": dict(camera_paths),
    "policy": args.policy,
    "server_settings": server_settings,
    "open_loop": args.open_loop,
    "arm_gains": {"stiffness": arm_k, "damping": arm_d},
    "steps": step + 1,
    "sim_seconds": round((step + 1) / CONTROL_HZ, 2),
    "success": success_step is not None,
    "success_step": success_step,
    "policy_calls": len(infer_ms),
    "policy_ms_median": round(float(np.median(infer_ms)), 1) if infer_ms else None,
    "policy_ms_first": round(infer_ms[0], 1) if infer_ms else None,
    "updates_per_step": updates_per_step,
    "video": str(video_out),
}
(run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
log(f"final placements: {summary['placements']}, bins {summary['bin_placements']}; goals met {met}")
log(f"{'SUCCESS' if summary['success'] else 'no success'} after {summary['sim_seconds']} s; {run_dir}")

app_utils.stop()
simulation_app.close()
