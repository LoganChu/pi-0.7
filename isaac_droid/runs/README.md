# Runs

Every finished episode of run_droid.py, filed by experiment. File names read
`<condition>__<episode>__<OK|FAIL>_<sim seconds>[_wrong_bin]__<original run id>` and each `.mp4` has a
`.json` of the same name (run_droid.py's summary plus `group`, `condition`, `batch`, `log`; paths relative to
isaac_droid/). `smoke` is an
episode run by hand before its batch; `single` an early one-off. Regenerate with `python3 organize_runs.py`
after new batches; logs stay in `logs/<batch>_<episode>.log`.

| group | episodes | succeeded |
|---|---:|---:|
| [Original stage setup, before matching the reference](#original-stage-setup-before-matching-the-reference) | 9 | 0 |
| [Reference setup, first five episodes](#reference-setup-first-five-episodes) | 5 | 5 |
| [Ablation 1: leave one reference factor out](#ablation-1-leave-one-reference-factor-out) | 40 | 35 |
| [Ablation 2: the user's robot inside the reference harness](#ablation-2-the-users-robot-inside-the-reference-harness) | 35 | 23 |
| [Prompt tests, openpi pi05_droid joint-position checkpoint](#prompt-tests-openpi-pi05_droid-joint-position-checkpoint) | 57 | 16 |
| [Prompt tests, NVIDIA Cosmos3-Edge-Policy-DROID](#prompt-tests-nvidia-cosmos3-edge-policy-droid) | 56 | 15 |

## Original stage setup, before matching the reference

robot_pick_and_place.usd as saved: the stock Isaac Franka + Robotiq 2F-85, stiff arm gains, gravity on, 60 Hz physics and the stage's own cameras. One red cube, prompt "pick up the red cube and put it in the purple box". No episode succeeded.

### `velocity_ckpt_generic_prompt` (0/1 succeeded)

joint-velocity pi05_droid checkpoint, first try, prompt "pick up the cube and put it in the box". Batch `episode1`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| single | FAIL | 30 s | - | [20261124_224536](01_original_stage_setup/velocity_ckpt_generic_prompt__single__FAIL_30s__20261124_224536.mp4) |

### `velocity_ckpt` (0/6 succeeded)

joint-velocity pi05_droid checkpoint. Batch `batch`, `episode2`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| single | FAIL | 30 s | - | [20261124_232355](01_original_stage_setup/velocity_ckpt__single__FAIL_30s__20261124_232355.mp4) |
| ep1 | FAIL | 30 s | - | [20261124_233249](01_original_stage_setup/velocity_ckpt__ep1__FAIL_30s__20261124_233249.mp4) |
| ep2 | FAIL | 30 s | - | [20261124_233340](01_original_stage_setup/velocity_ckpt__ep2__FAIL_30s__20261124_233340.mp4) |
| ep3 | FAIL | 30 s | - | [20261124_233434](01_original_stage_setup/velocity_ckpt__ep3__FAIL_30s__20261124_233434.mp4) |
| ep4 | FAIL | 30 s | - | [20261124_233530](01_original_stage_setup/velocity_ckpt__ep4__FAIL_30s__20261124_233530.mp4) |
| ep5 | FAIL | 30 s | - | [20261124_233625](01_original_stage_setup/velocity_ckpt__ep5__FAIL_30s__20261124_233625.mp4) |

### `jointpos_ckpt` (0/1 succeeded)

joint-position checkpoint, same stage. Batch `episode_jointpos`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 30 s | - | [20261125_114718](01_original_stage_setup/jointpos_ckpt__ep1__FAIL_30s__20261125_114718.mp4) |

### `jointpos_ckpt_wide_fov` (0/1 succeeded)

joint-position checkpoint, external camera with a wider field of view. Batch `episode_jointpos_widefov`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 30 s | - | [20261125_124233](01_original_stage_setup/jointpos_ckpt_wide_fov__ep1__FAIL_30s__20261125_124233.mp4) |

## Reference setup, first five episodes

First batch with `--match-reference --ref-ext-cam --actions position`: NVIDIA's DROID robot model, Isaac Lab-Arena's cameras and gains, the joint-position checkpoint. Same single-cube prompt. 5/5.

### `reference_setup` (5/5 succeeded)

NVIDIA DROID robot, Arena cameras and gains, joint-position checkpoint. Batch `ref_jointpos`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 6.3 s | - | [20261125_142129](02_reference_setup_first_batch/reference_setup__ep1__OK_6.3s__20261125_142129.mp4) |
| ep2 | OK | 9.2 s | - | [20261125_142156](02_reference_setup_first_batch/reference_setup__ep2__OK_9.2s__20261125_142156.mp4) |
| ep3 | OK | 18.1 s | - | [20261125_142231](02_reference_setup_first_batch/reference_setup__ep3__OK_18.1s__20261125_142231.mp4) |
| ep4 | OK | 7.3 s | - | [20261125_142331](02_reference_setup_first_batch/reference_setup__ep4__OK_7.3s__20261125_142331.mp4) |
| ep5 | OK | 8.8 s | - | [20261125_142400](02_reference_setup_first_batch/reference_setup__ep5__OK_8.8s__20261125_142400.mp4) |

## Ablation 1: leave one reference factor out

ablation.sh. Starting from the reference setup, each condition reverts one factor to the original stage setting; the two `velocity_ckpt` conditions swap the joint-position checkpoint for the joint-velocity pi05_droid checkpoint. Single-cube prompt, 5 episodes each.

### `full_reference` (5/5 succeeded)

every reference factor in place. Batch `abl_full`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 8.1 s | cube lifted to 0.23 m | [20261125_143439](03_ablation_reference_setup/full_reference__ep1__OK_8.1s__20261125_143439.mp4) |
| ep2 | OK | 7.8 s | cube lifted to 0.26 m | [20261125_143511](03_ablation_reference_setup/full_reference__ep2__OK_7.8s__20261125_143511.mp4) |
| ep3 | OK | 7.1 s | cube lifted to 0.23 m | [20261125_143542](03_ablation_reference_setup/full_reference__ep3__OK_7.1s__20261125_143542.mp4) |
| ep4 | OK | 12.5 s | cube lifted to 0.19 m | [20261125_143612](03_ablation_reference_setup/full_reference__ep4__OK_12.5s__20261125_143612.mp4) |
| ep5 | OK | 8.9 s | cube lifted to 0.30 m | [20261125_143656](03_ablation_reference_setup/full_reference__ep5__OK_8.9s__20261125_143656.mp4) |

### `revert_arm_gains` (5/5 succeeded)

original stiff arm gains (22918 instead of Arena's 400 per rad). Batch `abl_no_gains`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 13.7 s | cube lifted to 0.23 m | [20261125_143731](03_ablation_reference_setup/revert_arm_gains__ep1__OK_13.7s__20261125_143731.mp4) |
| ep2 | OK | 6.9 s | cube lifted to 0.24 m | [20261125_143818](03_ablation_reference_setup/revert_arm_gains__ep2__OK_6.9s__20261125_143818.mp4) |
| ep3 | OK | 8.1 s | cube lifted to 0.25 m | [20261125_143846](03_ablation_reference_setup/revert_arm_gains__ep3__OK_8.1s__20261125_143846.mp4) |
| ep4 | OK | 8.3 s | cube lifted to 0.26 m | [20261125_143918](03_ablation_reference_setup/revert_arm_gains__ep4__OK_8.3s__20261125_143918.mp4) |
| ep5 | OK | 7.1 s | cube lifted to 0.22 m | [20261125_143950](03_ablation_reference_setup/revert_arm_gains__ep5__OK_7.1s__20261125_143950.mp4) |

### `revert_gravity_on` (1/5 succeeded)

gravity on the robot's links. Batch `abl_no_gravity`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 30 s | cube lifted to 0.11 m | [20261125_144018](03_ablation_reference_setup/revert_gravity_on__ep1__FAIL_30s__20261125_144018.mp4) |
| ep2 | FAIL | 30 s | cube lifted to 0.27 m | [20261125_144138](03_ablation_reference_setup/revert_gravity_on__ep2__FAIL_30s__20261125_144138.mp4) |
| ep3 | OK | 11.4 s | cube lifted to 0.15 m | [20261125_144257](03_ablation_reference_setup/revert_gravity_on__ep3__OK_11.4s__20261125_144257.mp4) |
| ep4 | FAIL | 30 s | cube lifted to 0.15 m | [20261125_144343](03_ablation_reference_setup/revert_gravity_on__ep4__FAIL_30s__20261125_144343.mp4) |
| ep5 | FAIL | 30 s | cube lifted to 0.20 m | [20261125_144521](03_ablation_reference_setup/revert_gravity_on__ep5__FAIL_30s__20261125_144521.mp4) |

### `revert_solver` (5/5 succeeded)

the stage's original solver settings. Batch `abl_no_solver`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 13.1 s | cube lifted to 0.27 m | [20261125_144644](03_ablation_reference_setup/revert_solver__ep1__OK_13.1s__20261125_144644.mp4) |
| ep2 | OK | 8.5 s | cube lifted to 0.27 m | [20261125_144718](03_ablation_reference_setup/revert_solver__ep2__OK_8.5s__20261125_144718.mp4) |
| ep3 | OK | 12.6 s | cube lifted to 0.22 m | [20261125_144744](03_ablation_reference_setup/revert_solver__ep3__OK_12.6s__20261125_144744.mp4) |
| ep4 | OK | 7.8 s | cube lifted to 0.22 m | [20261125_144816](03_ablation_reference_setup/revert_solver__ep4__OK_7.8s__20261125_144816.mp4) |
| ep5 | OK | 8.5 s | cube lifted to 0.26 m | [20261125_144841](03_ablation_reference_setup/revert_solver__ep5__OK_8.5s__20261125_144841.mp4) |

### `revert_gains_gravity_solver` (5/5 succeeded)

original gains, gravity on and original solver together. Batch `abl_no_arm`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 9.3 s | cube lifted to 0.24 m | [20261125_144906](03_ablation_reference_setup/revert_gains_gravity_solver__ep1__OK_9.3s__20261125_144906.mp4) |
| ep2 | OK | 9.5 s | cube lifted to 0.24 m | [20261125_144933](03_ablation_reference_setup/revert_gains_gravity_solver__ep2__OK_9.5s__20261125_144933.mp4) |
| ep3 | OK | 8.8 s | cube lifted to 0.26 m | [20261125_145001](03_ablation_reference_setup/revert_gains_gravity_solver__ep3__OK_8.8s__20261125_145001.mp4) |
| ep4 | OK | 13.5 s | cube lifted to 0.25 m | [20261125_145027](03_ablation_reference_setup/revert_gains_gravity_solver__ep4__OK_13.5s__20261125_145027.mp4) |
| ep5 | OK | 11.4 s | cube lifted to 0.25 m | [20261125_145101](03_ablation_reference_setup/revert_gains_gravity_solver__ep5__OK_11.4s__20261125_145101.mp4) |

### `revert_robot_model` (4/5 succeeded)

the stage's Franka + Robotiq model (gripper mounted on the flange at 45 deg) instead of NVIDIA's. Batch `abl_no_mount`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 9.5 s | cube lifted to 0.24 m | [20261125_145132](03_ablation_reference_setup/revert_robot_model__ep1__OK_9.5s__20261125_145132.mp4) |
| ep2 | OK | 13.6 s | cube lifted to 0.25 m | [20261125_145203](03_ablation_reference_setup/revert_robot_model__ep2__OK_13.6s__20261125_145203.mp4) |
| ep3 | FAIL | 30 s | cube lifted to 0.19 m | [20261125_145247](03_ablation_reference_setup/revert_robot_model__ep3__FAIL_30s__20261125_145247.mp4) |
| ep4 | OK | 12.8 s | cube lifted to 0.24 m | [20261125_145406](03_ablation_reference_setup/revert_robot_model__ep4__OK_12.8s__20261125_145406.mp4) |
| ep5 | OK | 9.3 s | cube lifted to 0.22 m | [20261125_145447](03_ablation_reference_setup/revert_robot_model__ep5__OK_9.3s__20261125_145447.mp4) |

### `velocity_ckpt_openloop15` (5/5 succeeded)

joint-velocity pi05_droid checkpoint, 15 actions per chunk. Batch `abl_no_ckpt`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 14.1 s | cube lifted to 0.27 m | [20261125_145608](03_ablation_reference_setup/velocity_ckpt_openloop15__ep1__OK_14.1s__20261125_145608.mp4) |
| ep2 | OK | 10.6 s | cube lifted to 0.27 m | [20261125_145704](03_ablation_reference_setup/velocity_ckpt_openloop15__ep2__OK_10.6s__20261125_145704.mp4) |
| ep3 | OK | 14.1 s | cube lifted to 0.24 m | [20261125_145740](03_ablation_reference_setup/velocity_ckpt_openloop15__ep3__OK_14.1s__20261125_145740.mp4) |
| ep4 | OK | 20.9 s | cube lifted to 0.26 m | [20261125_145825](03_ablation_reference_setup/velocity_ckpt_openloop15__ep4__OK_20.9s__20261125_145825.mp4) |
| ep5 | OK | 18.9 s | cube lifted to 0.27 m | [20261125_145927](03_ablation_reference_setup/velocity_ckpt_openloop15__ep5__OK_18.9s__20261125_145927.mp4) |

### `velocity_ckpt_openloop8` (5/5 succeeded)

joint-velocity pi05_droid checkpoint, 8 actions per chunk. Batch `abl_no_ckpt_ol8`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 14.7 s | cube lifted to 0.23 m | [20261125_150022](03_ablation_reference_setup/velocity_ckpt_openloop8__ep1__OK_14.7s__20261125_150022.mp4) |
| ep2 | OK | 14.5 s | cube lifted to 0.28 m | [20261125_150111](03_ablation_reference_setup/velocity_ckpt_openloop8__ep2__OK_14.5s__20261125_150111.mp4) |
| ep3 | OK | 13.7 s | cube lifted to 0.24 m | [20261125_150200](03_ablation_reference_setup/velocity_ckpt_openloop8__ep3__OK_13.7s__20261125_150200.mp4) |
| ep4 | OK | 12.7 s | cube lifted to 0.24 m | [20261125_150245](03_ablation_reference_setup/velocity_ckpt_openloop8__ep4__OK_12.7s__20261125_150245.mp4) |
| ep5 | OK | 16.2 s | cube lifted to 0.25 m | [20261125_150328](03_ablation_reference_setup/velocity_ckpt_openloop8__ep5__OK_16.2s__20261125_150328.mp4) |

## Ablation 2: the user's robot inside the reference harness

ablation2.sh. The stage's robot model and arm settings (stiff gains, gravity on, original solver) with the joint-position checkpoint, inside the reference harness (Arena's external camera, wrist camera, gripper drive, 120 Hz physics, 15-step open loop). Each condition reverts one harness piece; `all_original` reverts all five, which is the original failing setup. Single-cube prompt, 5 episodes each.

### `harness_full` (5/5 succeeded)

all five harness pieces from the reference. Batch `abl2_h_base`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 12.6 s | cube lifted to 0.31 m | [20261125_151356](04_ablation_user_robot_in_harness/harness_full__ep1__OK_12.6s__20261125_151356.mp4) |
| ep2 | OK | 15.4 s | cube lifted to 0.27 m | [20261125_151440](04_ablation_user_robot_in_harness/harness_full__ep2__OK_15.4s__20261125_151440.mp4) |
| ep3 | OK | 13.5 s | cube lifted to 0.28 m | [20261125_151520](04_ablation_user_robot_in_harness/harness_full__ep3__OK_13.5s__20261125_151520.mp4) |
| ep4 | OK | 14.1 s | cube lifted to 0.22 m | [20261125_151554](04_ablation_user_robot_in_harness/harness_full__ep4__OK_14.1s__20261125_151554.mp4) |
| ep5 | OK | 12.9 s | cube lifted to 0.27 m | [20261125_151629](04_ablation_user_robot_in_harness/harness_full__ep5__OK_12.9s__20261125_151629.mp4) |

### `revert_ext_camera` (4/5 succeeded)

the stage's /World/Camera as the external camera. Batch `abl2_h_no_extcam`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 10.1 s | cube lifted to 0.20 m | [20261125_151700](04_ablation_user_robot_in_harness/revert_ext_camera__ep1__OK_10.1s__20261125_151700.mp4) |
| ep2 | FAIL | 30 s | cube lifted to 0.22 m | [20261125_151727](04_ablation_user_robot_in_harness/revert_ext_camera__ep2__FAIL_30s__20261125_151727.mp4) |
| ep3 | OK | 14.2 s | cube lifted to 0.27 m | [20261125_151828](04_ablation_user_robot_in_harness/revert_ext_camera__ep3__OK_14.2s__20261125_151828.mp4) |
| ep4 | OK | 8.1 s | cube lifted to 0.21 m | [20261125_151904](04_ablation_user_robot_in_harness/revert_ext_camera__ep4__OK_8.1s__20261125_151904.mp4) |
| ep5 | OK | 9.4 s | cube lifted to 0.20 m | [20261125_151926](04_ablation_user_robot_in_harness/revert_ext_camera__ep5__OK_9.4s__20261125_151926.mp4) |

### `revert_wrist_camera` (0/5 succeeded)

the stage's wrist camera (panda_hand/Camera) instead of Arena's placement. Batch `abl2_h_no_wristcam`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 30 s | cube not lifted | [20261125_151952](04_ablation_user_robot_in_harness/revert_wrist_camera__ep1__FAIL_30s__20261125_151952.mp4) |
| ep2 | FAIL | 30 s | cube not lifted | [20261125_152052](04_ablation_user_robot_in_harness/revert_wrist_camera__ep2__FAIL_30s__20261125_152052.mp4) |
| ep3 | FAIL | 30 s | cube not lifted | [20261125_152151](04_ablation_user_robot_in_harness/revert_wrist_camera__ep3__FAIL_30s__20261125_152151.mp4) |
| ep4 | FAIL | 30 s | cube not lifted | [20261125_152251](04_ablation_user_robot_in_harness/revert_wrist_camera__ep4__FAIL_30s__20261125_152251.mp4) |
| ep5 | FAIL | 30 s | cube not lifted | [20261125_152351](04_ablation_user_robot_in_harness/revert_wrist_camera__ep5__FAIL_30s__20261125_152351.mp4) |

### `revert_gripper` (5/5 succeeded)

the asset's own gripper drive and close limit. Batch `abl2_h_no_gripper`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 15.8 s | cube lifted to 0.23 m | [20261125_152452](04_ablation_user_robot_in_harness/revert_gripper__ep1__OK_15.8s__20261125_152452.mp4) |
| ep2 | OK | 11 s | cube lifted to 0.23 m | [20261125_152529](04_ablation_user_robot_in_harness/revert_gripper__ep2__OK_11s__20261125_152529.mp4) |
| ep3 | OK | 11.8 s | cube lifted to 0.26 m | [20261125_152557](04_ablation_user_robot_in_harness/revert_gripper__ep3__OK_11.8s__20261125_152557.mp4) |
| ep4 | OK | 14.7 s | cube lifted to 0.25 m | [20261125_152628](04_ablation_user_robot_in_harness/revert_gripper__ep4__OK_14.7s__20261125_152628.mp4) |
| ep5 | OK | 9 s | cube lifted to 0.29 m | [20261125_152706](04_ablation_user_robot_in_harness/revert_gripper__ep5__OK_9s__20261125_152706.mp4) |

### `revert_physics_60hz` (5/5 succeeded)

60 Hz physics instead of 120. Batch `abl2_h_no_physics`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 13.6 s | cube lifted to 0.26 m | [20261125_152729](04_ablation_user_robot_in_harness/revert_physics_60hz__ep1__OK_13.6s__20261125_152729.mp4) |
| ep2 | OK | 13.2 s | cube lifted to 0.28 m | [20261125_152757](04_ablation_user_robot_in_harness/revert_physics_60hz__ep2__OK_13.2s__20261125_152757.mp4) |
| ep3 | OK | 13.9 s | cube lifted to 0.26 m | [20261125_152824](04_ablation_user_robot_in_harness/revert_physics_60hz__ep3__OK_13.9s__20261125_152824.mp4) |
| ep4 | OK | 21.9 s | cube lifted to 0.29 m | [20261125_152852](04_ablation_user_robot_in_harness/revert_physics_60hz__ep4__OK_21.9s__20261125_152852.mp4) |
| ep5 | OK | 11.8 s | cube lifted to 0.23 m | [20261125_152932](04_ablation_user_robot_in_harness/revert_physics_60hz__ep5__OK_11.8s__20261125_152932.mp4) |

### `revert_openloop_8` (4/5 succeeded)

8 actions per chunk instead of 15. Batch `abl2_h_no_openloop`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 8.5 s | cube lifted to 0.24 m | [20261125_152956](04_ablation_user_robot_in_harness/revert_openloop_8__ep1__OK_8.5s__20261125_152956.mp4) |
| ep2 | FAIL | 30 s | cube lifted to 0.43 m | [20261125_153022](04_ablation_user_robot_in_harness/revert_openloop_8__ep2__FAIL_30s__20261125_153022.mp4) |
| ep3 | OK | 10.1 s | cube lifted to 0.26 m | [20261125_153127](04_ablation_user_robot_in_harness/revert_openloop_8__ep3__OK_10.1s__20261125_153127.mp4) |
| ep4 | OK | 13.4 s | cube lifted to 0.31 m | [20261125_153154](04_ablation_user_robot_in_harness/revert_openloop_8__ep4__OK_13.4s__20261125_153154.mp4) |
| ep5 | OK | 10.9 s | cube lifted to 0.24 m | [20261125_153228](04_ablation_user_robot_in_harness/revert_openloop_8__ep5__OK_10.9s__20261125_153228.mp4) |

### `all_original` (0/5 succeeded)

all five reverted: the original setup that never succeeded. Batch `abl2_h_all_orig`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 30 s | cube not lifted | [20261125_153257](04_ablation_user_robot_in_harness/all_original__ep1__FAIL_30s__20261125_153257.mp4) |
| ep2 | FAIL | 30 s | cube not lifted | [20261125_153346](04_ablation_user_robot_in_harness/all_original__ep2__FAIL_30s__20261125_153346.mp4) |
| ep3 | FAIL | 30 s | cube not lifted | [20261125_153434](04_ablation_user_robot_in_harness/all_original__ep3__FAIL_30s__20261125_153434.mp4) |
| ep4 | FAIL | 30 s | cube not lifted | [20261125_153523](04_ablation_user_robot_in_harness/all_original__ep4__FAIL_30s__20261125_153523.mp4) |
| ep5 | FAIL | 30 s | cube not lifted | [20261125_153613](04_ablation_user_robot_in_harness/all_original__ep5__FAIL_30s__20261125_153613.mp4) |

## Prompt tests, openpi pi05_droid joint-position checkpoint

prompt_tests.sh. Three cubes (red, green, blue) and two identical magenta bins on the table, reference harness, 11 prompts x 5 episodes (plus one unlogged smoke test per stage change). Left bin = small_KLT (farther from the robot, left in the external camera); right bin = small_KLT_01 (nearer).

### `stack_red_on_green` (3/6 succeeded)

"stack the red cube on top of the green cube" (goal on:red_block:green_block). Batch `pt_s_red_on_green`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| smoke | OK | 6.7 s | blue: table; green: table; red: on green_block | [20261125_171234](05_prompt_tests_openpi_jointpos/stack_red_on_green__smoke__OK_6.7s__20261125_171234.mp4) |
| ep1 | FAIL | 30 s | blue: table, moved 8 cm; green: table, moved 2 cm; red: table, moved 26 cm | [20261125_171309](05_prompt_tests_openpi_jointpos/stack_red_on_green__ep1__FAIL_30s__20261125_171309.mp4) |
| ep2 | OK | 8.8 s | blue: table; green: table; red: on green_block | [20261125_171438](05_prompt_tests_openpi_jointpos/stack_red_on_green__ep2__OK_8.8s__20261125_171438.mp4) |
| ep3 | FAIL | 30 s | blue: table; green: table, moved 2 cm; red: table, moved 17 cm | [20261125_171511](05_prompt_tests_openpi_jointpos/stack_red_on_green__ep3__FAIL_30s__20261125_171511.mp4) |
| ep4 | OK | 24.9 s | blue: table; green: table, moved 7 cm; red: on green_block | [20261125_171644](05_prompt_tests_openpi_jointpos/stack_red_on_green__ep4__OK_24.9s__20261125_171644.mp4) |
| ep5 | FAIL | 30 s | blue: table; green: table, moved 5 cm; red: table, moved 13 cm | [20261125_171800](05_prompt_tests_openpi_jointpos/stack_red_on_green__ep5__FAIL_30s__20261125_171800.mp4) |

### `stack_blue_on_red` (4/5 succeeded)

"put the blue cube on top of the red cube" (goal on:blue_block:red_block). Batch `pt_s_blue_on_red`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 10.5 s | blue: on red_block; green: table; red: table, moved 1 cm | [20261125_171935](05_prompt_tests_openpi_jointpos/stack_blue_on_red__ep1__OK_10.5s__20261125_171935.mp4) |
| ep2 | OK | 13.7 s | blue: on red_block; green: table; red: table | [20261125_172014](05_prompt_tests_openpi_jointpos/stack_blue_on_red__ep2__OK_13.7s__20261125_172014.mp4) |
| ep3 | OK | 10.3 s | blue: on red_block; green: table; red: table | [20261125_172103](05_prompt_tests_openpi_jointpos/stack_blue_on_red__ep3__OK_10.3s__20261125_172103.mp4) |
| ep4 | FAIL | 30 s | blue: table, moved 13 cm; green: table; red: table | [20261125_172140](05_prompt_tests_openpi_jointpos/stack_blue_on_red__ep4__FAIL_30s__20261125_172140.mp4) |
| ep5 | OK | 13 s | blue: on red_block; green: table; red: table | [20261125_172305](05_prompt_tests_openpi_jointpos/stack_blue_on_red__ep5__OK_13s__20261125_172305.mp4) |

### `stack_green_on_blue` (3/5 succeeded)

"stack the green cube on the blue cube" (goal on:green_block:blue_block). Batch `pt_s_green_on_blue`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 24.3 s | blue: table, moved 12 cm; green: on blue_block; red: table | [20261125_172348](05_prompt_tests_openpi_jointpos/stack_green_on_blue__ep1__OK_24.3s__20261125_172348.mp4) |
| ep2 | OK | 20.7 s | blue: table; green: on blue_block; red: table | [20261125_172501](05_prompt_tests_openpi_jointpos/stack_green_on_blue__ep2__OK_20.7s__20261125_172501.mp4) |
| ep3 | OK | 9.8 s | blue: table; green: on blue_block; red: table | [20261125_172606](05_prompt_tests_openpi_jointpos/stack_green_on_blue__ep3__OK_9.8s__20261125_172606.mp4) |
| ep4 | FAIL | 30 s | blue: table; green: table; red: table | [20261125_172642](05_prompt_tests_openpi_jointpos/stack_green_on_blue__ep4__FAIL_30s__20261125_172642.mp4) |
| ep5 | FAIL | 30 s | blue: table; green: table, moved 5 cm; red: table | [20261125_172827](05_prompt_tests_openpi_jointpos/stack_green_on_blue__ep5__FAIL_30s__20261125_172827.mp4) |

### `stack_tower_of_three` (2/5 succeeded)

"stack all three cubes on top of each other" (goal tower). Batch `pt_s_tower`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 28 s | blue: on red_block; green: on blue_block; red: table | [20261125_173012](05_prompt_tests_openpi_jointpos/stack_tower_of_three__ep1__OK_28s__20261125_173012.mp4) |
| ep2 | OK | 35.4 s | blue: on green_block; green: on red_block; red: table | [20261125_173143](05_prompt_tests_openpi_jointpos/stack_tower_of_three__ep2__OK_35.4s__20261125_173143.mp4) |
| ep3 | FAIL | 60 s | blue: table, moved 21 cm; green: on red_block; red: table, moved 5 cm | [20261125_173335](05_prompt_tests_openpi_jointpos/stack_tower_of_three__ep3__FAIL_60s__20261125_173335.mp4) |
| ep4 | FAIL | 60 s | blue: table, moved 18 cm; green: on blue_block; red: table, moved 7 cm | [20261125_173611](05_prompt_tests_openpi_jointpos/stack_tower_of_three__ep4__FAIL_60s__20261125_173611.mp4) |
| ep5 | FAIL | 60 s | blue: table, moved 20 cm; green: on red_block; red: table, moved 5 cm | [20261125_173904](05_prompt_tests_openpi_jointpos/stack_tower_of_three__ep5__FAIL_60s__20261125_173904.mp4) |

### `bin_green_cube_left_bin` (3/5 succeeded)

"put the green cube in the left bin" (goal in:green_block:small_KLT). Batch `pt_b_green_left`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 8.5 s | blue: table; green: in small_KLT; red: table | [20261125_174148](05_prompt_tests_openpi_jointpos/bin_green_cube_left_bin__ep1__OK_8.5s__20261125_174148.mp4) |
| ep2 | OK | 7.7 s | blue: table; green: in small_KLT; red: table | [20261125_174220](05_prompt_tests_openpi_jointpos/bin_green_cube_left_bin__ep2__OK_7.7s__20261125_174220.mp4) |
| ep3 | FAIL (wrong bin) | 30 s | blue: table; green: in small_KLT_01; red: table | [20261125_174251](05_prompt_tests_openpi_jointpos/bin_green_cube_left_bin__ep3__FAIL_30s_wrong_bin__20261125_174251.mp4) |
| ep4 | FAIL (wrong bin) | 30 s | blue: table, moved 26 cm; green: in small_KLT_01; red: table | [20261125_174418](05_prompt_tests_openpi_jointpos/bin_green_cube_left_bin__ep4__FAIL_30s_wrong_bin__20261125_174418.mp4) |
| ep5 | OK | 18.5 s | blue: table; green: in small_KLT; red: table | [20261125_174542](05_prompt_tests_openpi_jointpos/bin_green_cube_left_bin__ep5__OK_18.5s__20261125_174542.mp4) |

### `bin_blue_cube_right_bin` (0/5 succeeded)

"put the blue cube in the right bin" (goal in:blue_block:small_KLT_01). Batch `pt_b_blue_right`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table, moved 37 cm; red: in small_KLT | [20261125_174638](05_prompt_tests_openpi_jointpos/bin_blue_cube_right_bin__ep1__FAIL_30s_wrong_bin__20261125_174638.mp4) |
| ep2 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table, moved 5 cm; red: table | [20261125_174800](05_prompt_tests_openpi_jointpos/bin_blue_cube_right_bin__ep2__FAIL_30s_wrong_bin__20261125_174800.mp4) |
| ep3 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: in small_KLT; red: table | [20261125_174922](05_prompt_tests_openpi_jointpos/bin_blue_cube_right_bin__ep3__FAIL_30s_wrong_bin__20261125_174922.mp4) |
| ep4 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table, moved 24 cm; red: table | [20261125_175043](05_prompt_tests_openpi_jointpos/bin_blue_cube_right_bin__ep4__FAIL_30s_wrong_bin__20261125_175043.mp4) |
| ep5 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: in small_KLT_01; red: table | [20261125_175215](05_prompt_tests_openpi_jointpos/bin_blue_cube_right_bin__ep5__FAIL_30s_wrong_bin__20261125_175215.mp4) |

### `bin_red_cube_right_bin` (1/5 succeeded)

"put the red cube in the right bin" (goal in:red_block:small_KLT_01). Batch `pt_b_red_right`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table; red: in small_KLT | [20261125_175335](05_prompt_tests_openpi_jointpos/bin_red_cube_right_bin__ep1__FAIL_30s_wrong_bin__20261125_175335.mp4) |
| ep2 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table; red: in small_KLT | [20261125_175454](05_prompt_tests_openpi_jointpos/bin_red_cube_right_bin__ep2__FAIL_30s_wrong_bin__20261125_175454.mp4) |
| ep3 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table; red: in small_KLT | [20261125_175615](05_prompt_tests_openpi_jointpos/bin_red_cube_right_bin__ep3__FAIL_30s_wrong_bin__20261125_175615.mp4) |
| ep4 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table; red: in small_KLT | [20261125_175735](05_prompt_tests_openpi_jointpos/bin_red_cube_right_bin__ep4__FAIL_30s_wrong_bin__20261125_175735.mp4) |
| ep5 | OK | 7.7 s | blue: table; green: table; red: in small_KLT_01 | [20261125_175855](05_prompt_tests_openpi_jointpos/bin_red_cube_right_bin__ep5__OK_7.7s__20261125_175855.mp4) |

### `bin_blue_cube_nearest_bin` (0/5 succeeded)

"put the blue cube in the bin closest to the robot" (goal in:blue_block:small_KLT_01). Batch `pt_b_blue_near`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: in small_KLT; red: table | [20261125_175924](05_prompt_tests_openpi_jointpos/bin_blue_cube_nearest_bin__ep1__FAIL_30s_wrong_bin__20261125_175924.mp4) |
| ep2 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table; red: in small_KLT | [20261125_180044](05_prompt_tests_openpi_jointpos/bin_blue_cube_nearest_bin__ep2__FAIL_30s_wrong_bin__20261125_180044.mp4) |
| ep3 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table, moved 21 cm; red: in small_KLT | [20261125_180208](05_prompt_tests_openpi_jointpos/bin_blue_cube_nearest_bin__ep3__FAIL_30s_wrong_bin__20261125_180208.mp4) |
| ep4 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table, moved 34 cm; red: table | [20261125_180330](05_prompt_tests_openpi_jointpos/bin_blue_cube_nearest_bin__ep4__FAIL_30s_wrong_bin__20261125_180330.mp4) |
| ep5 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table; red: table | [20261125_180453](05_prompt_tests_openpi_jointpos/bin_blue_cube_nearest_bin__ep5__FAIL_30s_wrong_bin__20261125_180453.mp4) |

### `bin_red_left_and_blue_right` (0/5 succeeded)

"put the red cube in the left bin and the blue cube in the right bin" (goal in:red_block:small_KLT + in:blue_block:small_KLT_01). Batch `pt_b_two`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_180619](05_prompt_tests_openpi_jointpos/bin_red_left_and_blue_right__ep1__FAIL_60s_wrong_bin__20261125_180619.mp4) |
| ep2 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_180849](05_prompt_tests_openpi_jointpos/bin_red_left_and_blue_right__ep2__FAIL_60s_wrong_bin__20261125_180849.mp4) |
| ep3 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: table, moved 34 cm; red: in small_KLT | [20261125_181120](05_prompt_tests_openpi_jointpos/bin_red_left_and_blue_right__ep3__FAIL_60s_wrong_bin__20261125_181120.mp4) |
| ep4 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_181348](05_prompt_tests_openpi_jointpos/bin_red_left_and_blue_right__ep4__FAIL_60s_wrong_bin__20261125_181348.mp4) |
| ep5 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_181621](05_prompt_tests_openpi_jointpos/bin_red_left_and_blue_right__ep5__FAIL_60s_wrong_bin__20261125_181621.mp4) |

### `bins_stack_one_on_other` (0/6 succeeded)

"stack one bin on top of the other bin" (goal binstack). Batch `pt_k_stack_bins`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| smoke | FAIL | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_181916](05_prompt_tests_openpi_jointpos/bins_stack_one_on_other__smoke__FAIL_60s__20261125_181916.mp4) |
| ep1 | FAIL | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_182157](05_prompt_tests_openpi_jointpos/bins_stack_one_on_other__ep1__FAIL_60s__20261125_182157.mp4) |
| ep2 | FAIL | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_182429](05_prompt_tests_openpi_jointpos/bins_stack_one_on_other__ep2__FAIL_60s__20261125_182429.mp4) |
| ep3 | FAIL | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT; small_KLT: table, moved 1 cm | [20261125_182702](05_prompt_tests_openpi_jointpos/bins_stack_one_on_other__ep3__FAIL_60s__20261125_182702.mp4) |
| ep4 | FAIL | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_182938](05_prompt_tests_openpi_jointpos/bins_stack_one_on_other__ep4__FAIL_60s__20261125_182938.mp4) |
| ep5 | FAIL | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_183215](05_prompt_tests_openpi_jointpos/bins_stack_one_on_other__ep5__FAIL_60s__20261125_183215.mp4) |

### `bins_left_into_right` (0/5 succeeded)

"put the left bin into the right bin" (goal on:small_KLT:small_KLT_01). Batch `pt_k_left_into_right`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_183449](05_prompt_tests_openpi_jointpos/bins_left_into_right__ep1__FAIL_60s__20261125_183449.mp4) |
| ep2 | FAIL | 60 s | blue: in small_KLT; green: table, moved 46 cm; red: in small_KLT | [20261125_183725](05_prompt_tests_openpi_jointpos/bins_left_into_right__ep2__FAIL_60s__20261125_183725.mp4) |
| ep3 | FAIL | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_183955](05_prompt_tests_openpi_jointpos/bins_left_into_right__ep3__FAIL_60s__20261125_183955.mp4) |
| ep4 | FAIL | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT | [20261125_184226](05_prompt_tests_openpi_jointpos/bins_left_into_right__ep4__FAIL_60s__20261125_184226.mp4) |
| ep5 | FAIL | 60 s | blue: table, moved 18 cm; green: table, moved 28 cm; red: in small_KLT | [20261125_184454](05_prompt_tests_openpi_jointpos/bins_left_into_right__ep5__FAIL_60s__20261125_184454.mp4) |

## Prompt tests, NVIDIA Cosmos3-Edge-Policy-DROID

POLICY=cosmos prompt_tests.sh with serve_cosmos.sh: the same 11 prompts and stage. RoboLab-style inputs (wrist + both shoulder cameras tiled), CFG 3 on the first denoising step, 4 steps, 32 joint targets per plan.

### `stack_blue_on_red` (6/6 succeeded)

"put the blue cube on top of the red cube" (goal on:blue_block:red_block). Batch `pt_cosmos_s_blue_on_red`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| smoke | OK | 10.3 s | blue: on red_block; green: table; red: table | [20261127_141351](06_prompt_tests_cosmos3_edge_droid/stack_blue_on_red__smoke__OK_10.3s__20261127_141351.mp4) |
| ep1 | OK | 13.3 s | blue: on red_block; green: table; red: table | [20261127_142131](06_prompt_tests_cosmos3_edge_droid/stack_blue_on_red__ep1__OK_13.3s__20261127_142131.mp4) |
| ep2 | OK | 11 s | blue: on red_block; green: table; red: table | [20261127_142222](06_prompt_tests_cosmos3_edge_droid/stack_blue_on_red__ep2__OK_11s__20261127_142222.mp4) |
| ep3 | OK | 10.7 s | blue: on red_block; green: table; red: table | [20261127_142304](06_prompt_tests_cosmos3_edge_droid/stack_blue_on_red__ep3__OK_10.7s__20261127_142304.mp4) |
| ep4 | OK | 29.1 s | blue: on red_block; green: table; red: table, moved 9 cm | [20261127_142346](06_prompt_tests_cosmos3_edge_droid/stack_blue_on_red__ep4__OK_29.1s__20261127_142346.mp4) |
| ep5 | OK | 16.3 s | blue: on red_block; green: table; red: table | [20261127_142515](06_prompt_tests_cosmos3_edge_droid/stack_blue_on_red__ep5__OK_16.3s__20261127_142515.mp4) |

### `stack_red_on_green` (1/5 succeeded)

"stack the red cube on top of the green cube" (goal on:red_block:green_block). Batch `pt_cosmos_s_red_on_green`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 30 s | blue: table; green: table; red: table, moved 2 cm | [20261127_141456](06_prompt_tests_cosmos3_edge_droid/stack_red_on_green__ep1__FAIL_30s__20261127_141456.mp4) |
| ep2 | FAIL | 30 s | blue: table; green: table; red: table, moved 1 cm | [20261127_141620](06_prompt_tests_cosmos3_edge_droid/stack_red_on_green__ep2__FAIL_30s__20261127_141620.mp4) |
| ep3 | FAIL | 30 s | blue: table; green: table; red: table | [20261127_141743](06_prompt_tests_cosmos3_edge_droid/stack_red_on_green__ep3__FAIL_30s__20261127_141743.mp4) |
| ep4 | FAIL | 30 s | blue: table; green: table; red: table | [20261127_141907](06_prompt_tests_cosmos3_edge_droid/stack_red_on_green__ep4__FAIL_30s__20261127_141907.mp4) |
| ep5 | OK | 20.1 s | blue: table; green: table; red: on green_block | [20261127_142027](06_prompt_tests_cosmos3_edge_droid/stack_red_on_green__ep5__OK_20.1s__20261127_142027.mp4) |

### `stack_green_on_blue` (2/5 succeeded)

"stack the green cube on the blue cube" (goal on:green_block:blue_block). Batch `pt_cosmos_s_green_on_blue`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 19.3 s | blue: table; green: on blue_block; red: table | [20261127_142608](06_prompt_tests_cosmos3_edge_droid/stack_green_on_blue__ep1__OK_19.3s__20261127_142608.mp4) |
| ep2 | FAIL | 30 s | blue: table, moved 4 cm; green: table, moved 6 cm; red: table | [20261127_142709](06_prompt_tests_cosmos3_edge_droid/stack_green_on_blue__ep2__FAIL_30s__20261127_142709.mp4) |
| ep3 | FAIL | 30 s | blue: table, moved 5 cm; green: table, moved 12 cm; red: table | [20261127_142839](06_prompt_tests_cosmos3_edge_droid/stack_green_on_blue__ep3__FAIL_30s__20261127_142839.mp4) |
| ep4 | FAIL | 30 s | blue: table, moved 23 cm; green: table, moved 32 cm; red: table | [20261127_143015](06_prompt_tests_cosmos3_edge_droid/stack_green_on_blue__ep4__FAIL_30s__20261127_143015.mp4) |
| ep5 | OK | 13.1 s | blue: table; green: on blue_block; red: table | [20261127_143152](06_prompt_tests_cosmos3_edge_droid/stack_green_on_blue__ep5__OK_13.1s__20261127_143152.mp4) |

### `stack_tower_of_three` (1/5 succeeded)

"stack all three cubes on top of each other" (goal tower). Batch `pt_cosmos_s_tower`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 60 s | blue: table, moved 12 cm; green: table; red: table, moved 9 cm | [20261127_143238](06_prompt_tests_cosmos3_edge_droid/stack_tower_of_three__ep1__FAIL_60s__20261127_143238.mp4) |
| ep2 | FAIL | 60 s | blue: table, moved 11 cm; green: table; red: table, moved 2 cm | [20261127_143527](06_prompt_tests_cosmos3_edge_droid/stack_tower_of_three__ep2__FAIL_60s__20261127_143527.mp4) |
| ep3 | FAIL | 60 s | blue: table, moved 18 cm; green: in small_KLT; red: on blue_block | [20261127_143806](06_prompt_tests_cosmos3_edge_droid/stack_tower_of_three__ep3__FAIL_60s__20261127_143806.mp4) |
| ep4 | FAIL | 60 s | blue: table, moved 7 cm; green: table; red: table, moved 5 cm | [20261127_144111](06_prompt_tests_cosmos3_edge_droid/stack_tower_of_three__ep4__FAIL_60s__20261127_144111.mp4) |
| ep5 | OK | 31.3 s | blue: on green_block; green: on red_block; red: table | [20261127_144351](06_prompt_tests_cosmos3_edge_droid/stack_tower_of_three__ep5__OK_31.3s__20261127_144351.mp4) |

### `bin_green_cube_left_bin` (5/5 succeeded)

"put the green cube in the left bin" (goal in:green_block:small_KLT). Batch `pt_cosmos_b_green_left`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | OK | 19.1 s | blue: table; green: in small_KLT; red: table | [20261127_144530](06_prompt_tests_cosmos3_edge_droid/bin_green_cube_left_bin__ep1__OK_19.1s__20261127_144530.mp4) |
| ep2 | OK | 11.1 s | blue: table; green: in small_KLT; red: table | [20261127_144630](06_prompt_tests_cosmos3_edge_droid/bin_green_cube_left_bin__ep2__OK_11.1s__20261127_144630.mp4) |
| ep3 | OK | 11 s | blue: table; green: in small_KLT; red: table | [20261127_144710](06_prompt_tests_cosmos3_edge_droid/bin_green_cube_left_bin__ep3__OK_11s__20261127_144710.mp4) |
| ep4 | OK | 21.2 s | blue: table; green: in small_KLT; red: table | [20261127_144750](06_prompt_tests_cosmos3_edge_droid/bin_green_cube_left_bin__ep4__OK_21.2s__20261127_144750.mp4) |
| ep5 | OK | 9.1 s | blue: table; green: in small_KLT; red: table | [20261127_144855](06_prompt_tests_cosmos3_edge_droid/bin_green_cube_left_bin__ep5__OK_9.1s__20261127_144855.mp4) |

### `bin_blue_cube_right_bin` (0/5 succeeded)

"put the blue cube in the right bin" (goal in:blue_block:small_KLT_01). Batch `pt_cosmos_b_blue_right`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table, moved 2 cm; red: table | [20261127_144930](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_right_bin__ep1__FAIL_30s_wrong_bin__20261127_144930.mp4) |
| ep2 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: in small_KLT; red: table | [20261127_145057](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_right_bin__ep2__FAIL_30s_wrong_bin__20261127_145057.mp4) |
| ep3 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table; red: table, moved 27 cm | [20261127_145225](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_right_bin__ep3__FAIL_30s_wrong_bin__20261127_145225.mp4) |
| ep4 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: in small_KLT; red: table | [20261127_145353](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_right_bin__ep4__FAIL_30s_wrong_bin__20261127_145353.mp4) |
| ep5 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: in small_KLT; red: table, moved 4 cm | [20261127_145523](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_right_bin__ep5__FAIL_30s_wrong_bin__20261127_145523.mp4) |

### `bin_red_cube_right_bin` (0/5 succeeded)

"put the red cube in the right bin" (goal in:red_block:small_KLT_01). Batch `pt_cosmos_b_red_right`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL (wrong bin) | 30 s | blue: table, moved 30 cm; green: table; red: in small_KLT | [20261127_145651](06_prompt_tests_cosmos3_edge_droid/bin_red_cube_right_bin__ep1__FAIL_30s_wrong_bin__20261127_145651.mp4) |
| ep2 | FAIL | 30 s | blue: in small_KLT; green: table; red: table | [20261127_145817](06_prompt_tests_cosmos3_edge_droid/bin_red_cube_right_bin__ep2__FAIL_30s__20261127_145817.mp4) |
| ep3 | FAIL | 30 s | blue: table; green: table; red: table, moved 48 cm | [20261127_145942](06_prompt_tests_cosmos3_edge_droid/bin_red_cube_right_bin__ep3__FAIL_30s__20261127_145942.mp4) |
| ep4 | FAIL | 30 s | blue: in small_KLT; green: table; red: table, moved 6 cm | [20261127_150108](06_prompt_tests_cosmos3_edge_droid/bin_red_cube_right_bin__ep4__FAIL_30s__20261127_150108.mp4) |
| ep5 | FAIL (wrong bin) | 30 s | blue: table, moved 9 cm; green: table; red: in small_KLT | [20261127_150231](06_prompt_tests_cosmos3_edge_droid/bin_red_cube_right_bin__ep5__FAIL_30s_wrong_bin__20261127_150231.mp4) |

### `bin_blue_cube_nearest_bin` (0/5 succeeded)

"put the blue cube in the bin closest to the robot" (goal in:blue_block:small_KLT_01). Batch `pt_cosmos_b_blue_near`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table; red: in small_KLT | [20261127_150401](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_nearest_bin__ep1__FAIL_30s_wrong_bin__20261127_150401.mp4) |
| ep2 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: in small_KLT; red: table | [20261127_150531](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_nearest_bin__ep2__FAIL_30s_wrong_bin__20261127_150531.mp4) |
| ep3 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: in small_KLT; red: table | [20261127_150657](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_nearest_bin__ep3__FAIL_30s_wrong_bin__20261127_150657.mp4) |
| ep4 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: in small_KLT; red: table | [20261127_150827](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_nearest_bin__ep4__FAIL_30s_wrong_bin__20261127_150827.mp4) |
| ep5 | FAIL (wrong bin) | 30 s | blue: in small_KLT; green: table; red: table | [20261127_151000](06_prompt_tests_cosmos3_edge_droid/bin_blue_cube_nearest_bin__ep5__FAIL_30s_wrong_bin__20261127_151000.mp4) |

### `bin_red_left_and_blue_right` (0/5 succeeded)

"put the red cube in the left bin and the blue cube in the right bin" (goal in:red_block:small_KLT + in:blue_block:small_KLT_01). Batch `pt_cosmos_b_two`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT; small_KLT: table, moved 6 cm | [20261127_151127](06_prompt_tests_cosmos3_edge_droid/bin_red_left_and_blue_right__ep1__FAIL_60s_wrong_bin__20261127_151127.mp4) |
| ep2 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: in small_KLT; red: in small_KLT; small_KLT: table, moved 3 cm | [20261127_151430](06_prompt_tests_cosmos3_edge_droid/bin_red_left_and_blue_right__ep2__FAIL_60s_wrong_bin__20261127_151430.mp4) |
| ep3 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: table; red: in small_KLT | [20261127_151715](06_prompt_tests_cosmos3_edge_droid/bin_red_left_and_blue_right__ep3__FAIL_60s_wrong_bin__20261127_151715.mp4) |
| ep4 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: table, moved 21 cm; red: in small_KLT | [20261127_151954](06_prompt_tests_cosmos3_edge_droid/bin_red_left_and_blue_right__ep4__FAIL_60s_wrong_bin__20261127_151954.mp4) |
| ep5 | FAIL (wrong bin) | 60 s | blue: in small_KLT; green: table, moved 10 cm; red: table | [20261127_152238](06_prompt_tests_cosmos3_edge_droid/bin_red_left_and_blue_right__ep5__FAIL_60s_wrong_bin__20261127_152238.mp4) |

### `bins_stack_one_on_other` (0/5 succeeded)

"stack one bin on top of the other bin" (goal binstack). Batch `pt_cosmos_k_stack_bins`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 60 s | blue: in small_KLT; green: table; red: table; small_KLT: table, moved 27 cm | [20261127_152518](06_prompt_tests_cosmos3_edge_droid/bins_stack_one_on_other__ep1__FAIL_60s__20261127_152518.mp4) |
| ep2 | FAIL | 60 s | blue: table, moved 17 cm; green: in small_KLT; red: table; small_KLT: table, moved 8 cm | [20261127_152814](06_prompt_tests_cosmos3_edge_droid/bins_stack_one_on_other__ep2__FAIL_60s__20261127_152814.mp4) |
| ep3 | FAIL | 60 s | blue: in small_KLT; green: table; red: table; small_KLT: table, moved 10 cm | [20261127_153105](06_prompt_tests_cosmos3_edge_droid/bins_stack_one_on_other__ep3__FAIL_60s__20261127_153105.mp4) |
| ep4 | FAIL | 60 s | blue: in small_KLT; green: table; red: table; small_KLT: table, moved 19 cm | [20261127_153356](06_prompt_tests_cosmos3_edge_droid/bins_stack_one_on_other__ep4__FAIL_60s__20261127_153356.mp4) |
| ep5 | FAIL | 60 s | blue: in small_KLT; green: table; red: table; small_KLT: table, moved 6 cm; small_KLT_01: table, moved 10 cm | [20261127_153657](06_prompt_tests_cosmos3_edge_droid/bins_stack_one_on_other__ep5__FAIL_60s__20261127_153657.mp4) |

### `bins_left_into_right` (0/5 succeeded)

"put the left bin into the right bin" (goal on:small_KLT:small_KLT_01). Batch `pt_cosmos_k_left_into_right`.

| episode | result | sim time | where things ended | video |
|---|---|---:|---|---|
| ep1 | FAIL | 60 s | blue: in small_KLT; green: table, moved 3 cm; red: table, moved 2 cm; small_KLT: table, moved 11 cm; small_KLT_01: table, moved 55 cm | [20261127_153948](06_prompt_tests_cosmos3_edge_droid/bins_left_into_right__ep1__FAIL_60s__20261127_153948.mp4) |
| ep2 | FAIL | 60 s | blue: in small_KLT; green: table; red: table; small_KLT: table, moved 33 cm; small_KLT_01: table, moved 12 cm | [20261127_154250](06_prompt_tests_cosmos3_edge_droid/bins_left_into_right__ep2__FAIL_60s__20261127_154250.mp4) |
| ep3 | FAIL | 60 s | blue: in small_KLT; green: table; red: table, moved 13 cm; small_KLT: tipped 33 deg | [20261127_154555](06_prompt_tests_cosmos3_edge_droid/bins_left_into_right__ep3__FAIL_60s__20261127_154555.mp4) |
| ep4 | FAIL | 60 s | blue: in small_KLT; green: table; red: table; small_KLT: table, moved 13 cm; small_KLT_01: tipped 57 deg | [20261127_154850](06_prompt_tests_cosmos3_edge_droid/bins_left_into_right__ep4__FAIL_60s__20261127_154850.mp4) |
| ep5 | FAIL | 60 s | blue: table, moved 31 cm; green: table; red: table; small_KLT: table, moved 1 cm; small_KLT_01: tipped 180 deg | [20261127_155156](06_prompt_tests_cosmos3_edge_droid/bins_left_into_right__ep5__FAIL_60s__20261127_155156.mp4) |

## Camera previews

`--preview` runs: both camera views and the 224x224 policy inputs at the start pose, no policy call.

- `cosmos_three_cameras_and_tiled_input__20261127_141333`: [cosmos_input.png](previews/cosmos_three_cameras_and_tiled_input__20261127_141333/cosmos_input.png), [exterior.png](previews/cosmos_three_cameras_and_tiled_input__20261127_141333/exterior.png), [exterior_2.png](previews/cosmos_three_cameras_and_tiled_input__20261127_141333/exterior_2.png), [exterior_2_policy224.png](previews/cosmos_three_cameras_and_tiled_input__20261127_141333/exterior_2_policy224.png), [exterior_policy224.png](previews/cosmos_three_cameras_and_tiled_input__20261127_141333/exterior_policy224.png), [wrist.png](previews/cosmos_three_cameras_and_tiled_input__20261127_141333/wrist.png), [wrist_policy224.png](previews/cosmos_three_cameras_and_tiled_input__20261127_141333/wrist_policy224.png)
- `original_stage_cameras__20261124_221832`: [exterior.png](previews/original_stage_cameras__20261124_221832/exterior.png), [exterior_policy224.png](previews/original_stage_cameras__20261124_221832/exterior_policy224.png), [wrist.png](previews/original_stage_cameras__20261124_221832/wrist.png), [wrist_policy224.png](previews/original_stage_cameras__20261124_221832/wrist_policy224.png)
- `reference_robot_and_arena_cameras__20261125_141812`: [both.png](previews/reference_robot_and_arena_cameras__20261125_141812/both.png), [exterior.png](previews/reference_robot_and_arena_cameras__20261125_141812/exterior.png), [exterior_policy224.png](previews/reference_robot_and_arena_cameras__20261125_141812/exterior_policy224.png), [wrist.png](previews/reference_robot_and_arena_cameras__20261125_141812/wrist.png), [wrist_policy224.png](previews/reference_robot_and_arena_cameras__20261125_141812/wrist_policy224.png)
- `stage_robot_model_with_arena_cameras__20261125_143359`: [exterior.png](previews/stage_robot_model_with_arena_cameras__20261125_143359/exterior.png), [exterior_policy224.png](previews/stage_robot_model_with_arena_cameras__20261125_143359/exterior_policy224.png), [wrist.png](previews/stage_robot_model_with_arena_cameras__20261125_143359/wrist.png), [wrist_policy224.png](previews/stage_robot_model_with_arena_cameras__20261125_143359/wrist_policy224.png)
- `three_cubes_two_bins_stage__20261125_170951`: [exterior.png](previews/three_cubes_two_bins_stage__20261125_170951/exterior.png), [exterior_policy224.png](previews/three_cubes_two_bins_stage__20261125_170951/exterior_policy224.png), [wrist.png](previews/three_cubes_two_bins_stage__20261125_170951/wrist.png), [wrist_policy224.png](previews/three_cubes_two_bins_stage__20261125_170951/wrist_policy224.png)
