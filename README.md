# 3p-grasp: three-point-interface grasping on xArm6 + Wuji Hand 1

A re-implementation of *Steerable and Reactive Grasping Through Modular Design with a Three-Point
Interface* (arXiv 2609.24896), with the reaching controller of arXiv 2509.01044, for a UFACTORY
xArm6 arm with a right Wuji Hand 1.

Given an object mesh, its pose and a rough point on it, the system:

1. selects three contact points (thumb + two fingers) from an affordance heatmap (`tpg.heatmap`, `tpg.select`);
2. reaches a pre-grasp with a QP controller that avoids collisions with the object, its neighbours and the table
   (`tpg.reach`);
3. hands over to an RL policy that closes the fingers, lifts and holds (`tpg.rl`, trained in mjlab with PPO).

## Layout

| Path | Contents |
|---|---|
| `src/tpg/heatmap`, `src/tpg/select` | grasp affordance heatmaps (eq. 1 of the paper) and three-point / pinch selection |
| `src/tpg/reach` | QP reaching and carrying controller (OSQP / dense QP, point-cloud collision model, `geometry.cpp` is compiled on first use) |
| `src/tpg/rl` | mjlab grasp tasks: `task.py` (three fixed fingers), `task_v2.py` (steerable: thumb + any two fingers, grip level), pre-grasp datasets (`handoff*.py`), cluttered scenes |
| `src/tpg/robot` | xArm6 + Wuji Hand 1 model (MJCF, calibrated mount, hand actuator fit) |
| `src/tpg/objects` | YCB download + CoACD hulls, scanned lab objects |
| `src/tpg/eval` | policy evaluation (`grasp_eval`) and reaching sweeps |
| `src/tpg/deploy` | numpy-only runtime: policy export (`policy.py`, `grasp_core_v2.py`), the reach -> close -> lift pipeline, CPU MuJoCo backend and real-robot backend |
| `deploy/ros_arm_bridge.py` | read-only-by-default bridge to the xArm ROS 2 driver |
| `scripts` | heatmaps, smoke tests, evaluation, QP benchmarks, rendering |
| `tests` | unit tests (`uv run pytest`); tests that need downloaded assets are skipped without them |

## Setup

Python 3.11 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
uv run ruff check src tests scripts
```

Keep the `constraint-dependencies` in `pyproject.toml`: newer `mjviser` pulls in `mujoco-core 4.x`, which overwrites
files of `mujoco 3.11`.

## Pipeline

Generated data goes to `assets/`, `logs/` and `outputs/` (not tracked).

```bash
uv run python -m tpg.objects.ycb                 # download YCB meshes, CoACD hulls  -> assets/objects/ycb
uv run python scripts/build_heatmaps.py          # affordance heatmaps
uv run python -m tpg.rl.handoff --jobs 14        # pre-grasp states                    -> assets/handoff/ycb.npz
uv run python scripts/smoke_env.py --num-envs 16 # zero-action rollout of the RL task
uv run python -m tpg.eval.reach_sweep --object tomato_soup_can --poses 112 --jobs 14
```

The mjlab tasks (`Tpg-Grasp-XArm6-Wuji`, `Tpg-Grasp2-XArm6-Wuji`) register once `assets/handoff/ycb.npz` exists.

## Training and evaluation (GPU)

```bash
CUDA_VISIBLE_DEVICES=0 TPG_V2=1 uv run train Tpg-Grasp2-XArm6-Wuji --env.scene.num-envs 1024
uv run python -m tpg.eval.grasp_eval --help
```

Task variants are set with `TPG_*` environment variables read in `src/tpg/rl/task.py` and `task_v2.py`; use the same
values for training, evaluation and export (`scripts/run_experiment.sh`, `scripts/run_v2.sh`).

Contact options of the v2 task (off by default): `TPG_CONTACT_SRC=effort` feeds the policy and the stage machine
contacts estimated from motor effort and stopped fingers instead of simulator contacts, `TPG_CONTACT_GATE=<m>` keeps only
fingers within that distance of the target surface, and `TPG_LOAD_METRIC=1` records target / neighbour loads per finger.

## Deployment

```bash
# export a checkpoint to a numpy policy (env file = the TPG_* variables of the training run)
uv run python -m tpg.deploy.grasp_core_v2 model.pt --out deploy/policy/<name>.npz --env-file <run>.env
uv run python scripts/check_deploy_v2.py --policy deploy/policy/<name>.npz   # port check against training
uv run python scripts/sim_pipeline.py --help                                 # reach -> close -> lift in CPU MuJoCo
uv run python scripts/goal_eval.py --policy deploy/policy/<name>.npz         # pipeline benchmark
```

Trained policies are not included. `tpg.deploy.run` drives the real robot. It only reads the robot and previews
unless `--execute` is given, and real motion should be run by a person at the robot holding the emergency stop.
Site paths are set through `TPG_WUJI_APP`, `TPG_CAM_PARAM`, `TPG_HANDEYE` and `TPG_ARM_IP`.

Hardware notes: Wuji Hand 1 accepts position targets only (feedback: joint position and motor current), and the arm is
streamed in position servo mode, so policy velocity actions are integrated into position targets in simulation and on
the robot alike.

## Notes

- `mujoco.mj_geomDistance` returns wrong distances for some mesh pairs, so the reaching controller uses a point-cloud
  collision model that includes the CoACD hulls.
- The mjlab environment has no no-slip pass; the CPU deployment simulator runs one (`TPG_NOSLIP`, default 5).
- Some code paths reference an RB-Y1M arm model (`tpg.robot.rby1_*`) that is not part of this repository; they are only
  used when that robot is selected.
- Robot meshes under `src/tpg/robot/assets` come from the respective vendors' public descriptions and keep their
  original licences.
