"""Three-point-interface grasping on xArm6 + Wuji Hand 1."""

import os

TASK_ID = "Tpg-Grasp-XArm6-Wuji"
TASK_ID_V2 = "Tpg-Grasp2-XArm6-Wuji"  # steerable fingers and grip (tpg.rl.task_v2)


def _register() -> None:
  """Register the mjlab task (entry point ``mjlab.tasks``) once a handoff dataset exists."""
  try:
    from mjlab.tasks.registry import register_mjlab_task
  except ModuleNotFoundError:
    return
  from tpg.rl import task

  if not task.DEFAULT_HANDOFF.exists():
    return
  register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=task.make_grasp_env_cfg(),
    play_env_cfg=task.make_grasp_env_cfg(task.GraspEnvOptions(num_envs=16), play=True),
    rl_cfg=task.make_ppo_cfg(),
  )
  from tpg.rl import task_v2

  register_mjlab_task(
    task_id=TASK_ID_V2,
    env_cfg=task_v2.make_env_cfg(),
    play_env_cfg=task_v2.make_env_cfg(task.GraspEnvOptions(num_envs=16), play=True),
    rl_cfg=task_v2.make_ppo_cfg(),
  )


# Dedicated rollout workers never train and need no mjlab task registry.
if os.environ.get("TPG_ROLLOUT_WORKER") != "1":
  _register()
