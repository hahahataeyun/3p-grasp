"""Roll out the grasp task with zero (or random) policy actions and print task metrics.

  uv run python scripts/smoke_env.py --handoff outputs/handoff_test.npz --num-envs 16
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from tpg.rl import task


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--handoff", type=Path, default=task.DEFAULT_HANDOFF)
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--steps", type=int, default=400)
  parser.add_argument("--noise", type=float, default=0.0, help="std of random policy actions")
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()

  cfg = task.make_grasp_env_cfg(task.GraspEnvOptions(handoff_path=args.handoff, num_envs=args.num_envs))
  env = ManagerBasedRlEnv(cfg, device=args.device)
  obs, _ = env.reset()
  print("obs", {k: tuple(v.shape) for k, v in obs.items()}, "action_dim", env.action_manager.total_action_dim)
  term = env.command_manager.get_term(task.TASK_NAME)
  ever_success = torch.zeros(args.num_envs, dtype=torch.bool, device=env.device)
  max_rise = torch.zeros(args.num_envs, device=env.device)
  total_reward = torch.zeros(args.num_envs, device=env.device)
  t0 = time.perf_counter()
  for step in range(args.steps):
    action = args.noise * torch.randn(args.num_envs, env.action_manager.total_action_dim, device=env.device)
    obs, reward, terminated, truncated, _ = env.step(action)
    total_reward += reward
    ever_success |= term.success
    max_rise = torch.maximum(max_rise, term.metrics["rise"])
    if step % 50 == 0 or step == args.steps - 1:
      print(
        f"step {step:4d}  stage={term.stage.float().mean():.2f}  contacts={term.contact.sum(1).float().mean():.2f}  "
        f"rise_mm={1e3 * term.metrics['rise'].mean():6.1f}  reward={reward.mean():.3f}  "
        f"resets={int((terminated | truncated).sum())}  nan={bool(torch.isnan(obs['actor']).any())}"
      )
  dt = time.perf_counter() - t0
  print(f"{args.steps * args.num_envs / dt:.0f} env-steps/s")
  names = term.cfg.object_names
  for v, name in enumerate(names):
    m = term.variant == v
    print(
      f"{name:22s} success={ever_success[m].float().mean():.2f}  max_rise_mm={1e3 * max_rise[m].mean():6.1f}  "
      f"return={total_reward[m].mean():.1f}"
    )
  env.close()


if __name__ == "__main__":
  main()
