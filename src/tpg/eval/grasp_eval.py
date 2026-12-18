"""Grasp success per object for a trained checkpoint or the model-based closing baseline.

Runs whole episodes of the grasp task (``tpg.rl.task``) and classifies each finished episode as
``success`` (the paper's criterion, latched by ``GraspTask``), ``never_lifted`` (the object
never rose 0.10 m) or ``lifted_not_held`` (it rose but the criterion was not met). Every env
contributes exactly ``--episodes-per-env`` episodes, so short (object-lost) episodes are not
over-represented.

  uv run python -m tpg.eval.grasp_eval --num-envs 1024 --episodes-per-env 4 --out out.json
  uv run python -m tpg.eval.grasp_eval --checkpoint logs/rsl_rl/tpg_grasp/<run>/model_500.pt

Without ``--checkpoint`` the policy outputs zeros: the action term then runs the model-based
closing command and the scripted lift alone.

Attribution: ``ManagerBasedRlEnv.step`` computes terminations, then auto-resets the done envs
(``_reset_idx`` clears ``GraspTask.success``), then runs ``command_manager.compute``. Task state
seen after ``step`` therefore already belongs to the next episode for done envs, so the task
state is read before each ``step`` and the last pre-step values are attributed to an episode
that ends during that step. The physics of the final step of an episode is never evaluated by
the task itself, so nothing is lost relative to the task's own bookkeeping.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from tpg.rl import task

OUTCOMES = ("success", "never_lifted", "lifted_not_held")
Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float, float]:
  """Wilson score interval for k successes in n trials, as fractions: (lo, hi, half-width)."""
  if n == 0:
    return float("nan"), float("nan"), float("nan")
  p = k / n
  denom = 1.0 + z * z / n
  centre = (p + z * z / (2 * n)) / denom
  half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
  return centre - half, centre + half, half


def _summary(counts: dict[str, int]) -> dict:
  n = sum(counts.values())
  lo, hi, half = wilson(counts["success"], n)
  out = {"episodes": n}
  for key in OUTCOMES:
    out[key] = counts[key]
    out[f"{key}_pct"] = 100.0 * counts[key] / n if n else float("nan")
  out["success_ci95_lo_pct"], out["success_ci95_hi_pct"] = 100.0 * lo, 100.0 * hi
  out["success_ci95_half_pct"] = 100.0 * half
  return out


def _v2() -> bool:
  """TPG_V2=1: the steerable policy's task (``tpg.rl.task_v2``)."""
  import os

  return os.environ.get("TPG_V2", "0") not in ("", "0")


def make_env_cfg(options, play: bool = True):
  if _v2():
    from tpg.rl import task_v2

    return task_v2.make_env_cfg(options, play)
  return task.make_grasp_env_cfg(options, play=play)


def make_ppo_cfg():
  if _v2():
    from tpg.rl import task_v2

    return task_v2.make_ppo_cfg()
  return task.make_ppo_cfg()


def _make_policy(env, checkpoint: Path | None, device: str):
  """Inference policy, built the same way as ``mjlab.scripts.play`` (trained mode)."""
  if checkpoint is None:
    n, dim = env.num_envs, env.num_actions

    def zero_policy(obs):
      del obs
      return torch.zeros(n, dim, device=env.device)

    return zero_policy

  from mjlab.rl import MjlabOnPolicyRunner

  from tpg import TASK_ID

  runner_cls = MjlabOnPolicyRunner
  try:
    from mjlab.tasks.registry import load_runner_cls

    runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
  except (ImportError, KeyError):
    pass  # task not registered (e.g. a non-default handoff file); the default runner is used
  agent_cfg = make_ppo_cfg()
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
  # MLPModel.forward defaults to stochastic_output=False: the distribution mean.
  return runner.get_inference_policy(device=device)


def evaluate(args: argparse.Namespace) -> dict:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  cfg = make_env_cfg(task.GraspEnvOptions(handoff_path=args.handoff, num_envs=args.num_envs), play=True)
  cfg.seed = args.seed
  if args.closing_w_rot is not None:
    cfg.actions[task.ACTION_NAME].closing_w_rot = args.closing_w_rot
  raw_env = ManagerBasedRlEnv(cfg, device=args.device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=make_ppo_cfg().clip_actions)  # resets
  policy = _make_policy(env, args.checkpoint, args.device)

  term = raw_env.command_manager.get_term(task.TASK_NAME)
  names = term.cfg.object_names
  dev, n = raw_env.device, args.num_envs
  rise_thr = term.cfg.success_rise
  origin_z = raw_env.scene.env_origins[:, 2]

  # Per-env accumulators for the episode in progress.
  ever_lifted = torch.zeros(n, dtype=torch.bool, device=dev)
  ever_lift_stage = torch.zeros(n, dtype=torch.bool, device=dev)
  episodes_done = torch.zeros(n, dtype=torch.long, device=dev)
  # Per-object outcome counts [K, 3] and stage-reached counts [K].
  counts = torch.zeros(len(names), len(OUTCOMES), dtype=torch.long, device=dev)
  stage_counts = torch.zeros(len(names), dtype=torch.long, device=dev)

  # Per episode, saved as ``spread`` beside ``rows``: index-middle distance of the planned contacts and of the
  # fingertips when the lift starts [m] (NaN if it never started), then the carry columns below.
  spreads: list[torch.Tensor] = []
  spread_lift = torch.full((n,), float("nan"), device=dev)
  episodes: list[torch.Tensor] = []  # rows: object index, outcome, grasp centre (object frame), turn in palm [rad], rise at the end [m]
  max_steps = args.episodes_per_env * raw_env.max_episode_length + 1
  v2 = hasattr(term, "fing")
  unused_touch = torch.zeros(n, dtype=torch.bool, device=dev)
  eff_sum = torch.zeros(n, device=dev)
  eff_n = torch.zeros(n, device=dev)
  # Poses for the object-based lift measures (``tpg.deploy.lift_check``, ``scripts/lift_measures_mjlab.py``): object
  # (position relative to the env origin, wxyz quaternion) at the episode start, the lift start and the end, and the palm
  # site at the lift start and the end; NaN where the lift never started.
  def _obj_pose():
    return torch.cat([term.object.data.root_link_pos_w - raw_env.scene.env_origins, term.object.data.root_link_quat_w], dim=1)

  def _palm_pose():
    return torch.cat([term.robot.data.site_pos_w[:, term.palm_id] - raw_env.scene.env_origins,
                      term.robot.data.site_quat_w[:, term.palm_id]], dim=1)

  pose_start = torch.full((n, 7), float("nan"), device=dev)
  pose_lift = torch.full((n, 7), float("nan"), device=dev)
  palm_lift = torch.full((n, 7), float("nan"), device=dev)
  need_start = torch.ones(n, dtype=torch.bool, device=dev)
  poses: list[torch.Tensor] = []
  # TPG_LOAD_METRIC=1 (v2): per episode at the lift start, each finger's normal load on the target and on anything but
  # the target and the robot, the effort detector's flags and the gate distances (NaN where the lift never started).
  loads_on = bool(getattr(getattr(term, "cfg", None), "load_metric", False))
  loads: list[torch.Tensor] = []
  env_index: list[torch.Tensor] = []  # environment of each episode row (pairs runs: same seed, same first start state)
  obs = env.get_observations()
  t0 = time.perf_counter()
  step = 0
  with torch.inference_mode():
    while bool((episodes_done < args.episodes_per_env).any()) and step < max_steps:
      # Pre-step task state: the last values the task computed for the current episode.
      # metrics["rise"] is refreshed before _update_command and lags one step, so the rise is
      # recomputed from the same quantities the task uses.
      rise = term.ref_pos_w[:, 2] - origin_z - term.reset_obj_z
      success = term.success.clone()
      ref_obj = term.ref_obj.clone()
      turn = term.turn_in_palm() if hasattr(term, "turn_in_palm") else torch.zeros(n, device=dev)
      ever_lifted |= rise >= rise_thr
      starting = (term.stage == 1) & torch.isnan(spread_lift)
      obj_now, palm_now = _obj_pose(), _palm_pose()
      pose_start = torch.where(need_start[:, None], obj_now, pose_start)
      need_start[:] = False
      pose_lift = torch.where(starting[:, None], obj_now, pose_lift)
      palm_lift = torch.where(starting[:, None], palm_now, palm_lift)
      if starting.any():
        tips = term.tip_pos_w()
        spread_lift = torch.where(starting, (tips[:, 1] - tips[:, 2]).norm(dim=-1), spread_lift)
      ever_lift_stage |= term.stage == 1
      spread_plan = (term.targets_w0[:, 1] - term.targets_w0[:, 2]).norm(dim=-1)
      # Carry columns (zeros without TPG_CARRY): thumb tip along the object's x at the lift start, carry motion
      # started, carried ``carry_done`` s within the grip tolerance.
      carry_cols = torch.stack([
        term.thumb_x if hasattr(term, "thumb_x") else torch.full((n,), float("nan"), device=dev),
        (term.carry_t > term.cfg.carry_pause).float() if term.cfg.carry else torch.zeros(n, device=dev),
        term.carry_ok().float() if term.cfg.carry else torch.zeros(n, device=dev),
      ], dim=1)
      if hasattr(term, "carry_diag"):  # see GraspCommand.carry_diag
        carry_cols = torch.cat([carry_cols, term.carry_diag.clone()], dim=1)
      if hasattr(term, "conv_v"):  # column 13: conveyor belt speed [m/s] (0 without TPG_CONVEYOR)
        carry_cols = torch.cat([carry_cols, term.conv_v.norm(dim=-1, keepdim=True), term.conv_err[:, None],
                                term.conv_radial[:, None]], dim=1)  # 13, 14, 15

      if v2:  # columns 16-21: finger set (3), grip command, unused finger touched, mean weakest-finger effort while held
        unused_touch |= (term.contact5 & ~term.mask).any(dim=1)
        holding = (term.stage == 1) & (term.lift_time >= term.cfg.lift_delay + 0.3)
        e = term.finger_effort().masked_fill(~term.mask, float("inf")).min(dim=1).values
        eff_sum += torch.where(holding, e, torch.zeros_like(e))
        eff_n += holding.float()
        carry_cols = torch.cat([carry_cols, term.fing.float(), term.grip[:, None], unused_touch.float()[:, None],
                                (eff_sum / eff_n.clamp(min=1))[:, None]], dim=1)

      if loads_on:
        load_cols = torch.cat([term.lift_load_target, term.lift_load_foreign, term.lift_est5, term.lift_gap5], dim=1)
      obs, _, dones, _ = env.step(policy(obs))
      step += 1

      done = dones.bool() & (episodes_done < args.episodes_per_env)
      if done.any():
        v = term.variant[done]
        outcome = torch.where(
          success[done],
          0,
          torch.where(ever_lifted[done], 2, 1),
        )
        counts.index_put_((v, outcome), torch.ones_like(v), accumulate=True)
        episodes.append(torch.cat([v.float()[:, None], outcome.float()[:, None], ref_obj[done], turn[done, None], rise[done, None]], dim=1).cpu())
        spreads.append(torch.cat([torch.stack([spread_plan[done], spread_lift[done]], dim=1), carry_cols[done]], dim=1).cpu())
        stage_counts.index_put_((v,), ever_lift_stage[done].long(), accumulate=True)
        poses.append(torch.cat([pose_start[done], pose_lift[done], palm_lift[done], obj_now[done], palm_now[done]], dim=1).cpu())
        if loads_on:
          loads.append(load_cols[done].cpu())
        env_index.append(done.nonzero().squeeze(-1).cpu())
      ended = dones.bool()
      unused_touch &= ~ended
      eff_sum = torch.where(ended, torch.zeros_like(eff_sum), eff_sum)
      eff_n = torch.where(ended, torch.zeros_like(eff_n), eff_n)
      spread_lift = torch.where(ended, torch.full_like(spread_lift, float("nan")), spread_lift)
      need_start |= ended
      pose_lift = torch.where(ended[:, None], torch.full_like(pose_lift, float("nan")), pose_lift)
      palm_lift = torch.where(ended[:, None], torch.full_like(palm_lift, float("nan")), palm_lift)
      episodes_done += ended.long()
      ever_lifted &= ~ended
      ever_lift_stage &= ~ended
  elapsed = time.perf_counter() - t0
  if args.episodes_out is not None:
    import numpy as np

    # poses (N, 35): object at the start, object at the lift start, palm at the lift start, object at the end, palm at
    # the end; each position (3, env frame) + wxyz quaternion (4).
    extra = {"lift_loads": torch.cat(loads).numpy()} if loads_on and loads else {}  # (N, 20): see ``loads`` above
    np.savez(args.episodes_out, rows=torch.cat(episodes).numpy(), spread=torch.cat(spreads).numpy(), object_names=np.array(names),
             poses=torch.cat(poses).numpy(), env_index=torch.cat(env_index).numpy(), **extra)
  raw_env.close()

  counts_cpu = counts.cpu().tolist()
  stage_cpu = stage_counts.cpu().tolist()
  per_object = {}
  for i, name in enumerate(names):
    row = _summary(dict(zip(OUTCOMES, counts_cpu[i], strict=True)))
    row["lift_stage_reached_pct"] = (
      100.0 * stage_cpu[i] / row["episodes"] if row["episodes"] else float("nan")
    )
    per_object[name] = row
  pooled = _summary({k: sum(c[j] for c in counts_cpu) for j, k in enumerate(OUTCOMES)})
  pooled["lift_stage_reached_pct"] = 100.0 * sum(stage_cpu) / max(pooled["episodes"], 1)
  rows = [r for r in per_object.values() if r["episodes"] > 0]
  mean = {
    key: sum(r[key] for r in rows) / len(rows)
    for key in (*(f"{k}_pct" for k in OUTCOMES), "lift_stage_reached_pct")
  }
  mean["objects"] = len(rows)

  return {
    "config": {
      "checkpoint": str(args.checkpoint) if args.checkpoint else None,
      "policy": "checkpoint" if args.checkpoint else "zero",
      "handoff": str(args.handoff),
      "num_envs": n,
      "episodes_per_env": args.episodes_per_env,
      "seed": args.seed,
      "device": args.device,
      "steps": step,
      "seconds": elapsed,
      "incomplete_envs": int((episodes_done < args.episodes_per_env).sum()),
    },
    "per_object": per_object,
    "mean_over_objects": mean,
    "pooled": pooled,
  }


def print_table(result: dict) -> None:
  c = result["config"]
  print(
    f"\npolicy={c['policy']}  envs={c['num_envs']}  episodes/env={c['episodes_per_env']}  "
    f"steps={c['steps']}  {c['seconds']:.1f}s"
  )
  cols = (
    ("eps", "episodes", "5d"),
    ("succ%", "success_pct", "6.1f"),
    ("±95%", "success_ci95_half_pct", "6.1f"),
    ("never%", "never_lifted_pct", "7.1f"),
    ("notheld%", "lifted_not_held_pct", "9.1f"),
    ("stage1%", "lift_stage_reached_pct", "8.1f"),
  )

  def line(label: str, r: dict) -> str:
    cells = []
    for _, key, fmt in cols:
      width = fmt.rstrip("df").split(".")[0]
      cells.append(format(r[key], fmt) if key in r else " " * int(width))
    return f"{label:26s} " + " ".join(cells)

  head = f"{'object':26s} " + " ".join(f"{h:>{f.rstrip('df').split('.')[0]}s}" for h, _, f in cols)
  print(head)
  print("-" * len(head))
  rows = sorted(result["per_object"].items(), key=lambda kv: -kv[1]["success_pct"])
  for name, r in rows:
    print(line(name, r))
  print("-" * len(head))
  print(line("mean over objects", result["mean_over_objects"]))
  print(line("pooled", result["pooled"]))
  if c["incomplete_envs"]:
    print(f"warning: {c['incomplete_envs']} envs did not finish all episodes")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument(
    "--checkpoint", type=Path, default=None, help="rsl_rl model_*.pt; default zero policy"
  )
  parser.add_argument("--handoff", type=Path, default=task.DEFAULT_HANDOFF)
  parser.add_argument("--num-envs", type=int, default=1024)
  parser.add_argument("--episodes-per-env", type=int, default=4)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--out", type=Path, default=None, help="write the results as JSON")
  parser.add_argument("--episodes-out", type=Path, default=None, help="write one row per episode (npz)")
  parser.add_argument(
    "--closing-w-rot", type=float, default=None, help="override GraspActionCfg.closing_w_rot"
  )
  args = parser.parse_args()
  if args.checkpoint is not None and not args.checkpoint.exists():
    parser.error(f"checkpoint not found: {args.checkpoint}")

  result = evaluate(args)
  print_table(result)
  if args.out is not None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
