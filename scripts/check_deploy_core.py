"""Check the numpy deployment controller against the training environment.

Episodes start from the same handoff states, with the same pose perturbation and success
criterion as ``tpg.eval.grasp_eval``, but run in CPU MuJoCo through ``tpg.deploy``. The success
rates should agree with the mjlab evaluation of the same checkpoint within sampling error.

  uv run python scripts/check_deploy_core.py --policy deploy/policy/<name>.npz --episodes 40
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np


def _run(args):
  name, policy_path, episodes, seed, contact_mode, conveyor = args
  import os

  if conveyor > 0:  # the object needs the belt's collision bit (``scene.object_spec``)
    os.environ["TPG_CONVEYOR"] = str(conveyor)
  from tpg.deploy.contact import EffortContactDetector
  from tpg.deploy.grasp_core import GraspCore, GraspParams
  from tpg.deploy.policy import NumpyPolicy
  from tpg.deploy.sim_backend import SimWorld
  from tpg.objects import ycb

  data = np.load("assets/handoff/ycb.npz")
  names = [str(x) for x in data["object_names"]]
  rows = np.flatnonzero(data["object_id"] == names.index(name))
  policy = NumpyPolicy(policy_path) if policy_path else None
  params = GraspParams.from_policy(policy) if policy else GraspParams(lift_delay=0.4)
  core = GraspCore(params, policy)
  world = SimWorld(ycb.load(name), vendor_hand=params.vendor_hand, conveyor=conveyor > 0)
  detector = EffortContactDetector()
  rng = np.random.default_rng(seed)
  out = {"success": 0, "never": 0, "notheld": 0}
  speeds = []
  for _ in range(episodes):
    r = rows[rng.integers(len(rows))]
    T_est = data["object_pose"][r]
    T = T_est.copy()
    T[:2, 3] += rng.uniform(-0.008, 0.008, 2)
    yaw = rng.uniform(-0.08, 0.08)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    T[:3, :3] = Rz @ T[:3, :3]
    world.set_state(data["q_arm"][r], data["q_hand"][r], T)
    targets = data["targets_object"][r] @ T_est[:3, :3].T + T_est[:3, 3]
    normals = data["normals_object"][r] @ T_est[:3, :3].T
    core.reset(data["q_arm"][r], data["q_hand"][r], targets, normals)
    if policy is not None and policy.n_support > 0:  # TPG_SUPPORT_ACT policy: supports as in training
      asset = ycb.load(name)
      core.set_support(core.support_from_com(T_est[:3, :3] @ asset.com + T_est[:3, 3]), normals[1])
    if conveyor > 0:  # as ``GraspTask._reset_conveyor`` (defaults: 20% still, speed +-10%, direction +-5 deg)
      speed = conveyor * rng.uniform() * (rng.uniform() >= 0.2)
      yaw = rng.uniform(0, 2 * np.pi)
      v = speed * np.array([np.cos(yaw), np.sin(yaw), 0.0])
      s_est, y_est = speed * (1 + 0.10 * rng.uniform(-1, 1)), yaw + 0.087 * rng.uniform(-1, 1)
      world.set_belt(T[:2, 3], v[:2])
      core.set_conveyor(s_est * np.array([np.cos(y_est), np.sin(y_est), 0.0]))
      speeds.append(speed)
    detector.reset()
    z0, hold, ever, ok = T[2, 3], 0.0, False, False
    obj_in_palm0 = None
    for _k in range(400):
      q_arm, q_hand, effort = world.read()
      true_contact = world.contacts()
      contact = true_contact if contact_mode == "true" else detector.update(q_hand[:12], effort[:12], 0.01)
      was = core.stage
      qa, qh = core.step(q_arm, q_hand, contact)
      pp, pr = world.palm_pose()
      rel = pr.T @ (world.object_pose()[:3, 3] - pp)
      if was == 0 and core.stage == 1:
        obj_in_palm0 = rel
      world.command(qa, qh)
      rise = world.object_pose()[2, 3] - z0
      ever |= rise >= 0.10
      hold = hold + 0.01 if rise >= 0.10 else 0.0
      slip = np.linalg.norm(rel - obj_in_palm0) if obj_in_palm0 is not None else 0.0
      if hold >= 0.5 and slip < 0.03:
        ok = True
    out["success" if ok else ("notheld" if ever else "never")] += 1
    if conveyor > 0:
      out.setdefault("fast_n", 0)
      out.setdefault("fast_ok", 0)
      if speeds[-1] >= 0.5 * conveyor:
        out["fast_n"] += 1
        out["fast_ok"] += int(ok)
  return name, out


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy", type=Path, default=None, help="omit for zero residual actions")
  parser.add_argument("--objects", nargs="*", default=["orange", "rubiks_cube", "tomato_soup_can", "potted_meat_can", "baseball", "mustard_bottle"])
  parser.add_argument("--episodes", type=int, default=40)
  parser.add_argument("--contact", choices=("true", "effort"), default="true")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--conveyor", type=float, default=0.0, help="belt top speed [m/s] (TPG_CONVEYOR); 0: no belt")
  args = parser.parse_args()
  jobs = [(n, args.policy, args.episodes, args.seed + i, args.contact, args.conveyor) for i, n in enumerate(args.objects)]
  with mp.get_context("spawn").Pool(min(len(jobs), 12)) as pool:
    results = pool.map(_run, jobs)
  print(f"{'object':24s} succ%  never%  notheld%   ({args.episodes} episodes, contact={args.contact})")
  for name, o in results:
    n = o["success"] + o["never"] + o["notheld"]
    fast = f"   belt >= {args.conveyor / 2:.2f} m/s: {o['fast_ok']}/{o['fast_n']}" if "fast_n" in o else ""
    print(f"{name:24s} {100 * o['success'] / n:5.1f}  {100 * o['never'] / n:5.1f}  {100 * o['notheld'] / n:7.1f}{fast}")


if __name__ == "__main__":
  main()
