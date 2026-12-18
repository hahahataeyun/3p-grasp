"""Check the numpy v2 controller (``tpg.deploy.grasp_core_v2``) against the training environment.

Episodes start from the finger-set pre-grasps of ``reach_v1_fingers.npz`` (YCB objects), with the pose perturbation
of ``tpg.eval.grasp_eval``, and run in CPU MuJoCo. "Held" is the rise at the end of the 4 s episode >= 10 cm, the
measure of ``grasp_eval --episodes-out``; the rates should agree with the mjlab evaluation within sampling error.

  uv run python scripts/check_deploy_v2.py --policy deploy/policy/<name>.npz --episodes 40
  ... --no-arm-residual   # control: the policy's 6 arm residuals zeroed (as on the RB-Y1M), xArm otherwise unchanged
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

DATA = "assets/handoff/reach_v1_fingers.npz"


def _run(args):
  name, policy_path, episodes, seed, grip, contact_delay, arm_residual = args
  from tpg.deploy.grasp_core import GraspParams
  from tpg.deploy.grasp_core_v2 import GraspCoreV2, PolicyV2
  from tpg.deploy.sim_backend import SimWorld
  from tpg.objects import ycb

  data = np.load(DATA)
  names = [str(x) for x in data["object_names"]]
  rows = np.flatnonzero(data["object_id"] == names.index(name))
  policy = PolicyV2(policy_path) if policy_path else None
  params = GraspParams.from_policy(policy) if policy else GraspParams(lift_delay=0.4)
  core = GraspCoreV2(params, policy, robot="xarm6", arm_residual=arm_residual)
  world = SimWorld(ycb.load(name), vendor_hand=params.vendor_hand)
  rng = np.random.default_rng(seed)
  out = []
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
    g = rng.uniform(0.15, 1.0) if grip is None else grip
    fingers = tuple(int(f) for f in data["fingers"][r])
    core.reset(data["q_arm"][r], data["q_hand"][r], targets, normals, fingers=fingers, grip=g)
    z0 = T[2, 3]
    delayed = [np.zeros(5, dtype=bool)] * (contact_delay + 1)
    efforts = []
    for _k in range(400):
      q_arm, q_hand, effort = world.read()
      c = world.contacts5()
      delayed = [c, *delayed[:-1]]
      qa, qh = core.step(q_arm, q_hand, c, effort, contact_obs5=delayed[-1])
      world.command(qa, qh)
      if core.stage == 1:
        e = np.abs(effort).reshape(5, 4)[:, [0, 2, 3]].max(axis=1)
        efforts.append(e[core.mask].min())
    rise = world.object_pose()[2, 3] - z0
    out.append((fingers, bool(rise >= 0.10), g, float(np.mean(efforts)) if efforts else np.nan))
  return name, out


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy", type=Path, default=None, help="omit for zero residual actions")
  parser.add_argument("--objects", nargs="*", default=["orange", "rubiks_cube", "tomato_soup_can", "potted_meat_can", "baseball",
                                                       "mustard_bottle", "apple", "sugar_box", "tuna_fish_can", "lemon"])
  parser.add_argument("--episodes", type=int, default=40)
  parser.add_argument("--grip", type=float, default=None, help="fixed grip command; default U(0.15, 1) as in training")
  parser.add_argument("--contact-delay", type=int, default=3, help="steps by which the policy's contact flags lag")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--jobs", type=int, default=4)
  parser.add_argument("--no-arm-residual", action="store_true", help="zero the policy's arm residuals (RB-Y1M condition)")
  args = parser.parse_args()
  jobs = [(n, args.policy, args.episodes, args.seed + i, args.grip, args.contact_delay, not args.no_arm_residual) for i, n in enumerate(args.objects)]
  with mp.get_context("spawn").Pool(min(len(jobs), args.jobs)) as pool:
    results = pool.map(_run, jobs)
  allep = []
  print(f"{'object':20s} held%   ({args.episodes} episodes)")
  for name, eps in results:
    allep += eps
    print(f"{name:20s} {100 * np.mean([e[1] for e in eps]):5.1f}")
  held = np.array([e[1] for e in allep])
  print(f"{'all':20s} {100 * held.mean():5.1f}  (n={len(held)})")
  sets = sorted({e[0] for e in allep})
  print("per set: " + "  ".join(f"{''.join(map(str, s))}:{100 * np.mean([e[1] for e in allep if e[0] == s]):.0f}%/"
                                f"{sum(e[0] == s for e in allep)}" for s in sets))
  g = np.array([e[2] for e in allep])
  eff = np.array([e[3] for e in allep])
  ok = held & np.isfinite(eff)
  if ok.sum() > 5:
    print(f"grip: corr(cmd, weakest effort while lifting) {np.corrcoef(g[ok], eff[ok])[0, 1]:.2f}, "
          f"|eff - cmd| {np.abs(eff[ok] - g[ok]).mean():.3f}")


if __name__ == "__main__":
  main()
