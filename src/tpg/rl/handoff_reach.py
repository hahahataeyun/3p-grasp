"""Pre-grasp dataset produced by the reaching controller itself.

The first dataset (``tpg.rl.handoff``) places the fingertips by inverse kinematics. The policy
trained on it meets different states on the robot: there the pre-grasp is wherever the reactive
reach ends (its own arm posture, finger posture and 5-20 mm of error). Here every state is the
end of a kinematic rollout of ``ReachController`` from a randomised start, object pose, grasp
anchor and approach direction, so training starts from the distribution the deployment produces.

  uv run python -m tpg.rl.handoff_reach --per-object 60 --out assets/handoff/reach_v1.npz --jobs 14
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

ARM_NOISE = np.array([0.5, 0.35, 0.35, 0.5, 0.35, 0.6])
LAB_SKIP = {"apple", "lemon", "orange", "baseball", "pingpong", "instant_rice", "coffee_tin"}  # YCB twins / no candidates


def object_list() -> list[tuple[str, str]]:
  """(set, name): the YCB objects of the first dataset, then the lab scans."""
  from tpg.objects import ycb

  root = ycb.ROOT
  first = np.load(Path(__file__).resolve().parents[3] / "assets" / "handoff" / "ycb.npz")
  present = set(np.unique(first["object_id"]).tolist())
  out = [("ycb", str(n)) for i, n in enumerate(first["object_names"]) if i in present]
  out += [("lab", p.parent.name) for p in sorted((root / "lab").glob("*/heatmap.npz")) if p.parent.name not in LAB_SKIP]
  return out


def resting_rotations(asset, kind: str) -> list[np.ndarray]:
  """Orientations the object may rest in: z-up for YCB; for lab scans the likely stable poses
  of the hull plus the upright one."""
  if kind == "ycb":
    return [np.eye(3)]
  import trimesh

  from tpg.deploy.sim_backend import upright_rotation

  poses, probs = trimesh.poses.compute_stable_poses(asset.mesh().convex_hull, center_mass=asset.com, n_samples=1, threshold=0.0)
  order = np.argsort(-np.asarray(probs))[:3]
  rots = [np.asarray(poses[i][:3, :3], dtype=float) for i in order if probs[i] >= 0.05]
  rots.append(upright_rotation(asset))
  return rots


def _worker(args):
  kind, name, n_states, seed, opts = args
  if kind == "lab":
    os.environ["TPG_OBJECT_SET"] = "lab"
  else:
    os.environ.pop("TPG_OBJECT_SET", None)
  from tpg.deploy.sim_backend import placed_pose
  from tpg.heatmap.affordance import Heatmap
  from tpg.objects import ycb
  from tpg.reach.approach import ApproachParams, choose_reach_direction
  from tpg.reach.controller import ReachController, ReachParams
  from tpg.sim import scene

  asset = ycb.load(name)
  heatmap = Heatmap.load(asset.dir / "heatmap.npz")
  ctrl = ReachController(asset, heatmap, replace(ReachParams(), **opts.get("reach", {})))
  ctrl.select_params = replace(ctrl.select_params, **opts.get("select", {}))
  approach = replace(ApproachParams(), **opts.get("approach", {}))
  rots = resting_rotations(asset, kind)
  if opts.get("upright_only"):
    rots = rots[-1:]
  good = np.flatnonzero(heatmap.base > 0.5)
  rng = np.random.default_rng(seed)
  rows, attempts, modes = [], 0, {"top": 0, "side": 0}
  while len(rows) < n_states and attempts < 6 * n_states:
    attempts += 1
    R = rots[rng.integers(len(rots))]
    T = placed_pose(asset, R, [rng.uniform(0.36, 0.56), rng.uniform(-0.18, 0.18)], rng.uniform(-np.pi, np.pi))
    start = scene.ARM_HOME_PALM_DOWN if rng.random() < 0.75 else scene.ARM_HOME
    q = np.concatenate([start + 0.5 * rng.uniform(-ARM_NOISE, ARM_NOISE), ctrl.q_hand_nominal[:12]])
    anchor = None
    if len(good) and rng.random() < opts["anchor_prob"]:
      pick = good
      if name in opts["far"]:  # handle objects: anchors in the farther half from the centre of mass
        dist = np.linalg.norm(heatmap.thumb[good] - asset.com, axis=1)
        pick = good[dist >= np.median(dist)]
      anchor = heatmap.thumb[pick[rng.integers(len(pick))]]
    ctrl.reset()
    ctrl.set_anchor(anchor, None if anchor is None else rng.uniform(0.02, 0.04))
    mode = choose_reach_direction(ctrl, asset, T, q, force=opts["force"], rng=rng, params=approach)
    if mode is None:
      continue
    ok, st = False, None
    for _ in range(1200):
      qdot, st = ctrl.step(q, T)
      if st.target is None or st.reselect:
        break
      if st.handoff:
        ok = True
        break
      q = q + qdot * ctrl.p.dt
    if not ok:
      continue
    q_hand = ctrl.q_hand_nominal.copy()
    q_hand[:12] = q[6:]
    Rinv, t = T[:3, :3], T[:3, 3]
    rows.append({
      "q_arm": q[:6].copy(),
      "q_hand": q_hand,
      "object_pose": T.copy(),
      "targets_object": (st.target.points - t) @ Rinv,
      "normals_object": st.target.normals @ Rinv,
      "side": float(mode == "side"),
      "anchored": float(anchor is not None),
      "anchor_object": np.full(3, np.nan) if anchor is None else np.asarray(anchor, dtype=float),
      "reach_dir_object": np.asarray(ctrl.reach_dir_object, dtype=float).copy(),
    })
    modes[mode] += 1
  return kind, name, rows, attempts, modes


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--per-object", type=int, default=60)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=14)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--anchor-prob", type=float, default=0.5, help="share of rollouts with a random anchor")
  parser.add_argument("--force", choices=("auto", "top", "side"), default="auto", help="approach direction")
  parser.add_argument("--reach", nargs="*", default=[], metavar="FIELD=VALUE", help="ReachParams overrides")
  parser.add_argument("--select", nargs="*", default=[], metavar="FIELD=VALUE", help="SelectParams overrides")
  parser.add_argument("--approach-set", nargs="*", default=[], metavar="FIELD=VALUE", help="ApproachParams overrides")
  parser.add_argument("--upright-only", action="store_true", help="lab objects: only the upright resting pose")
  parser.add_argument("--far", nargs="*", default=[], help="objects whose anchors are drawn far from the centre of mass")
  parser.add_argument("--only", nargs="*", default=None)
  args = parser.parse_args()
  objects = [o for o in object_list() if args.only is None or o[1] in args.only]
  pairs = lambda items: {k: float(v) for k, v in (kv.split("=") for kv in items)}  # noqa: E731
  opts = dict(anchor_prob=args.anchor_prob, force=args.force, far=set(args.far), select=pairs(args.select),
              approach=pairs(args.approach_set), upright_only=args.upright_only, reach={k: float(v) for k, v in (kv.split("=") for kv in args.reach)})
  jobs = [(k, n, args.per_object, args.seed + 1000 * i, opts) for i, (k, n) in enumerate(objects)]
  with mp.get_context("spawn").Pool(args.jobs) as pool:
    results = pool.map(_worker, jobs)
  data: dict[str, list] = {}
  names = []
  for obj_id, (kind, name, rows, attempts, modes) in enumerate(results):
    names.append(name)
    print(f"{kind}/{name:22s} {len(rows):3d} states from {attempts:3d} rollouts  top {modes['top']:3d}  side {modes['side']:3d}", flush=True)
    for row in rows:
      row["object_id"] = obj_id
      for key, value in row.items():
        data.setdefault(key, []).append(value)
  out = {k: np.asarray(v) for k, v in data.items()}
  out["object_names"] = np.array(names)
  out["object_sets"] = np.array([k for k, _ in objects])
  args.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(args.out, **out)
  print(f"wrote {args.out}: {len(out.get('object_id', []))} states over {len(names)} objects")


if __name__ == "__main__":
  main()
