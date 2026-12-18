"""Goal benchmark for the handle and side-approach work, in CPU MuJoCo through the deployment
pipeline (reach QP -> policy -> lift -> hold), i.e. what the dashboard's preview runs.

  handle   circular_frying_pan, plastic_elephant_jug with an anchor on the handle
  side     pringles, pringles_small, french_mustard, lotion standing upright
  regular  a few YCB objects and the lab cube, default anchor

"held": at the end of the hold the whole object is at least 5 cm above the table and its grasp
point has risen at least 10 cm (an object held by its handle may hang from the grasp). "level":
held with the object turned by no more than 20 degrees.

  uv run python scripts/goal_eval.py --policy deploy/policy/b2_d04_hold5_s1_999.npz --episodes 12
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

GROUPS = {
  "handle": ("circular_frying_pan", "plastic_elephant_jug"),
  "pan": ("circular_frying_pan",),
  "jug": ("plastic_elephant_jug",),
  "side": ("pringles", "pringles_small", "french_mustard", "lotion"),
  "regular": ("cube_puzzle_play", "rubiks_cube", "orange", "tomato_soup_can", "potted_meat_can", "tuna_fish_can"),
}
YCB = {"rubiks_cube", "orange", "tomato_soup_can", "potted_meat_can", "tuna_fish_can"}


def _handle_dir(ref, T0, asset):
  """Direction from the centre of mass to the grasp, as an angle from the outward radial
  direction at the centre of mass [deg, -180..180; 0: the handle points away from the robot]."""
  if ref is None:
    return float("nan")
  com = T0[:3, :3] @ asset.com + T0[:3, 3]
  d = (T0[:3, :3] @ ref + T0[:3, 3] - com)[:2]
  return float(np.degrees(np.arctan2(com[0] * d[1] - com[1] * d[0], com[:2] @ d)))


def _run(args):
  group, name, policy_path, seed, opts = args
  if name in YCB:
    os.environ.pop("TPG_OBJECT_SET", None)
  else:
    os.environ["TPG_OBJECT_SET"] = "lab"
  from tpg.deploy.pipeline import Pipeline, RunConfig
  from tpg.deploy.policy import NumpyPolicy
  from tpg.deploy.sim_backend import SimWorld, placed_pose, upright_rotation
  from tpg.heatmap.affordance import Heatmap
  from tpg.objects import ycb
  from tpg.sim import scene

  asset = ycb.load(name)
  heatmap = Heatmap.load(asset.dir / "heatmap.npz")
  rng = np.random.default_rng(seed)
  R = np.eye(3) if name in YCB else upright_rotation(asset)
  T = placed_pose(asset, R, [rng.uniform(*opts["x"]), rng.uniform(-0.10, 0.10)], rng.uniform(-np.pi, np.pi))
  world = SimWorld(asset, seed=seed)
  noise = 0.3 * rng.uniform(-1, 1, 6) * np.array([0.5, 0.35, 0.35, 0.5, 0.35, 0.6])
  q_start = scene.ARM_HOME_PALM_DOWN + noise
  if opts["face"]:  # turn joint 1 towards the object, as scripts/sim_pipeline.py does
    q_start[0] += np.arctan2(T[1, 3], T[0, 3])
  world.set_state(q_start, scene.nominal_hand_pose(), T)
  world.settle()
  T0 = world.object_pose()
  logs = []
  policy = NumpyPolicy(policy_path) if policy_path else None
  cfg = RunConfig(place=False, hold_time=opts["hold"], approach=opts["approach"], support_fingers=opts["support"], contact=opts["contact"], lift_speed=opts["lift_speed"], freeze_after=opts["freeze"], reach_overrides=tuple(opts["reach"].items()), pivot_lift=opts["pivot"], select_overrides=tuple(opts["select"].items()), **opts["cfg"], grasp_overrides=tuple(opts["grasp"].items()),
                  approach_overrides=tuple(opts["approach_overrides"].items()))
  lever_policy = NumpyPolicy(opts["lever_policy"]) if opts["lever_policy"] else None
  if lever_policy is not None:
    cfg = replace(cfg, lever_grasp=True)
  handle_policy = NumpyPolicy(opts["handle_policy"]) if opts["handle_policy"] else None
  pipe = Pipeline(world, asset, policy, cfg, lever_policy=lever_policy, handle_policy=handle_policy, log=lambda *p: (logs.append(" ".join(str(x) for x in p)), os.environ.get("TPG_LOG") and print(*p)))
  if group in ("handle", "pan", "jug"):
    good = np.flatnonzero(heatmap.base > 0.5)
    far = np.linalg.norm(heatmap.thumb[good] - asset.com, axis=1)
    pipe.reach.set_anchor(heatmap.thumb[good[np.argsort(far)[int(rng.uniform(0.3, 0.8) * len(good))]]], 0.03)
  rec = dict(rise=0.0, tilt=0.0, clear=0.0)
  verts = np.asarray(asset.mesh().vertices)
  table_z = float((verts @ T0[:3, :3].T + T0[:3, 3])[:, 2].min())
  send = pipe._send

  def tracked(phase, qa, qh, **extra):
    if phase != "reach" and "ref" not in rec and pipe.target_points is not None:
      Tn = world.object_pose()
      rec["ref"] = Tn[:3, :3].T @ (pipe.target_points.mean(axis=0) - Tn[:3, 3])
    out = send(phase, qa, qh, **extra)
    core = pipe.core
    if phase == "lift" and core.lift_time >= core.p.lift_delay and "start" not in rec:  # the lift begins
      import mujoco

      m, d = world.model, world.data
      force = np.zeros(3)
      other = 0.0
      for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        if "object" in (b1, b2) and "world" not in (b1, b2):
          f = np.zeros(6)
          mujoco.mj_contactForce(m, d, i, f)
          name = b1 if b2 == "object" else b2
          for k in range(3):
            if name == f"right_finger{k + 1}_link4":
              force[k] += f[0]
              break
          else:
            other += f[0]
      Tn = world.object_pose()
      rec["start"] = dict(effort=np.asarray(pipe.detector.effort, float).tolist(), force=force.tolist(), other=other, tip_err=np.linalg.norm(core.tip_pos() - pipe.target_points, axis=1).tolist(),
                          moved=float(np.linalg.norm(Tn[:3, 3] - T0[:3, 3])),
                          turned=float(np.degrees(np.arccos(np.clip((np.trace(Tn[:3, :3] @ T0[:3, :3].T) - 1) / 2, -1, 1)))))
    if "ref" in rec and "lost" not in rec and phase in ("lift", "hold"):
      Tn = world.object_pose()
      gap = float(np.linalg.norm(Tn[:3, :3] @ rec["ref"] + Tn[:3, 3] - pipe.core.tip_pos().mean(axis=0)))
      rec.setdefault("gap0", gap)
      if gap > rec["gap0"] + 0.04:  # the grasp point has left the fingertips
        core = pipe.core
        rec["lost"] = dict(phase=phase, theta=float(core.pivot_theta), vertical=core.pivot_z is not None,
                           lift_time=float(core.lift_time), palm_rise=float(core.palm_pos()[2] - core.lift_palm_z0))
    if phase == "lift" and pipe.core.lift_time >= pipe.core.p.lift_delay:
      core = pipe.core
      q_meas = world.read()[0]
      margin = np.minimum(q_meas - core.arm_lower, core.arm_upper - q_meas)
      lag = np.abs(np.asarray(qa) - q_meas)
      tr = rec.setdefault("track", dict(min_margin=9.0, joint=-1, max_lag=0.0, lag_joint=-1, q_end=None))
      if margin.min() < tr["min_margin"]:
        tr["min_margin"], tr["joint"] = float(margin.min()), int(margin.argmin()) + 1
      if lag.max() > tr["max_lag"]:
        tr["max_lag"], tr["lag_joint"] = float(lag.max()), int(lag.argmax()) + 1
      tr["q_end"] = np.degrees(q_meas).round(0).tolist()
    if phase == "hold":
      Tn = world.object_pose()
      ref = rec.get("ref", asset.com)
      rec["rise"] = float((Tn[:3, :3] @ ref + Tn[:3, 3] - (T0[:3, :3] @ ref + T0[:3, 3]))[2])
      rec["clear"] = float((verts @ Tn[:3, :3].T + Tn[:3, 3])[:, 2].min() - table_z)
      Rr = Tn[:3, :3] @ T0[:3, :3].T
      rec["tilt"] = float(np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))))
    return out

  pipe._send = tracked
  res = pipe.run()
  mode = next((ln.split()[-1] for ln in logs if "approach:" in ln), "?")
  held = rec["rise"] >= 0.10 and rec["clear"] >= 0.05
  return dict(group=group, object=name, outcome=res["outcome"], reason=res.get("reason", "")[:60], mode=mode,
              held=bool(held), level=bool(held and rec["tilt"] <= 20.0), tilt=rec["tilt"], rise=rec["rise"], clear=rec["clear"], track=rec.get("track"), lost=rec.get("lost"), start=rec.get("start"), attempts=res.get("attempts"),
              handle_dir=_handle_dir(rec.get("ref"), T0, asset),
              close_log=[ln.split("] ", 1)[1][:90] for ln in logs if ln.startswith("[close]") and ("lift stage" in ln or "weak grip" in ln or "never" in ln)],
              lift_log=next((ln.split("] ", 1)[1] for ln in logs if "lift stage after" in ln), ""), x=float(T0[0, 3]), y=float(T0[1, 3]),
              grasp_to_com=float(np.linalg.norm(rec["ref"] - asset.com)) if "ref" in rec else float("nan"),
              reach_time=next((float(ln.split("handoff after")[1].split()[0]) for ln in logs if "handoff after" in ln), float("nan")))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy", type=Path, default=None)
  parser.add_argument("--episodes", type=int, default=12)
  parser.add_argument("--groups", nargs="*", default=list(GROUPS))
  parser.add_argument("--approach", default="auto")
  parser.add_argument("--approach-set", nargs="*", default=[], metavar="FIELD=VALUE", help="ApproachParams overrides")
  parser.add_argument("--contact", choices=("effort", "true"), default="effort")
  parser.add_argument("--lift-speed", type=float, default=None)
  parser.add_argument("--freeze", type=float, default=0.5, help="freeze the fingers this long into the lift [s]; negative: never")
  parser.add_argument("--reach", nargs="*", default=[], metavar="FIELD=VALUE", help="ReachParams overrides")
  parser.add_argument("--no-pivot", action="store_true", help="hanging lift instead of tilt-then-lift")
  parser.add_argument("--grasp", nargs="*", default=[], metavar="FIELD=VALUE", help="GraspParams overrides")
  parser.add_argument("--hold", type=float, default=1.5, help="hold time before the check [s]")
  parser.add_argument("--x", type=float, nargs=2, default=(0.40, 0.52), help="range of the object's x position [m]")
  parser.add_argument("--face", action="store_true", help="turn joint 1 towards the object at the start")
  parser.add_argument("--seed", type=int, default=0, help="offset of the episode seeds")
  parser.add_argument("--cfg", nargs="*", default=[], metavar="FIELD=VALUE", help="RunConfig overrides (numbers)")
  parser.add_argument("--select", nargs="*", default=[], metavar="FIELD=VALUE", help="SelectParams overrides")
  parser.add_argument("--lever-policy", type=Path, default=None, help="policy for the lever grasp; turns that grasp on")
  parser.add_argument("--handle-policy", type=Path, default=None, help="policy for handles of standing objects (the jug)")
  parser.add_argument("--support", type=int, default=None)
  parser.add_argument("--jobs", type=int, default=14)
  parser.add_argument("--out", type=Path, default=None)
  args = parser.parse_args()
  opts = dict(handle_policy=args.handle_policy, lever_policy=args.lever_policy, select={k: float(v) for k, v in (kv.split("=") for kv in args.select)}, cfg={k: (int(v) if k == "grasp_attempts" else float(v)) for k, v in (kv.split("=") for kv in args.cfg)}, face=args.face, x=tuple(args.x), hold=args.hold, grasp={k: float(v) for k, v in (kv.split("=") for kv in args.grasp)}, pivot=not args.no_pivot, reach={k: float(v) for k, v in (kv.split("=") for kv in args.reach)}, approach=args.approach, support=args.support, contact=args.contact, lift_speed=args.lift_speed, freeze=None if args.freeze < 0 else args.freeze,
              approach_overrides={k: float(v) for k, v in (kv.split("=") for kv in args.approach_set)})
  jobs = [(g, n, args.policy, args.seed + 100 * i + s, opts) for g in args.groups for i, n in enumerate(GROUPS[g]) for s in range(args.episodes)]
  with mp.get_context("spawn").Pool(args.jobs) as pool:
    rows = pool.map(_run, jobs)
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1))
  print(f"{'group':8s} {'object':22s} reached  lift  held  level  side  median tilt of held   ({args.episodes} episodes, policy {args.policy.name if args.policy else 'none'})")
  for g in args.groups:
    for n in GROUPS[g]:
      r = [x for x in rows if x["object"] == n]
      held = [x for x in r if x["held"]]
      tilt = f"{np.median([x['tilt'] for x in held]):4.0f} deg" if held else "   -"
      print(f"{g:8s} {n:22s} {sum(x['outcome'] != 'aborted' for x in r):4d}  {sum(x['outcome'] == 'lifted' for x in r):5d} {len(held):5d} "
            f"{sum(x['level'] for x in r):5d} {sum(x['mode'] == 'side' for x in r):5d}   {tilt}")
    r = [x for x in rows if x["group"] == g]
    print(f"{g:8s} {'TOTAL':22s} {sum(x['outcome'] != 'aborted' for x in r):4d}  {sum(x['outcome'] == 'lifted' for x in r):5d} "
          f"{sum(x['held'] for x in r):5d} {sum(x['level'] for x in r):5d}   of {len(r)}")


if __name__ == "__main__":
  main()
