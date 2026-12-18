"""Policy preview: simulate the whole run from the robot's present state, without moving it.

The simulated arm starts at the measured joint angles (read through the arm bridge, read-only),
the object at the pose the tracker reports, and the same pipeline that would run on the robot
(reach -> close with the policy -> lift -> place, same speed scale and safety filter) is rolled
out in MuJoCo. The result is a frame sequence and a summary for the dashboard.

  run.sh preview --object cube_puzzle_play --calib-session S --endpoint tcp://127.0.0.1:9590 --out DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from tpg.deploy import real_backend as rb
from tpg.deploy.pipeline import STAGES, Pipeline, RunConfig
from tpg.deploy.policy import NumpyPolicy
from tpg.deploy.safety import SafetyConfig
from tpg.deploy.sim_backend import SimWorld
from tpg.deploy.sketch import Sketch
from tpg.objects import ycb
from tpg.sim import scene

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POLICY = ROOT / "deploy" / "policy" / "b2_d04_hold5_s1_999.npz"


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--object", required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
  parser.add_argument("--stop-after", choices=STAGES, default="lift")
  parser.add_argument("--speed-scale", type=float, default=0.5)
  parser.add_argument("--hand-speed-scale", type=float, default=None, help="finger speed while reaching (default: --speed-scale)")
  parser.add_argument("--approach", choices=("auto", "top", "side"), default="auto", help="reach direction")
  parser.add_argument("--lift-speed", type=float, default=None, help="scripted lift speed [m/s] (default: 0.15, as trained)")
  parser.add_argument("--anchor", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                      help="grasp anchor in the object (mesh) frame [m]; default: the centre of mass")
  parser.add_argument("--anchor-sigma", type=float, default=0.03, help="[m] extent of the preferred region")
  parser.add_argument("--guards", choices=("essential", "full"), default="essential")
  parser.add_argument("--endpoint", default="tcp://127.0.0.1:9590")
  parser.add_argument("--calib-session", default=None)
  parser.add_argument("--c2r", type=Path, default=None)
  parser.add_argument("--table-z", type=float, default=0.0085)
  parser.add_argument("--bridge-ports", type=int, nargs=3, default=[5621, 5622, 5623])
  parser.add_argument("--q-arm", default=None, help="JSON list of 6 joint angles instead of the bridge (tests)")
  parser.add_argument("--pose-base", default=None, help="JSON 16 numbers T_base_object instead of the tracker (tests)")
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  summary = dict(state="failed", object=args.object, started=time.strftime("%H:%M:%S"))

  def finish(**extra):
    summary.update(extra)
    (args.out / "result.json").write_text(json.dumps(summary, indent=1))
    print(f"[preview] {summary.get('text') or summary.get('reason') or summary['state']}")

  asset = ycb.load(args.object)
  if args.q_arm is not None:
    q_arm = np.array(json.loads(args.q_arm), dtype=float)
  else:
    arm = rb.RosArm(*args.bridge_ports)
    q_arm = arm.read()
    arm.close(False)
  if args.pose_base is not None:
    T = np.array(json.loads(args.pose_base), dtype=float).reshape(4, 4)
  else:
    session = args.calib_session or sorted(p.name for p in rb.CAM_PARAM.iterdir() if (rb.HANDEYE / p.name).is_dir())[-1]
    tracker = rb.TrackerClient(args.endpoint, asset.name, rb.load_c2r(args.c2r or rb.find_c2r(session)), session)
    t0, T = time.monotonic(), None
    while time.monotonic() - t0 < 8.0:
      T, age = tracker.latest()
      if T is not None and age < 0.5:
        break
      time.sleep(0.1)
    counts, status = dict(tracker.counts), tracker.last_status
    tracker.close()
    if T is None:
      return finish(reason=f"no valid tracker pose (messages {counts}, last status '{status}')")

  # The simulated table is at z = 0: shift the tracked pose down by the table height, and never
  # start with the object inside the table.
  verts = np.asarray(asset.mesh().vertices)
  low = float((verts @ T[:3, :3].T + T[:3, 3])[:, 2].min())
  T_sim = T.copy()
  T_sim[2, 3] += 0.001 - min(low, args.table_z) if low < args.table_z else -args.table_z
  summary.update(object_centre_base=np.round(T[:3, 3], 3).tolist(), lowest_point_mm=round(1e3 * low, 1),
                 q_arm_deg=np.round(np.degrees(q_arm), 1).tolist())

  world = SimWorld(asset, seed=0)
  world.set_state(q_arm, scene.nominal_hand_pose(), T_sim)
  z0 = world.object_pose()[2, 3]
  sketch = Sketch(world.model, verts, world.object_body, size=(640, 480))
  centre = world.object_pose()[:3, 3]
  sketch.set_camera((0.6 * centre[0] + 0.05, 0.6 * centre[1], 0.20), distance=1.25, azimuth=35.0 if centre[1] < 0 else -35.0, elevation=24.0)
  policy = NumpyPolicy(args.policy)
  logs = []
  cfg = RunConfig(stop_after=args.stop_after, speed_scale=args.speed_scale, table_z=0.0,
                  hand_speed_scale=args.hand_speed_scale, lift_speed=args.lift_speed, approach=args.approach,
                  safety=SafetyConfig(level=args.guards))
  pipe = Pipeline(world, asset, policy, cfg, log=lambda *p: logs.append(" ".join(str(x) for x in p)))
  if args.anchor is not None:
    pipe.reach.set_anchor(np.asarray(args.anchor, dtype=float), args.anchor_sigma)
  state = dict(k=0, peak=0.0, frames=0, phases=[])
  send = pipe._send

  def tracked(phase, qa, qh, **extra):
    send(phase, qa, qh, **extra)
    rise = world.object_pose()[2, 3] - z0
    if phase == "hold":
      state["peak"] = max(state["peak"], rise)
    if state["k"] % 5 == 0:  # 20 frames per simulated second
      lines = [f"PREVIEW (simulation)  {asset.name}", f"t = {state['k'] * 0.01:5.2f} s   phase: {phase}",
               f"object rise {1e3 * rise:5.0f} mm"]
      img = sketch.render(world.data, pipe.target_points, lines)
      cv2.imwrite(str(args.out / f"f{state['frames']:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 62])
      state["frames"] += 1
      state["phases"].append(phase)
    state["k"] += 1

  pipe._send = tracked
  result = pipe.run()
  held = state["peak"] >= 0.10
  outcome = result["outcome"]
  text = {
    "aborted": f"would abort: {result.get('reason', '')}",
    "reached": "reaches the pre-grasp (stops there)",
    "closed": "closes on the object (no lift requested)",
    "no_lift": "closes but never starts the lift",
    "lifted": f"lifts; object {'held' if held else 'NOT held'} (peak rise {1e3 * state['peak']:.0f} mm)",
  }[outcome]
  finish(state="done", outcome=outcome, held=bool(held), text=text, frames=state["frames"], fps=20,
         sim_seconds=round(state["k"] * 0.01, 2), safety_events=dict(pipe.safety.events), log=logs[-6:],
         phases=state["phases"])


if __name__ == "__main__":
  main()
