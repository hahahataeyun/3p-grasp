"""Render the reactive reaching controller from random initial arm configurations.

Kinematic rollouts, as in ``tpg.eval.reach_sweep``: the commanded joint velocities are
integrated without physics. Every episode draws a new object pose on the table and a new arm
start (home posture plus joint noise, rejected if the hand starts too low or too close to the
object). The selected contact triple (red) and the fingertip pre-grasp targets (green) are drawn.

  MUJOCO_GL=egl uv run python scripts/render_reach.py --object tomato_soup_can --episodes 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tpg.heatmap.affordance import Heatmap
from tpg.objects import ycb
from tpg.reach.controller import ReachController, ReachParams
from tpg.rl.handoff import THUMB_STANDOFF, WRAP_STANDOFF
from tpg.sim import scene

ARM_NOISE = np.array([0.5, 0.35, 0.35, 0.5, 0.35, 0.6])  # [rad] uniform half-range per joint
OUTCOME = {"handoff": (40, 200, 80), "timeout": (230, 60, 60), "no target": (230, 60, 60)}


def _font(size: int):
  path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
  return ImageFont.truetype(path, size) if Path(path).exists() else ImageFont.load_default()


def _overlay(frame, lines, banner, font, big):
  img = Image.fromarray(frame)
  draw = ImageDraw.Draw(img, "RGBA")
  draw.rectangle((0, 0, 620, 8 + 26 * len(lines)), fill=(0, 0, 0, 150))
  for i, line in enumerate(lines):
    draw.text((10, 6 + 26 * i), line, fill=(255, 255, 255), font=font)
  if banner is not None:
    text, color = banner
    w = draw.textlength(text, font=big)
    x, y = (img.width - w) / 2, img.height - 90
    draw.rectangle((x - 20, y - 10, x + w + 20, y + 60), fill=(0, 0, 0, 190))
    draw.text((x, y), text, fill=color, font=big)
  return np.asarray(img)


def _sphere(scn, pos, radius, rgba):
  if scn.ngeom >= scn.maxgeom:
    return
  mujoco.mjv_initGeom(
    scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), np.asarray(pos, float),
    np.eye(3).ravel(), np.asarray(rgba, np.float32),
  )
  scn.ngeom += 1


def _sample_start(ctrl: ReachController, T: np.ndarray, rng) -> np.ndarray:
  """Home posture plus joint noise, with the hand above the table and clear of the object."""
  centre = T[:3, 3]
  for _ in range(200):
    q = np.concatenate([scene.ARM_HOME, ctrl.q_hand_nominal[:12]])
    q[:6] += rng.uniform(-ARM_NOISE, ARM_NOISE)
    q[0] += np.arctan2(T[1, 3], T[0, 3])
    q[:6] = np.clip(q[:6], ctrl.q_min[:6], ctrl.q_max[:6])
    ctrl._set_state(q, T)
    palm = ctrl.data.site_xpos[ctrl.palm]
    tips = ctrl.tip_positions()
    if tips[:, 2].min() > 0.10 and palm[2] > 0.12 and np.linalg.norm(tips - centre, axis=1).min() > 0.15:
      return q
  raise RuntimeError("no admissible start configuration")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--object", default="tomato_soup_can")
  parser.add_argument("--episodes", type=int, default=8)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--max-time", type=float, default=10.0)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--fps", type=int, default=25, help="25 fps with every 2nd tick is half speed")
  parser.add_argument("--out", type=Path, default=None)
  args = parser.parse_args()

  asset = ycb.load(args.object)
  params = ReachParams()
  ctrl = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"), params)
  ctrl.model.vis.global_.offwidth, ctrl.model.vis.global_.offheight = args.width, args.height
  renderer = mujoco.Renderer(ctrl.model, args.height, args.width)
  cam = mujoco.MjvCamera()
  cam.distance, cam.elevation = 0.85, -22.0
  standoff = np.array([THUMB_STANDOFF, WRAP_STANDOFF, WRAP_STANDOFF])[:, None]

  out = args.out or Path("outputs/videos/reach") / f"{args.object}.mp4"
  out.parent.mkdir(parents=True, exist_ok=True)
  writer = imageio.get_writer(out, fps=args.fps, codec="libx264", quality=7, macro_block_size=1)
  font, big = _font(20), _font(44)
  rng = np.random.default_rng(args.seed)
  log = []
  for ep in range(args.episodes):
    T = scene.resting_pose(asset, [rng.uniform(0.33, 0.50), rng.uniform(-0.12, 0.12)], rng.uniform(-np.pi, np.pi))
    q = _sample_start(ctrl, T, rng)
    ctrl.reset()
    cam.lookat[:] = [0.30, 0.5 * T[1, 3], 0.18]
    cam.azimuth = 150.0 if ep % 2 == 0 else 210.0
    outcome, frame, lines, st, min_dist = "timeout", None, [], None, np.inf
    for k in range(int(args.max_time / params.dt)):
      qdot, st = ctrl.step(q, T)
      if st.target is None:
        outcome = "no target"
        break
      min_dist = min(min_dist, st.min_distance)
      if k % 2 == 0:
        renderer.update_scene(ctrl.data, cam)
        for p_c, p_g in zip(st.target.points, st.target.points + standoff * st.target.normals, strict=True):
          _sphere(renderer.scene, p_c, 0.006, (1.0, 0.1, 0.1, 1.0))
          _sphere(renderer.scene, p_g, 0.006, (0.1, 0.9, 0.2, 1.0))
        lines = [
          f"{args.object}  reach  episode {ep + 1}/{args.episodes}",
          f"t = {k * params.dt:4.2f} s",
          "tip error [mm]  thumb {:5.1f}  index {:5.1f}  middle {:5.1f}".format(*(1e3 * st.tip_error)),
          f"closest robot-object/ground distance = {1e3 * st.min_distance:5.1f} mm",
        ]
        frame = renderer.render()
        writer.append_data(_overlay(frame, lines, None, font, big))
      if st.handoff:
        outcome = "handoff"
        break
      if st.reselect:
        break
      q = q + qdot * params.dt
    rec = {
      "episode": ep + 1,
      "outcome": outcome,
      "time_s": round((k + 1) * params.dt, 2),
      "final_tip_error_mm": [round(1e3 * float(e), 1) for e in st.tip_error] if st and st.target else None,
      "min_distance_mm": round(1e3 * float(min_dist), 1) if np.isfinite(min_dist) else None,
    }
    log.append(rec)
    print(rec, flush=True)
    if frame is not None:
      banner = _overlay(frame, lines, (outcome.upper(), OUTCOME[outcome]), font, big)
      for _ in range(args.fps):
        writer.append_data(banner)
  writer.close()
  out.with_suffix(".json").write_text(json.dumps(log, indent=2))
  print(f"{sum(r['outcome'] == 'handoff' for r in log)}/{len(log)} reached handoff; wrote {out}")


if __name__ == "__main__":
  main()
