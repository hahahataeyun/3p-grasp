"""Dry run of the whole pipeline (reach -> close -> lift -> place) in CPU MuJoCo.

Each episode places the object at a random pose on the table, starts the arm from a random
configuration around home, and runs ``tpg.deploy.pipeline`` exactly as on the robot, with the
simulation standing in for the arm, the hand and the tracker.

  uv run python scripts/sim_pipeline.py --objects orange rubiks_cube --episodes 10 \
      --policy deploy/policy/b2_d04_hold5_s1_999.npz [--video outputs/videos/pipeline]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

ARM_NOISE = np.array([0.5, 0.35, 0.35, 0.5, 0.35, 0.6])


class _Recorder:
  """Wraps a SimWorld and grabs an annotated frame every other tick (half speed at 25 fps)."""

  def __init__(self, world, writer, title: str, z0: float):
    import mujoco
    from PIL import ImageFont

    self.w, self.title, self.z0, self.writer = world, title, z0, writer
    world.model.vis.global_.offwidth, world.model.vis.global_.offheight = 960, 720
    self.renderer = mujoco.Renderer(world.model, 720, 960)
    self.cam = mujoco.MjvCamera()
    self.cam.distance, self.cam.elevation, self.cam.azimuth = 0.9, -22.0, 150.0
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
    self.font = ImageFont.truetype(font, 20) if Path(font).exists() else ImageFont.load_default()
    self.big = ImageFont.truetype(font, 40) if Path(font).exists() else ImageFont.load_default()
    self.k, self.phase, self.last = 0, "", None
    self.pipe = None  # set by the caller: the three-point interface is read from it

  def __getattr__(self, name):
    return getattr(self.w, name)

  def _draw(self, banner=None):
    from PIL import Image, ImageDraw

    img = Image.fromarray(self.last)
    draw = ImageDraw.Draw(img, "RGBA")
    rise = 1e3 * (self.w.object_pose()[2, 3] - self.z0)
    lines = [self.title, f"t = {self.k * 0.01:5.2f} s   phase: {self.phase}", f"object rise = {rise:6.1f} mm"]
    draw.rectangle((0, 0, 520, 8 + 26 * len(lines)), fill=(0, 0, 0, 150))
    for i, line in enumerate(lines):
      draw.text((10, 6 + 26 * i), line, fill=(255, 255, 255), font=self.font)
    if banner:
      text, color = banner
      w = draw.textlength(text, font=self.big)
      x, y = (img.width - w) / 2, img.height - 90
      draw.rectangle((x - 20, y - 10, x + w + 20, y + 56), fill=(0, 0, 0, 190))
      draw.text((x, y), text, fill=color, font=self.big)
    return np.asarray(img)

  def _interface(self) -> None:
    """Three-point interface: thumb (red), index (green), middle (blue) targets and the
    triangle between them, drawn into the scene."""
    import mujoco

    pts = None if self.pipe is None else self.pipe.target_points
    if pts is None:
      return
    scn = self.renderer.scene
    colors = ((1.0, 0.15, 0.15, 1.0), (0.1, 0.85, 0.2, 1.0), (0.2, 0.4, 1.0, 1.0))
    for p, rgba in zip(pts, colors, strict=True):
      if scn.ngeom >= scn.maxgeom:
        return
      mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.007),
                          np.asarray(p, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
      scn.ngeom += 1
    for a, b in ((0, 1), (1, 2), (2, 0)):
      if scn.ngeom >= scn.maxgeom:
        return
      g = scn.geoms[scn.ngeom]
      mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                          np.asarray((1.0, 0.9, 0.1, 1.0), np.float32))
      mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.002, np.asarray(pts[a], float), np.asarray(pts[b], float))
      scn.ngeom += 1

  def command(self, qa, qh):
    self.w.command(qa, qh)
    if self.k % 2 == 0:
      self.cam.lookat[:] = [0.32, 0.0, 0.15]
      self.renderer.update_scene(self.w.data, self.cam)
      self._interface()
      self.last = self.renderer.render()
      self.writer.append_data(self._draw())
    self.k += 1

  def finish(self, text: str, ok: bool) -> None:
    if self.last is None:
      self.renderer.update_scene(self.w.data, self.cam)
      self.last = self.renderer.render()
    frame = self._draw((text, (40, 200, 80) if ok else (230, 60, 60)))
    for _ in range(30):
      self.writer.append_data(frame)


def _run(args):
  name, policy_path, episodes, seed, opts = args
  from tpg.deploy.pipeline import Pipeline, RunConfig
  from tpg.deploy.policy import NumpyPolicy
  from tpg.deploy.sim_backend import SimWorld, placed_pose, upright_rotation
  from tpg.objects import ycb
  from tpg.sim import scene

  asset = ycb.load(name)
  R_up = upright_rotation(asset) if opts["upright"] else None
  policy = NumpyPolicy(policy_path) if policy_path else None
  policy_v2 = None
  if opts.get("policy_v2"):
    from tpg.deploy.grasp_core_v2 import PolicyV2

    policy_v2 = PolicyV2(opts["policy_v2"])
  rng = np.random.default_rng(seed)
  rows = []
  writer = None
  if opts["video"]:
    import imageio.v2 as imageio

    Path(opts["video"]).mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(Path(opts["video"]) / f"{name}.mp4", fps=25, codec="libx264", quality=7,
                                macro_block_size=1)
  for ep in range(episodes):
    world = SimWorld(asset, vendor_hand=bool(policy and policy.meta.get("vendor_hand")), seed=seed + ep)
    world.pose_noise_pos, world.pose_noise_rot = opts["noise_pos"], opts["noise_rot"]
    xy, yaw = [rng.uniform(0.33, 0.50), rng.uniform(-0.12, 0.12)], rng.uniform(-np.pi, np.pi)
    T = scene.resting_pose(asset, xy, yaw) if R_up is None else placed_pose(asset, R_up, xy, yaw)
    q_arm = scene.ARM_STARTS[opts["start"]] + rng.uniform(-ARM_NOISE, ARM_NOISE) * opts["start_noise"]
    q_arm[0] += np.arctan2(T[1, 3], T[0, 3])
    world.set_state(q_arm, scene.nominal_hand_pose(), T)
    world.settle()
    z0 = world.object_pose()[2, 3]
    settled = world.object_pose()
    stood = float(np.degrees(np.arccos(np.clip(np.trace(settled[:3, :3].T @ T[:3, :3]) / 2 - 0.5, -1, 1)))) < 10.0
    height = float(np.ptp(np.asarray(asset.mesh().vertices) @ settled[:3, :3].T, axis=0)[2])
    backend = world
    if writer is not None and ep < opts["video_episodes"]:
      backend = _Recorder(world, writer, f"{name}  episode {ep + 1}/{min(episodes, opts['video_episodes'])}", z0)
    cfg = RunConfig(stop_after=opts["stop_after"], contact=opts["contact"], speed_scale=opts["speed_scale"],
                    handoff_pad_max_deg=opts["pad_max"], reach_overrides=tuple(opts["reach"]),
                    arm_residual=False if opts.get("no_arm_residual") else None)
    pipe = Pipeline(backend, asset, policy, cfg, policy_v2=policy_v2, log=print if os.environ.get("TPG_LOG") else (lambda *_: None))
    if opts["handle"]:  # anchor on the part far from the centre of mass, as a user clicking a handle
      from tpg.heatmap.affordance import Heatmap

      heatmap = Heatmap.load(asset.dir / "heatmap.npz")
      good = np.flatnonzero(heatmap.base > 0.5)
      far = np.linalg.norm(heatmap.thumb[good] - asset.com, axis=1)
      pipe.reach.set_anchor(heatmap.thumb[good[np.argsort(far)[int(rng.uniform(0.3, 0.8) * len(good))]]], 0.03)
    if isinstance(backend, _Recorder):
      backend.pipe = pipe
    peak = [0.0]
    verts = np.asarray(asset.mesh().vertices)
    floor = float((verts @ settled[:3, :3].T + settled[:3, 3])[:, 2].min())
    send = pipe._send

    def tracked_send(phase, qa, qh, _send=send, _peak=peak, _world=world, _z0=z0, _b=backend, _verts=verts, _floor=floor, **extra):
      if isinstance(_b, _Recorder):
        _b.phase = phase
      _send(phase, qa, qh, **extra)
      if phase == "hold":
        Tn = _world.object_pose()
        _peak[0] = float((_verts @ Tn[:3, :3].T + Tn[:3, 3])[:, 2].min() - _floor)  # clearance of the lowest point, last value

    pipe._send = tracked_send
    res = pipe.run()
    if isinstance(backend, _Recorder):
      held = peak[0] >= 0.05
      text = "HELD OFF THE TABLE" if held else ("ABORTED: " + res.get("reason", "")[:28] if res["outcome"] == "aborted" else "NOT HELD")
      backend.finish(text.upper(), held)
    final_drop = world.object_pose()[2, 3] - z0
    if os.environ.get("TPG_LOG"):
      print(f"[check] clearance at end of hold {1e3 * peak[0]:.0f} mm")
    rows.append(dict(outcome=res["outcome"], reason=res.get("reason", ""), held=peak[0] >= 0.05, final_z=final_drop,
                     stood=stood, height=height))
  if writer is not None:
    writer.close()
  return name, rows


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--objects", nargs="*", default=["orange", "rubiks_cube", "tomato_soup_can", "potted_meat_can"])
  parser.add_argument("--policy", type=Path, default=None)
  parser.add_argument("--policy-v2", type=Path, default=None, help="steerable policy v2 npz (fingers 1,2,3, grip 0.7)")
  parser.add_argument("--no-arm-residual", action="store_true", help="v2: zero the 6 arm residuals (RB-Y1M condition)")
  parser.add_argument("--episodes", type=int, default=10)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--stop-after", choices=("reach", "close", "lift"), default="lift")
  parser.add_argument("--contact", choices=("effort", "true"), default="effort")
  parser.add_argument("--speed-scale", type=float, default=1.0)
  parser.add_argument("--noise-pos", type=float, default=0.0, help="tracker position noise, std [m]")
  parser.add_argument("--noise-rot", type=float, default=0.0, help="tracker rotation noise, std [rad]")
  parser.add_argument("--handle", action="store_true", help="anchor the grasp on the part far from the centre of mass")
  parser.add_argument("--upright", action="store_true", help="start each object standing (tallest stable pose)")
  parser.add_argument("--start", choices=("fingers down", "palm down"), default="fingers down")
  parser.add_argument("--start-noise", type=float, default=1.0, help="scale of the joint noise on the start")
  parser.add_argument("--reach", nargs="*", default=[], metavar="FIELD=VALUE", help="ReachParams overrides, e.g. w_j5=0.003")
  parser.add_argument("--pad-max", type=float, default=70.0, help="handoff pad-angle gate [deg]")
  parser.add_argument("--video", type=Path, default=None, help="directory; one video per object")
  parser.add_argument("--video-episodes", type=int, default=6)
  args = parser.parse_args()
  opts = {k: getattr(args, k) for k in ("stop_after", "contact", "speed_scale", "noise_pos", "noise_rot", "pad_max", "upright", "handle", "start", "start_noise")}
  opts["video"] = str(args.video) if args.video else None
  opts["reach"] = [(kv.split("=")[0], float(kv.split("=")[1])) for kv in args.reach]
  opts["video_episodes"] = args.video_episodes
  opts["policy_v2"] = str(args.policy_v2) if args.policy_v2 else None
  opts["no_arm_residual"] = args.no_arm_residual
  jobs = [(n, args.policy, args.episodes, args.seed + 1000 * i, opts) for i, n in enumerate(args.objects)]
  with mp.get_context("spawn").Pool(min(len(jobs), 12)) as pool:
    results = pool.map(_run, jobs)
  print(f"{'object':22s} reached  lift-stage  held (5 cm)   aborted  kept start pose  height   ({args.episodes} episodes)")
  for name, rows in results:
    n = len(rows)
    reached = sum(r["outcome"] != "aborted" for r in rows)
    lifted = sum(r["outcome"] == "lifted" for r in rows)
    held = sum(r["held"] for r in rows)
    stood = sum(r["stood"] for r in rows)
    print(f"{name:22s} {reached:3d}/{n}    {lifted:3d}/{n}      {held:3d}/{n}     {n - reached:3d}       {stood:3d}/{n}       "
          f"{1e3 * np.median([r['height'] for r in rows]):4.0f} mm")
    for reason in sorted({r["reason"] for r in rows if r["reason"]}):
      print(f"    abort: {reason}  x{sum(r['reason'] == reason for r in rows)}")


if __name__ == "__main__":
  main()
