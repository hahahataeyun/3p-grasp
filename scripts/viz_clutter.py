"""Render cluttered pre-grasp scenes from ``tpg.rl.clutter`` (robot at the handoff, target in orange, neighbours in
colour, the three target contacts as red spheres), as a contact sheet and per-scene images.

  MUJOCO_GL=egl uv run python scripts/viz_clutter.py assets/clutter/clutter_test.npy --out outputs/clutter/v0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tpg.rl.clutter import _free_adr, build
from tpg.robot import xarm6_wuji as rw


def render_scene(s: dict, width: int, height: int, views) -> list[np.ndarray]:
  from tpg.rl.clutter import tote_boxes

  tote = s.get("tote")
  m = build(s["target"], list(s["neighbours"]), tote=tote_boxes(*tote) if tote is not None else None)
  d = mujoco.MjData(m)
  d.qpos[rw.joint_qpos_adr(m, rw.ARM_JOINTS)] = s["q_arm"]
  d.qpos[rw.joint_qpos_adr(m, rw.HAND_JOINTS)] = s["q_hand_settled"]

  def put(body, T):
    a = _free_adr(m, body)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, T[:3, :3].ravel())
    d.qpos[a : a + 3], d.qpos[a + 3 : a + 7] = T[:3, 3], q

  put("object", s["target_pose_settled"])
  for k, T in enumerate(s["neighbour_poses"]):
    put(f"n{k}_object", T if s["near"][k] else np.block([[np.eye(3), np.array([[5.0], [5.0], [0.0]])], [np.zeros((1, 3)), np.ones((1, 1))]]))
  m.geom_rgba[m.geom("object_visual").id] = (0.95, 0.55, 0.15, 1.0)
  m.vis.global_.offwidth, m.vis.global_.offheight = width, height
  m.vis.headlight.ambient[:] = 0.45
  for g in range(m.ngeom):
    if m.geom(g).name == "ground":
      m.geom_rgba[g] = (0.85, 0.85, 0.82, 1.0)
  mujoco.mj_forward(m, d)
  r = mujoco.Renderer(m, height, width)
  centre = s["target_pose_settled"][:3, 3]
  out = []
  for az, el, dist in views:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = centre + np.array([0.0, 0.0, 0.03])
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
    r.update_scene(d, cam)
    for p in s["contacts_w"]:
      g = r.scene.geoms[r.scene.ngeom]
      mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.006), p, np.eye(3).ravel(),
                          np.array([0.9, 0.05, 0.05, 1.0], np.float32))
      r.scene.ngeom += 1
    out.append(r.render())
  r.close()
  return out


def handoff_scenes(path: Path, n: int, seed: int = 0) -> list[dict]:
  """Rows of a ``tpg.rl.handoff_clutter`` dataset as scene dicts for ``render_scene``."""
  from tpg.objects import ycb
  from tpg.rl.clutter import _surface

  d = np.load(path, allow_pickle=True)
  names = [str(x) for x in d["object_names"]]
  rows = np.arange(len(d["object_id"]))[:n] if seed < 0 else np.random.default_rng(seed).permutation(len(d["object_id"]))[:n]
  out = []
  for r in rows:
    T = d["object_pose"][r]
    ids = [int(i) for i in d["neighbour_ids"][r] if i >= 0]
    nbs = [names[i] for i in ids]
    poses = d["neighbour_poses"][r][: len(ids)]
    pts = d["targets_object"][r] @ T[:3, :3].T + T[:3, 3]
    gaps = [min(float(np.linalg.norm(_surface(ycb.load(nm)) @ P[:3, :3].T + P[:3, 3] - p, axis=1).min())
                for nm, P in zip(nbs, poses, strict=True)) for p in pts]
    out.append(dict(target=names[int(d["object_id"][r])], neighbours=nbs, near=np.ones(len(ids), bool),
                    neighbour_poses=poses, q_arm=d["q_arm"][r], q_hand_settled=d["q_hand"][r], target_pose_settled=T,
                    contacts_w=pts, contact_gap=np.array(gaps), covered=bool(d["covered"][r]),
                    tote=((d["tote_pose"][r][0], d["tote_pose"][r][1]), float(d["tote_pose"][r][2]))
                    if "has_tote" in d and d["has_tote"][r] > 0 else None))
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("scenes", type=Path)
  ap.add_argument("--out", type=Path, default=Path("outputs/clutter/v0"))
  ap.add_argument("--n", type=int, default=8)
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=480)
  ap.add_argument("--handoff", action="store_true", help="scenes is a tpg.rl.handoff_clutter .npz")
  ap.add_argument("--seed", type=int, default=0, help="row order for --handoff (-1: as stored)")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  if args.handoff:
    scenes = handoff_scenes(args.scenes, args.n, seed=args.seed)
  else:
    scenes = [s for s in np.load(args.scenes, allow_pickle=True) if s.get("ok")][: args.n]
  font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
  views = [(135.0, -35.0, 0.55), (225.0, -55.0, 0.50)]
  tiles = []
  for i, s in enumerate(scenes):
    imgs = render_scene(s, args.width, args.height, views)
    gaps = ", ".join(f"{1e3 * g:.0f}" for g in s["contact_gap"])
    names = ", ".join(n.replace("dexbench_", "db_") for n, ok in zip(s["neighbours"], s["near"], strict=True) if ok)
    for j, img in enumerate(imgs):
      pil = Image.fromarray(img)
      dr = ImageDraw.Draw(pil, "RGBA")
      text = [f"target: {s['target']}", f"neighbours: {names}", f"contact-to-neighbour gaps: {gaps} mm"
              + (" (a contact covered)" if s.get("covered") else "")]
      dr.rounded_rectangle((8, 8, 8 + max(dr.textlength(t, font=font) for t in text) + 16, 14 + 20 * len(text)), 6,
                           fill=(255, 255, 255, 210))
      for k, t in enumerate(text):
        dr.text((16, 12 + 20 * k), t, fill=(20, 20, 20), font=font)
      img = np.asarray(pil)
      imageio.imwrite(args.out / f"scene{i:02d}_v{j}.png", img)
      if j == 0:
        tiles.append(img)
  cols = 4
  while len(tiles) % cols:
    tiles.append(np.full_like(tiles[0], 255))
  sheet = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(len(tiles) // cols)])
  imageio.imwrite(args.out / "sheet.jpg", sheet, quality=88)
  print("wrote", args.out / "sheet.jpg", len(scenes), "scenes")


if __name__ == "__main__":
  main()
