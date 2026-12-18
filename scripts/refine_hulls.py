"""Finer convex decomposition for an object whose thin parts the default one (CoACD threshold
0.05, 16 hulls) fattens: the elephant jug's handle is 19-31 mm wide and its hulls 36-54 mm.
The old parts are kept in ``collision_coarse``. Simulation, training and the reach collision
model all read ``collision/``, so regenerate pre-grasp datasets and retrain after changing it.

  TPG_OBJECT_SET=lab uv run python scripts/refine_hulls.py plastic_elephant_jug --threshold 0.02 --max-hulls 40
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
import trimesh


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("name")
  parser.add_argument("--threshold", type=float, default=0.02)
  parser.add_argument("--max-hulls", type=int, default=40)
  args = parser.parse_args()
  import coacd

  from tpg.objects import ycb

  asset = ycb.load(args.name)
  mesh = asset.mesh()
  coacd.set_log_level("error")
  parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)), threshold=args.threshold, max_convex_hull=args.max_hulls)
  out, keep = asset.dir / "collision", asset.dir / "collision_coarse"
  if not keep.exists():
    shutil.copytree(out, keep)
  for old in out.glob("*.obj"):
    old.unlink()
  for i, (verts, faces) in enumerate(parts):
    trimesh.Trimesh(verts, faces).export(out / f"{i:02d}.obj")
  volume = sum(trimesh.Trimesh(v, f).convex_hull.volume for v, f in parts)
  print(f"{args.name}: {len(parts)} hulls, total hull volume {1e6 * volume:.0f} cm^3 (mesh convex hull {1e6 * mesh.convex_hull.volume:.0f} cm^3)")


if __name__ == "__main__":
  main()
