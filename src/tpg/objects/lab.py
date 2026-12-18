"""Lab objects: scanned meshes from the robot PC (``shared_data/mesh_new/<name>/<name>.obj``).

The mesh frame is kept exactly as scanned, because the MV-GoTrack tracker reports the pose of
that frame. Only the resolution is reduced (the scans have up to 400k faces) before the usual
clean-up, convex decomposition and heatmap.

  uv run python -m tpg.objects.lab [NAME ...] [--mass KG]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import trimesh

from tpg.objects import ycb

RAW_DIR = ycb.ROOT / "lab_raw"
OUT_DIR = ycb.ROOT / "lab"
DEFAULT_MASS = 0.10  # [kg] not measured; only the simulated dry run uses it


def available_raw() -> list[str]:
  return sorted(p.parent.name for p in RAW_DIR.glob("*/*.obj") if p.stem == p.parent.name)


def process(name: str, *, mass: float = DEFAULT_MASS, max_faces: int = 16000, max_hulls: int = 16):
  import coacd

  raw = trimesh.load(RAW_DIR / name / f"{name}.obj", process=False, force="mesh")
  mesh = trimesh.Trimesh(np.asarray(raw.vertices), np.asarray(raw.faces), process=False)
  extent = float(np.ptp(mesh.vertices, axis=0).max())
  if not 0.01 < extent < 1.0:
    raise ValueError(f"{name}: extent {extent:.3f} m; the mesh does not look like metres")
  # Unlike the YCB scans, several of these meshes are CAD-like: a few large faces in more than
  # one shell. Keep every shell, and bring the vertex spacing to a few millimetres either way
  # (the heatmap has one candidate per vertex).
  mesh.merge_vertices()
  mesh.update_faces(mesh.nondegenerate_faces())
  mesh.update_faces(mesh.unique_faces())
  mesh.remove_unreferenced_vertices()
  trimesh.repair.fix_normals(mesh)
  if len(mesh.faces) > max_faces:
    mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
  elif len(mesh.vertices) < 3000:
    verts, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=0.005)
    mesh = trimesh.Trimesh(verts, faces, process=False)
    mesh.merge_vertices()
    if len(mesh.faces) > max_faces:
      mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
  trimesh.repair.fix_normals(mesh)
  out = OUT_DIR / name
  (out / "collision").mkdir(parents=True, exist_ok=True)
  for old in (out / "collision").glob("*.obj"):
    old.unlink()
  mesh.export(out / "mesh.obj")
  coacd.set_log_level("error")
  parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.05, max_convex_hull=max_hulls)
  for i, (verts, faces) in enumerate(parts):
    trimesh.Trimesh(verts, faces).export(out / "collision" / f"{i:02d}.obj")
  com = mesh.center_mass if mesh.is_watertight else mesh.convex_hull.center_mass
  meta = {
    "source": f"mesh_new/{name}/{name}.obj",
    "mass": mass,
    "mass_measured": False,
    "com": np.asarray(com).tolist(),
    "bbox_min": mesh.bounds[0].tolist(),
    "bbox_max": mesh.bounds[1].tolist(),
    "watertight": bool(mesh.is_watertight),
    "n_vertices": int(len(mesh.vertices)),
    "n_hulls": len(parts),
  }
  (out / "meta.json").write_text(json.dumps(meta, indent=2))
  return load(name)


def load(name: str):
  import os

  old = os.environ.get("TPG_OBJECT_SET")
  os.environ["TPG_OBJECT_SET"] = "lab"
  try:
    return ycb.load(name)
  finally:
    if old is None:
      del os.environ["TPG_OBJECT_SET"]
    else:
      os.environ["TPG_OBJECT_SET"] = old


def main() -> None:
  from tpg.heatmap.affordance import compute_heatmap

  parser = argparse.ArgumentParser()
  parser.add_argument("names", nargs="*")
  parser.add_argument("--mass", type=float, default=DEFAULT_MASS)
  args = parser.parse_args()
  for name in args.names or available_raw():
    try:
      asset = process(name, mass=args.mass)
      hm = compute_heatmap(asset.mesh(), asset.com)
      hm.save(asset.dir / "heatmap.npz")
      s, ok = hm.score, hm.score >= 0.2
      size = (1e3 * (asset.bbox_max - asset.bbox_min)).round(0)
      print(
        f"{name:18s} size {size} mm  vertices {len(s):5d}  admissible {int(ok.sum()):5d}  "
        f"max score {s.max():.2f}  width p10/p50 {1e3 * np.percentile(hm.width[ok], 10) if ok.any() else 0:.0f}/"
        f"{1e3 * np.median(hm.width[ok]) if ok.any() else 0:.0f} mm",
        flush=True,
      )
    except Exception as exc:  # noqa: BLE001  (report and continue with the other objects)
      print(f"{name:18s} FAILED: {exc}", flush=True)


if __name__ == "__main__":
  main()
