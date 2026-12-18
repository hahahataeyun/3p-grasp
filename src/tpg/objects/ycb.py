"""YCB object set: download, clean meshes, convex decomposition, metadata.

Layout produced under ``assets/objects/ycb/<name>/``:
  mesh.obj            watertight surface used for heatmaps and rendering (metres, YCB frame)
  collision/NN.obj    CoACD convex parts used by the simulator
  meta.json           mass, centre of mass, bounding box

Run: ``uv run python -m tpg.objects.ycb [--only NAME ...]``
"""

from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[3] / "assets" / "objects"
RAW_DIR = ROOT / "ycb_raw"
OUT_DIR = ROOT / "ycb"
URL = "https://ycb-benchmarks.s3.amazonaws.com/data/google/{ycb_id}_google_16k.tgz"

# The 28 objects of Fig. 3 in the paper: short name -> (YCB id, mass in kg).
# Masses are the nominal values of the YCB object set (Calli et al.), typed from memory;
# treat them as approximate.
YCB_OBJECTS: dict[str, tuple[str, float]] = {
  "master_chef_can": ("002_master_chef_can", 0.414),
  "cracker_box": ("003_cracker_box", 0.411),
  "sugar_box": ("004_sugar_box", 0.514),
  "tomato_soup_can": ("005_tomato_soup_can", 0.349),
  "mustard_bottle": ("006_mustard_bottle", 0.603),
  "tuna_fish_can": ("007_tuna_fish_can", 0.171),
  "pudding_box": ("008_pudding_box", 0.187),
  "gelatin_box": ("009_gelatin_box", 0.097),
  "potted_meat_can": ("010_potted_meat_can", 0.370),
  "strawberry": ("012_strawberry", 0.018),
  "apple": ("013_apple", 0.068),
  "lemon": ("014_lemon", 0.029),
  "peach": ("015_peach", 0.033),
  "pear": ("016_pear", 0.049),
  "orange": ("017_orange", 0.047),
  "plum": ("018_plum", 0.025),
  "pitcher_base": ("019_pitcher_base", 0.178),
  "bleach_cleanser": ("021_bleach_cleanser", 1.131),
  "sponge": ("026_sponge", 0.0062),
  "power_drill": ("035_power_drill", 0.895),
  "wood_block": ("036_wood_block", 0.729),
  "phillips_screwdriver": ("043_phillips_screwdriver", 0.097),
  "hammer": ("048_hammer", 0.665),
  "mini_soccer_ball": ("053_mini_soccer_ball", 0.123),
  "baseball": ("055_baseball", 0.148),
  "foam_brick": ("061_foam_brick", 0.028),
  "toy_airplane": ("072-a_toy_airplane", 0.570),
  "rubiks_cube": ("077_rubiks_cube", 0.094),
}


@dataclass(frozen=True, eq=False)  # identity hash: fields hold arrays
class ObjectAsset:
  name: str
  dir: Path
  mass: float
  com: np.ndarray
  bbox_min: np.ndarray
  bbox_max: np.ndarray
  # True centre of mass when it differs from ``com`` (the centre the grasp heatmap assumes): an
  # object whose mass distribution cannot be seen from outside. None: mass follows the geometry.
  physical_com: np.ndarray | None = None

  @property
  def mesh_path(self) -> Path:
    return self.dir / "mesh.obj"

  @property
  def collision_paths(self) -> list[Path]:
    return sorted((self.dir / "collision").glob("*.obj"))

  @lru_cache(maxsize=None)  # noqa: B019 - assets are few and immutable
  def mesh(self) -> trimesh.Trimesh:
    return trimesh.load(self.mesh_path, process=False, force="mesh")


def available() -> list[str]:
  return sorted(p.parent.name for p in OUT_DIR.glob("*/meta.json"))


def load(name: str) -> ObjectAsset:
  """A processed object by name. Some names exist both as a YCB object and as a lab scan
  (apple, lemon, ...): the YCB one wins unless ``TPG_OBJECT_SET=lab`` (set on the robot PC)."""
  import os

  first, second = OUT_DIR / name, ROOT / "lab" / name
  if os.environ.get("TPG_OBJECT_SET") == "lab":
    first, second = second, first
  d = first if (first / "meta.json").exists() else second
  if (ROOT / "probe" / name / "meta.json").exists():
    d = ROOT / "probe" / name
  meta = json.loads((d / "meta.json").read_text())
  return ObjectAsset(
    name=name,
    dir=d,
    mass=meta["mass"],
    com=np.array(meta["com"]),
    bbox_min=np.array(meta["bbox_min"]),
    bbox_max=np.array(meta["bbox_max"]),
    physical_com=np.array(meta["physical_com"]) if meta.get("physical_com") is not None else None,
  )


def _download(ycb_id: str) -> Path:
  ply = RAW_DIR / ycb_id / "google_16k" / "nontextured.ply"
  if ply.exists():
    return ply
  RAW_DIR.mkdir(parents=True, exist_ok=True)
  tgz = RAW_DIR / f"{ycb_id}.tgz"
  urllib.request.urlretrieve(URL.format(ycb_id=ycb_id), tgz)
  with tarfile.open(tgz) as tar:
    tar.extractall(RAW_DIR, filter="data")
  tgz.unlink()
  return ply


def _clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
  mesh = mesh.copy()
  mesh.merge_vertices()
  mesh.update_faces(mesh.nondegenerate_faces())
  mesh.update_faces(mesh.unique_faces())
  mesh.remove_unreferenced_vertices()
  parts = mesh.split(only_watertight=False)
  if len(parts) > 1:  # keep the main shell; scans contain small floating fragments
    mesh = max(parts, key=lambda m: len(m.faces))
  trimesh.repair.fix_normals(mesh)
  if not mesh.is_watertight:
    trimesh.repair.fill_holes(mesh)
  return mesh


def process(name: str, *, coacd_threshold: float = 0.05, max_hulls: int = 16) -> ObjectAsset:
  import coacd

  ycb_id, mass = YCB_OBJECTS[name]
  mesh = _clean(trimesh.load(_download(ycb_id), process=False, force="mesh"))
  out = OUT_DIR / name
  (out / "collision").mkdir(parents=True, exist_ok=True)
  for old in (out / "collision").glob("*.obj"):
    old.unlink()
  mesh.export(out / "mesh.obj")

  coacd.set_log_level("error")
  parts = coacd.run_coacd(
    coacd.Mesh(mesh.vertices, mesh.faces), threshold=coacd_threshold, max_convex_hull=max_hulls
  )
  for i, (verts, faces) in enumerate(parts):
    trimesh.Trimesh(verts, faces).export(out / "collision" / f"{i:02d}.obj")

  com = mesh.center_mass if mesh.is_watertight else mesh.convex_hull.center_mass
  meta = {
    "ycb_id": ycb_id,
    "mass": mass,
    "com": np.asarray(com).tolist(),
    "bbox_min": mesh.bounds[0].tolist(),
    "bbox_max": mesh.bounds[1].tolist(),
    "watertight": bool(mesh.is_watertight),
    "n_vertices": int(len(mesh.vertices)),
    "n_hulls": len(parts),
  }
  (out / "meta.json").write_text(json.dumps(meta, indent=2))
  return load(name)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--only", nargs="*", default=None)
  args = parser.parse_args()
  for name in args.only or YCB_OBJECTS:
    asset = process(name)
    meta = json.loads((asset.dir / "meta.json").read_text())
    size = (asset.bbox_max - asset.bbox_min) * 1e3
    print(
      f"{name:22s} verts={meta['n_vertices']:6d} hulls={meta['n_hulls']:2d} "
      f"watertight={meta['watertight']!s:5s} size_mm={size.round(0).tolist()}"
    )


if __name__ == "__main__":
  main()
