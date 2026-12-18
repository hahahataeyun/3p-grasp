"""Test objects for the probing experiment: one rounded brick, several mass distributions.

Outside they are identical (120 x 45 x 40 mm, 100 g, same friction); the centre of mass sits
on the geometric centre or 25 mm to either side of it along the long (x) axis. The grasp
heatmap is computed once, for the geometric centre: the mass distribution is not known to
whoever chooses the grasp.

  uv run python -m tpg.objects.probe
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import trimesh

from tpg.objects import ycb

OUT_DIR = ycb.ROOT / "probe"
SIZE = np.array([0.120, 0.045, 0.040])  # x (long), y (grasp width), z (height) [m]
ROUND = 0.004
MASS = 0.100  # the plan asks for 250 g; this hand lifts a 250 g brick 0/12 times and a 100 g one 10/12
VARIANTS = {"brick_left": -0.025, "brick_centre": 0.0, "brick_right": 0.025}  # COM offset along x [m]
# Second set: a long bar. On the brick every grasp within its 120 mm held, so finding the centre
# of mass changed little; here the centre of mass lies up to 60 mm from the middle of a 240 mm
# bar, and three fingertips of about 5 N cannot keep it level far from it.
# (A first bar of 260 x 32 x 30 mm and 120 g was held 21 of 135 times, rarely even at its centre of
# mass: too hard everywhere to show anything. This one has the brick's cross-section and mass.)
BAR_SIZE = np.array([0.240, 0.045, 0.040])
BAR_MASS = 0.100
BAR_VARIANTS = {"bar_m60": -0.060, "bar_m30": -0.030, "bar_0": 0.0, "bar_p30": 0.030, "bar_p60": 0.060}


def brick_mesh(size: np.ndarray = SIZE, max_edge: float = 0.003) -> trimesh.Trimesh:
  """Box with rounded edges and corners (convex hull of spheres at the corners), remeshed so
  the surface has a vertex every few millimetres (one grasp candidate per vertex)."""
  half = np.asarray(size) / 2 - ROUND
  sphere = trimesh.creation.icosphere(subdivisions=2, radius=ROUND).vertices
  corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
  hull = trimesh.Trimesh(np.vstack([sphere + c for c in corners]), process=False).convex_hull
  verts, faces = trimesh.remesh.subdivide_to_size(hull.vertices, hull.faces, max_edge=max_edge)
  mesh = trimesh.Trimesh(verts, faces, process=False)
  mesh.merge_vertices()
  trimesh.repair.fix_normals(mesh)
  return mesh


def main() -> None:

  _build(brick_mesh(SIZE), MASS, VARIANTS)
  _build(brick_mesh(BAR_SIZE, max_edge=0.005), BAR_MASS, BAR_VARIANTS)  # 5 mm: a third of the candidates of 3 mm


def _build(mesh: trimesh.Trimesh, mass: float, variants: dict[str, float]) -> None:
  from tpg.heatmap.affordance import compute_heatmap

  heatmap = None
  for name, offset in variants.items():
    out = OUT_DIR / name
    shutil.rmtree(out, ignore_errors=True)
    (out / "collision").mkdir(parents=True)
    mesh.export(out / "mesh.obj")
    mesh.convex_hull.export(out / "collision" / "00.obj")
    meta = {
      "mass": mass,
      "com": [0.0, 0.0, 0.0],
      "physical_com": [offset, 0.0, 0.0],
      "bbox_min": mesh.bounds[0].tolist(),
      "bbox_max": mesh.bounds[1].tolist(),
      "n_vertices": int(len(mesh.vertices)),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if heatmap is None:
      heatmap = compute_heatmap(ycb.load(name).mesh(), np.zeros(3))
    heatmap.save(out / "heatmap.npz")
  s = heatmap.score
  ok = s >= 0.2
  print(f"{len(variants)} objects ({' '.join(variants)}), {len(s)} candidates, {int(ok.sum())} admissible, widths "
        f"{1e3 * np.percentile(heatmap.width[ok], [10, 50, 90]).round(3)} mm")


if __name__ == "__main__":
  main()
