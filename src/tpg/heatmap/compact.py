"""Build a separate heatmap for small objects without any candidates at the selector threshold.

    python -m tpg.heatmap.compact pingpong --out /tmp/pingpong_11mm.npz

The Pipeline validates this map and applies the matching selector offset::

    cfg = RunConfig(compact_heatmap="/tmp/pingpong_11mm.npz")

The base score is an upper bound before anchor steering. Passing this check does
not guarantee sufficient ground clearance, reachability or a successful lift.
"""

import argparse
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.spatial import cKDTree

from tpg.heatmap.affordance import Heatmap, compute_heatmap
from tpg.objects import ycb
from tpg.select.three_point import SelectParams

MAX_EXTENT = 0.050  # metres, longest side of the mesh's object-frame bounding box
OFFSET = 0.011  # metres per wrap finger, 22 mm nominal spacing


def _read(path: Path) -> Heatmap:
  if path.suffix != ".npz":
    raise ValueError("compact_heatmap requires an .npz file")
  try:
    return Heatmap.load(path)
  except (BadZipFile, EOFError, KeyError, TypeError, ValueError, IndexError) as exc:
    raise ValueError(f"invalid heatmap archive {path}: {exc}") from exc


def _validate(hm, asset):
  vertices = np.asarray(asset.mesh().vertices)
  n = len(vertices)
  shapes = dict(thumb=(n, 3), thumb_normal=(n, 3), wrap=(n, 2, 3), wrap_normal=(n, 2, 3),
                centroid=(n, 3), axis=(n, 3), width=(n,), base=(n,), com_term=(n,), com=(3,))
  for name, shape in shapes.items():
    arr = getattr(hm, name)
    if arr.shape != shape or arr.dtype.kind != "f" or not np.isfinite(arr).all():
      raise ValueError(f"invalid heatmap array {name}")
  if not np.array_equal(hm.thumb, vertices) or not np.allclose(hm.com, asset.com, rtol=0, atol=1e-9):
    raise ValueError("heatmap does not match asset mesh vertices and centre of mass")
  if any(np.any((score < 0) | (score > 1)) for score in (hm.base, hm.com_term)):
    raise ValueError("heatmap scores must be in [0, 1]")


def _source(asset, selector):
  if not 0 < selector.min_score <= 1:
    raise ValueError("min_score must be in (0, 1]")
  mesh = asset.mesh()
  if not np.all(mesh.extents <= MAX_EXTENT):
    raise ValueError("mesh exceeds 50 mm along an object axis")
  source = _read(asset.dir / "heatmap.npz")
  _validate(source, asset)
  if source.base.size == 0:
    raise ValueError("source base scores must be finite and nonempty")
  if source.base.max() >= selector.min_score:
    raise ValueError("source already has candidates at min_score")
  if source.params.wrap_offset <= OFFSET:
    raise ValueError("source wrap offset must exceed 11 mm")
  return source


def load_compact(asset: ycb.ObjectAsset, path: Path, overrides: dict) -> Heatmap:
  """Validate a precomputed variant against its source without rerunning the offline ray casts."""
  selector = SelectParams(**overrides)
  if "wrap_offset" in overrides and selector.wrap_offset != OFFSET:
    raise ValueError("compact_heatmap requires SelectParams.wrap_offset=0.011")
  source = _source(asset, selector)
  hm = _read(path)
  _validate(hm, asset)
  if hm.params != replace(source.params, wrap_offset=OFFSET):
    raise ValueError("compact_heatmap must preserve all source parameters except wrap_offset=0.011")
  if not np.array_equal(hm.thumb_normal, source.thumb_normal):
    raise ValueError("compact_heatmap thumb normals differ from source")
  if not np.any(hm.base >= selector.min_score):
    raise ValueError("compact_heatmap has no candidates at min_score")
  # Match both position and normal, including meshes with duplicated vertices.
  surface = np.column_stack((hm.thumb, hm.thumb_normal))
  probes = np.concatenate((hm.wrap, hm.wrap_normal), axis=-1)
  if np.any(cKDTree(surface).query(probes)[0] > 1e-9):
    raise ValueError("compact_heatmap wrap contacts differ from source surface")
  delta = hm.wrap.mean(axis=1) - hm.thumb
  width = np.linalg.norm(delta, axis=1)
  axis = delta / np.maximum(width, 1e-9)[:, None]
  if not (np.allclose(hm.centroid, hm.wrap.mean(axis=1)) and np.allclose(hm.width, width)
          and np.allclose(hm.axis, axis)):
    raise ValueError("inconsistent compact_heatmap contact geometry")
  if set(hm.terms) != set(source.terms) or any(t.shape != hm.base.shape or t.dtype.kind != "f" or
                                               not np.isfinite(t).all() for t in hm.terms.values()):
    raise ValueError("invalid compact_heatmap terms")
  positive = hm.base > 0
  if not np.allclose(hm.base[positive], np.prod(list(hm.terms.values()), axis=0)[positive]):
    raise ValueError("inconsistent compact_heatmap base scores")
  return hm


def build_compact(asset: ycb.ObjectAsset, out: Path, selector: SelectParams | None = None) -> tuple[Heatmap, SelectParams]:
  """Recompute only the wrap spacing. Refuse ineligible objects, ineffective changes and existing paths."""
  if selector is None:
    selector = SelectParams()
  if out.suffix != ".npz":
    raise ValueError("output must be a new .npz file")
  if out.exists():
    raise FileExistsError(out)
  source = _source(asset, selector)
  mesh = asset.mesh()
  candidate = compute_heatmap(mesh, source.com, replace(source.params, wrap_offset=OFFSET))
  if not np.any(candidate.base >= selector.min_score):
    raise ValueError("11 mm wrap offset produced no candidates at min_score")
  # Exclusive creation also guards against an output created during the offline computation.
  with out.open("xb") as stream:
    candidate.save(stream)
  return candidate, replace(selector, wrap_offset=candidate.params.wrap_offset)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("object", help="processed asset name (TPG_OBJECT_SET=lab prefers lab scans)")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--min-score", type=float, default=SelectParams().min_score)
  args = parser.parse_args()
  try:
    hm, selector = build_compact(ycb.load(args.object), args.out, SelectParams(min_score=args.min_score))
  except (ValueError, OSError) as exc:
    parser.error(str(exc))
  count = np.count_nonzero(hm.base >= selector.min_score)
  print(f"{args.out}  base_max={hm.base.max():.6f}  eligible_base={count}/{len(hm.base)}")
  print(f"SelectParams(wrap_offset={selector.wrap_offset}, min_score={selector.min_score})")


if __name__ == "__main__":
  main()
