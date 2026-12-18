"""Offline grasp-affordance heatmap (Sec. II-A, eq. 1) and anchor steering (Sec. II-B, eq. 2-3).

Every mesh vertex is a candidate thumb contact. Its opposing contact is the farthest hit of an
inward ray, and two wrap contacts (index, middle) are placed around it along the local long
axis of the surface. The candidate score is

  S_i = S_w * S_t * mean(S_k1, S_k2) * S_coh * S_COM * S_sep.

``S_COM`` is the only spatial term; steering replaces it with a Gaussian around an anchor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class HeatmapParams:
  mu: float = 0.8  # fingertip-object friction; friction-cone half-angle is arctan(mu)
  width_min: float = 0.015  # feasible thumb-to-wrap-centroid aperture [m]
  width_max: float = 0.095
  width_sigma: float = 0.008
  wrap_offset: float = 0.015  # each wrap contact is placed this far from the opposing contact
  sep_min: float = 0.020  # wrap contacts closer than this cannot be engaged independently
  sep_sigma: float = 0.008
  sigma_com: float = 0.030  # sigma_a of eq. 3 (also the default centre-of-mass term)
  curvature_neighbors: int = 40
  ray_eps: float = 1e-4

  @property
  def cone(self) -> float:
    return float(np.arctan(self.mu))


@dataclass
class Heatmap:
  """Per-vertex candidates in the object frame. Arrays have length V (number of vertices)."""

  thumb: np.ndarray  # (V,3) thumb contact p_t
  thumb_normal: np.ndarray  # (V,3) outward normal n_t
  wrap: np.ndarray  # (V,2,3) wrap contacts
  wrap_normal: np.ndarray  # (V,2,3)
  centroid: np.ndarray  # (V,3) wrap centroid c
  axis: np.ndarray  # (V,3) grasp axis g = (c - p_t) / w
  width: np.ndarray  # (V,)
  base: np.ndarray  # (V,) product of all terms except S_COM
  com_term: np.ndarray  # (V,) S_COM
  terms: dict[str, np.ndarray]
  com: np.ndarray  # (3,)
  params: HeatmapParams

  @property
  def score(self) -> np.ndarray:
    """Default heatmap (anchor at the centre of mass)."""
    return self.base * self.com_term

  def steered(self, anchor: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """Eq. 3: re-centre the spatial preference on ``anchor`` (object frame)."""
    sigma = self.params.sigma_com if sigma is None else sigma
    return self.base * np.exp(-((axis_distance(anchor, self.thumb, self.axis) / sigma) ** 2))

  def save(self, path: Path) -> None:
    np.savez_compressed(
      path,
      thumb=self.thumb,
      thumb_normal=self.thumb_normal,
      wrap=self.wrap,
      wrap_normal=self.wrap_normal,
      centroid=self.centroid,
      axis=self.axis,
      width=self.width,
      base=self.base,
      com_term=self.com_term,
      com=self.com,
      term_names=np.array(list(self.terms)),
      term_values=np.stack(list(self.terms.values())),
      param_names=np.array(list(asdict(self.params))),
      param_values=np.array(list(asdict(self.params).values()), dtype=float),
    )

  @staticmethod
  def load(path: Path) -> Heatmap:
    d = np.load(path)
    kwargs = dict(zip(d["param_names"].tolist(), d["param_values"].tolist(), strict=True))
    kwargs["curvature_neighbors"] = int(kwargs["curvature_neighbors"])
    return Heatmap(
      thumb=d["thumb"],
      thumb_normal=d["thumb_normal"],
      wrap=d["wrap"],
      wrap_normal=d["wrap_normal"],
      centroid=d["centroid"],
      axis=d["axis"],
      width=d["width"],
      base=d["base"],
      com_term=d["com_term"],
      terms=dict(zip(d["term_names"].tolist(), d["term_values"], strict=True)),
      com=d["com"],
      params=HeatmapParams(**kwargs),
    )


def axis_distance(point: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> np.ndarray:
  """Eq. 2: perpendicular distance from ``point`` to the lines ``origin + t * axis``."""
  r = np.asarray(point) - origin
  return np.linalg.norm(r - np.sum(r * axis, axis=-1, keepdims=True) * axis, axis=-1)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  return np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0))


def _gauss(x: np.ndarray, sigma: float) -> np.ndarray:
  return np.exp(-((x / sigma) ** 2))


def _tangent_basis(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  ref = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
  e1 = np.cross(normals, ref)
  e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
  return e1, np.cross(normals, e1)


def long_axis_field(vertices: np.ndarray, normals: np.ndarray, k: int = 40) -> np.ndarray:
  """Per-vertex unit tangent along which the surface normal changes least.

  A 2x2 shape operator is fitted to the normals of the k nearest vertices; its eigenvector of
  smallest absolute curvature is the long axis (the axis of a cylinder). Where the patch is flat
  or umbilic (box faces, spheres) curvature gives no preference, so the direction of largest
  extent of the neighbourhood is used instead (the long side of a box face).
  """
  tree = cKDTree(vertices)
  _, idx = tree.query(vertices, k=k)
  e1, e2 = _tangent_basis(normals)
  d = vertices[idx] - vertices[:, None]
  dn = normals[idx] - normals[:, None]
  x = np.stack([np.sum(d * e1[:, None], -1), np.sum(d * e2[:, None], -1)], -1)  # (V,k,2)
  y = np.stack([np.sum(dn * e1[:, None], -1), np.sum(dn * e2[:, None], -1)], -1)
  xtx = np.einsum("vki,vkj->vij", x, x) + 1e-12 * np.eye(2)
  shape = np.linalg.solve(xtx, np.einsum("vki,vkj->vij", x, y))  # dn ~= x @ shape
  shape = 0.5 * (shape + shape.transpose(0, 2, 1))
  curv, vec = np.linalg.eigh(shape)
  order = np.argsort(np.abs(curv), axis=1)
  rows = np.arange(len(vertices))
  low, high = np.abs(curv[rows, order[:, 0]]), np.abs(curv[rows, order[:, 1]])
  v_curv = vec[rows, :, order[:, 0]]

  # Fallback: largest-extent direction of a wider neighbourhood.
  _, wide = tree.query(vertices, k=min(4 * k, len(vertices)))
  dw = vertices[wide] - vertices[wide].mean(axis=1, keepdims=True)
  xw = np.stack([np.sum(dw * e1[:, None], -1), np.sum(dw * e2[:, None], -1)], -1)
  _, vec_w = np.linalg.eigh(np.einsum("vki,vkj->vij", xw, xw))
  v_ext = vec_w[:, :, 1]

  anisotropic = (high > 5.0) & (low < 0.5 * high)  # curvatures in 1/m
  v = np.where(anisotropic[:, None], v_curv, v_ext)
  t = v[:, :1] * e1 + v[:, 1:] * e2
  t /= np.linalg.norm(t, axis=1, keepdims=True)

  # Scanned normals are noisy. The field is an axis (sign-free), so smooth it by averaging the
  # outer products over the wide neighbourhood and re-projecting onto the tangent plane.
  for _ in range(2):
    m = np.einsum("vki,vkj->vij", t[wide], t[wide])
    c = np.stack([np.einsum("vi,vij->vj", e, m) for e in (e1, e2)], axis=1)  # (V,2,3)
    m2 = np.stack([np.einsum("vaj,vj->va", c, e) for e in (e1, e2)], axis=2)  # (V,2,2)
    v = np.linalg.eigh(m2)[1][:, :, 1]
    t = v[:, :1] * e1 + v[:, 1:] * e2
    t /= np.linalg.norm(t, axis=1, keepdims=True)
  # Degenerate neighbourhoods (duplicate or zero-normal vertices) fall back to any tangent.
  bad = ~np.isfinite(t).all(axis=1)
  t[bad] = e1[bad]
  return t


def _farthest_inward_hit(mesh: trimesh.Trimesh, origins, directions, eps) -> tuple[np.ndarray, np.ndarray]:
  """Farthest intersection of each inward ray with the mesh. Returns (points, valid)."""
  # Trimesh's CPU fallback materialises all candidate triangle / ray pairs.
  # Limit temporary storage when the Isaac environment has no Embree.
  if len(origins) > 256 and not trimesh.ray.has_embree:
    parts = [_farthest_inward_hit(mesh, origins[i:i+256], directions[i:i+256], eps)
             for i in range(0, len(origins), 256)]
    return np.concatenate([x for x, _ in parts]), np.concatenate([v for _, v in parts])
  locs, ray_idx, _ = mesh.ray.intersects_location(
    origins + eps * directions, directions, multiple_hits=True
  )
  dist = np.einsum("ij,ij->i", locs - origins[ray_idx], directions[ray_idx])
  far = np.full(len(origins), -np.inf)
  np.maximum.at(far, ray_idx, dist)
  valid = np.isfinite(far) & (far > 10 * eps)
  points = origins + np.where(valid, far, 0.0)[:, None] * directions
  return points, valid


def compute_heatmap(
  mesh: trimesh.Trimesh, com: np.ndarray, params: HeatmapParams | None = None,
  *, samples: tuple[np.ndarray, np.ndarray] | None = None,
) -> Heatmap:
  """Score vertices or supplied (surface points, outward normals). Rays always hit the original triangles."""
  p = params or HeatmapParams()
  points, directions = (mesh.vertices, mesh.vertex_normals) if samples is None else samples
  verts = np.asarray(points, dtype=float)
  normals = np.array(directions, dtype=float)
  if verts.ndim != 2 or verts.shape[1] != 3 or normals.shape != verts.shape or len(verts) < p.curvature_neighbors:
    raise ValueError("need matching 3D points and normals for at least curvature_neighbors surface samples")
  degenerate = ~np.isfinite(normals).all(axis=1) | (np.linalg.norm(normals, axis=1) < 0.5)
  normals[degenerate] = (0.0, 0.0, 1.0)  # scored 0 below
  tree = cKDTree(verts)
  long_axis = long_axis_field(verts, normals, p.curvature_neighbors)

  # 1-2: thumb contact and opposing contact.
  opposing, valid = _farthest_inward_hit(mesh, verts, -normals, p.ray_eps)
  _, opp_idx = tree.query(opposing)

  # 3: wrap contacts on either side of the opposing contact along its long axis, projected
  # onto the surface (nearest vertex; the 16k meshes have ~2 mm spacing).
  t = long_axis[opp_idx]
  wrap_idx = np.stack(
    [tree.query(opposing + s * p.wrap_offset * t)[1] for s in (+1.0, -1.0)], axis=1
  )
  wrap, wrap_n = verts[wrap_idx], normals[wrap_idx]
  centroid = wrap.mean(axis=1)
  delta = centroid - verts
  width = np.linalg.norm(delta, axis=1)
  axis = delta / np.maximum(width, 1e-9)[:, None]

  # 4: score terms.
  below = np.clip(p.width_min - width, 0, None)
  above = np.clip(width - p.width_max, 0, None)
  s_w = _gauss(below + above, p.width_sigma)
  s_t = _gauss(_angle(axis, -normals), p.cone)  # thumb pushes along +g, inward normal is -n_t
  s_k = np.stack([_gauss(_angle(-axis, -wrap_n[:, k]), p.cone) for k in range(2)], axis=1)
  # Two contacts that are each inside the friction cone can differ by up to twice its angle.
  s_coh = _gauss(_angle(wrap_n[:, 0], wrap_n[:, 1]), 2.0 * p.cone)
  sep = np.linalg.norm(wrap[:, 0] - wrap[:, 1], axis=1)
  s_sep = _gauss(np.clip(p.sep_min - sep, 0, None), p.sep_sigma)
  # 5: centre-of-mass torque term.
  s_com = _gauss(axis_distance(com, verts, axis), p.sigma_com)

  base = s_w * s_t * s_k.mean(axis=1) * s_coh * s_sep * (valid & ~degenerate)
  base = np.nan_to_num(base)
  return Heatmap(
    thumb=verts,
    thumb_normal=normals,
    wrap=wrap,
    wrap_normal=wrap_n,
    centroid=centroid,
    axis=axis,
    width=width,
    base=base,
    com_term=s_com,
    terms={"S_w": s_w, "S_t": s_t, "S_k": s_k.mean(axis=1), "S_coh": s_coh, "S_sep": s_sep},
    com=np.asarray(com, dtype=float),
    params=p,
  )
