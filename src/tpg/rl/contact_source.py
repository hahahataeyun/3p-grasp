"""Measurable contact flags for training (TPG_CONTACT_SRC=effort), as the robot pipeline forms them.

The default v2 task gives the actor, the finger closing field and the stage machine the true finger-target contacts
(delayed and flipped). On the robot those come from ``tpg.deploy.contact.EffortContactDetector`` instead: any load on
a stopped finger counts, a neighbour, a rail or the table included (RB13 R1/R2, outputs/general/STATUS.md
2026-12-17 18:30). This module ports that detector to batched torch, and the optional target-proximity gate of
``Pipeline`` (``RunConfig.target_gate_m``): a flag counts for the target only while the finger's two distal links lie
within ``gate`` of the target surface at the *tracked* pose. Rewards and evaluation keep the true contacts.

* ``EffortDetector``: largest flexion-joint |effort| share above ``effort_threshold`` while the finger's flexion joints
  move slower than ``speed_threshold``, for ``ticks`` consecutive control steps; latched until reset.
* ``DistanceGrids``: per object an unsigned distance field to its mesh surface on a regular grid in the object frame
  (trilinear lookup; points outside the grid read ``margin``).
* ``finger_points``: covering-sphere samples of each finger's link3/link4 collision geoms (body frame, inset by their
  radius), as the reaching controller's collision model and the deployment gate use them.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

FLEXION = (0, 2, 3)  # joints 1, 3, 4 of a finger (joint 2 is abduction)
CACHE = Path(os.environ.get("TPG_DIST_CACHE") or Path(__file__).resolve().parents[3] / "assets" / "cache" / "target_distance")


class EffortDetector:
  """Batched ``EffortContactDetector`` for (n, 5) fingers."""

  def __init__(self, n: int, device, *, effort_threshold: float = 0.35, speed_threshold: float = 0.6, ticks: int = 3):
    self.effort_threshold, self.speed_threshold, self.ticks = effort_threshold, speed_threshold, ticks
    self.count = torch.zeros(n, 5, dtype=torch.long, device=device)
    self.contact = torch.zeros(n, 5, dtype=torch.bool, device=device)
    self.q_prev = torch.zeros(n, 5, 3, device=device)
    self.valid = torch.zeros(n, dtype=torch.bool, device=device)  # q_prev set (the first update reads speed 0)

  def reset(self, env_ids: torch.Tensor, q_hand20: torch.Tensor | None = None) -> None:
    self.count[env_ids] = 0
    self.contact[env_ids] = False
    if q_hand20 is None:
      self.valid[env_ids] = False
    else:
      self.q_prev[env_ids] = q_hand20.view(-1, 5, 4)[:, :, FLEXION]
      self.valid[env_ids] = True

  def update(self, q_hand20: torch.Tensor, effort5: torch.Tensor, dt: float) -> torch.Tensor:
    """``q_hand20`` (n,20) measured hand joints, ``effort5`` (n,5) per finger largest flexion |effort| share."""
    q = q_hand20.view(-1, 5, 4)[:, :, FLEXION]
    speed = (q - self.q_prev).abs().amax(dim=-1) / dt
    speed = torch.where(self.valid[:, None], speed, torch.zeros_like(speed))
    self.q_prev = q.clone()
    self.valid[:] = True
    hit = (effort5 > self.effort_threshold) & (speed < self.speed_threshold)
    self.count = torch.where(hit, self.count + 1, torch.zeros_like(self.count))
    self.contact |= self.count >= self.ticks
    return self.contact.clone()


def surface_samples(vertices: np.ndarray, faces: np.ndarray, cap: float = 0.003) -> np.ndarray:
  """Mesh vertices plus the vertices added by bisecting every edge longer than ``cap`` (``pipeline._target_surface``):
  any surface point then lies within cap / sqrt(3) of a sample."""
  vertices = np.asarray(vertices, float)
  tri = vertices[np.asarray(faces, int)]
  added = []
  while len(tri):
    edges = tri - tri[:, [1, 2, 0]]
    sq = np.einsum("ijk,ijk->ij", edges, edges)
    rows = np.flatnonzero(sq.max(axis=1) > cap**2)
    if not len(rows):
      break
    tri = tri[rows]
    k = sq[rows].argmax(axis=1)
    a = tri[np.arange(len(tri)), k]
    b = tri[np.arange(len(tri)), (k + 1) % 3]
    c = tri[np.arange(len(tri)), (k + 2) % 3]
    mid = 0.5 * (a + b)
    added.append(mid)
    tri = np.concatenate([np.stack([a, mid, c], 1), np.stack([mid, b, c], 1)])
  if added:
    vertices = np.concatenate([vertices, np.unique(np.concatenate(added), axis=0)])
  return vertices


def distance_grid(vertices, faces, *, margin: float = 0.02, max_cells: int = 96, min_h: float = 0.002):
  """Unsigned distance [m] to the surface on a grid covering the mesh bounds plus ``margin``.
  Returns (values (nx,ny,nz) float32, origin (3,), h). Cached on disk by mesh hash and parameters."""
  vertices, faces = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
  key = hashlib.sha1(vertices.tobytes() + faces.tobytes() + f"{margin},{max_cells},{min_h}".encode()).hexdigest()[:16]
  path = CACHE / f"{key}.npz"
  if path.exists():
    with np.load(path) as z:
      return z["values"], z["origin"], float(z["h"])
  from scipy.spatial import cKDTree

  lo, hi = vertices.min(0) - margin, vertices.max(0) + margin
  h = max(min_h, float((hi - lo).max()) / (max_cells - 1))
  dims = np.ceil((hi - lo) / h).astype(int) + 1
  axes = [lo[i] + h * np.arange(dims[i]) for i in range(3)]
  grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
  values = cKDTree(surface_samples(vertices, faces)).query(grid)[0].astype(np.float32).reshape(dims)
  CACHE.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".tmp.npz")
  np.savez(tmp, values=values, origin=lo, h=h)
  tmp.replace(path)
  return values, lo, h


class DistanceGrids:
  """Distance fields of several objects packed into one flat tensor; ``query(obj, p)`` with ``obj`` (n,) object
  indices and ``p`` (n, m, 3) points in each object's frame returns (n, m) distances, ``margin`` outside a grid."""

  def __init__(self, meshes: list[tuple[np.ndarray, np.ndarray]], device, margin: float = 0.02):
    flat, origin, h, dims, start = [], [], [], [], [0]
    for v, f in meshes:
      values, lo, step = distance_grid(v, f, margin=margin)
      flat.append(torch.tensor(values.ravel()))
      origin.append(lo)
      h.append(step)
      dims.append(values.shape)
      start.append(start[-1] + values.size)
    self.margin = margin
    self.values = torch.cat(flat).to(device)
    self.origin = torch.tensor(np.array(origin), dtype=torch.float, device=device)
    self.h = torch.tensor(h, dtype=torch.float, device=device)
    self.dims = torch.tensor(np.array(dims), dtype=torch.long, device=device)
    self.start = torch.tensor(start[:-1], dtype=torch.long, device=device)

  def query(self, obj: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    u = (p - self.origin[obj][:, None]) / self.h[obj][:, None, None]  # (n,m,3) grid coordinates
    dims = self.dims[obj][:, None]  # (n,1,3)
    inside = ((u >= 0) & (u <= (dims - 1).float())).all(-1)
    u = torch.minimum(u.clamp(min=0), (dims - 1).float())
    i0 = torch.minimum(u.floor().long(), dims - 2)
    w = u - i0.float()
    ny, nz = dims[..., 1], dims[..., 2]
    base = self.start[obj][:, None]
    out = torch.zeros(p.shape[:-1], device=p.device)
    for dx in (0, 1):
      for dy in (0, 1):
        for dz in (0, 1):
          idx = base + ((i0[..., 0] + dx) * ny + (i0[..., 1] + dy)) * nz + (i0[..., 2] + dz)
          wt = (w[..., 0] if dx else 1 - w[..., 0]) * (w[..., 1] if dy else 1 - w[..., 1]) * (w[..., 2] if dz else 1 - w[..., 2])
          out = out + wt * self.values[idx]
    return torch.where(inside, out, torch.full_like(out, self.margin))


def finger_points(max_per_link: int = 48) -> list[tuple[str, np.ndarray, float]]:
  """(body name, points (k,3) in the body frame, radius) for link3 and link4 of fingers 1..5, in that order. The
  points cover each collision geom's convex hull with spheres of ``radius``, inset by it (``ReachController``'s
  ``_geom_points``), thinned by farthest-point sampling to ``max_per_link``."""
  import logging

  import mujoco
  import trimesh

  from tpg.robot import xarm6_wuji as rw

  logging.getLogger("trimesh").setLevel(logging.ERROR)
  m = rw.compile_model()
  out = []
  for finger in rw.FINGERS:
    for link in (3, 4):
      geom = m.geom(f"right_finger{finger}_link{link}_col").id
      kind, size = m.geom_type[geom], m.geom_size[geom]
      if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        pts = np.zeros((5, 3))
        pts[:, 2] = np.linspace(-size[1], size[1], 5)
        radius = float(size[0])
      else:
        mesh = m.geom_dataid[geom]
        verts = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        hull = trimesh.Trimesh(np.array(verts, dtype=float), process=False).convex_hull
        radius = float(np.clip(0.2 * hull.extents.min(), 0.003, 0.012))
        count = int(np.clip(6.0 * hull.area / radius**2, 100, 4000))
        surf, faces = trimesh.sample.sample_surface_even(hull, count, radius=0.6 * radius, seed=0)
        pts = np.asarray(surf) - radius * hull.face_normals[faces]
      R = np.zeros(9)
      mujoco.mju_quat2Mat(R, m.geom_quat[geom])
      pts = pts @ R.reshape(3, 3).T + m.geom_pos[geom]
      if len(pts) > max_per_link:  # farthest-point thinning
        keep = [0]
        d = np.linalg.norm(pts - pts[0], axis=1)
        for _ in range(max_per_link - 1):
          keep.append(int(d.argmax()))
          d = np.minimum(d, np.linalg.norm(pts - pts[keep[-1]], axis=1))
        pts = pts[keep]
      out.append((m.body(m.geom_bodyid[geom]).name, pts, radius))
  return out
