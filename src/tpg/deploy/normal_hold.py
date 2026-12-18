"""One-shot, measured-pose normal preload for the RB13 three-finger carry experiment."""

import os

import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from trimesh.triangles import closest_point

from tpg.robot.xarm6_wuji import hand_soft_limits


def _contact(points, radius, triangles, lower, upper):
  """Nearest distal collision sphere / mesh face pair, with a conservative broad phase."""
  pad = radius + .006
  ids = np.flatnonzero(((upper >= points.min(0) - pad) & (lower <= points.max(0) + pad)).all(1))
  if not len(ids):
    return None
  best = None
  for p in points:
    near = ids[((upper[ids] >= p - pad) & (lower[ids] <= p + pad)).all(1)]
    if len(near):
      surface = closest_point(triangles[near], np.broadcast_to(p, (len(near), 3)))
      dist = np.linalg.norm(surface - p, axis=1)
      k = dist.argmin()
      if dist[k] <= pad and (best is None or dist[k] - radius < best[0]):
        best = (dist[k] - radius, surface[k], near[k])
  return best


def _opposed(points, normals):
  across = points[1:] - points[0]
  lengths = np.linalg.norm(across, axis=1)
  return (np.all(lengths > .001) and np.all(normals[1:] @ normals[0] < -.3)
          and normals[1] @ normals[2] > .1 and np.all(across @ normals[0] > .3 * lengths)
          and np.all((across * normals[1:]).sum(1) < -.3 * lengths))


def _solve(jacs, inward, q, mm, limits):
  lo, hi = (a[:12] - q[:12] for a in limits)
  if np.any(lo > 1e-9) or np.any(hi < -1e-9):
    return None
  delta = np.zeros_like(q)
  projected = []
  for k, (J, u) in enumerate(zip(jacs, inward, strict=True)):
    s = slice(4 * k, 4 * k + 4)
    # Weight tangential displacement twice as heavily as normal displacement.
    A = np.vstack(((2 * np.eye(3) - np.outer(u, u)) @ J, .008 * np.eye(4)))
    bounds = (np.maximum(-.06, lo[s]), np.minimum(.06, hi[s]))
    fit = lsq_linear(A, np.r_[mm * .001 * u, np.zeros(4)], bounds=bounds, method="bvls")
    dx = J @ fit.x
    depth = dx @ u
    if not fit.success or depth <= 0 or np.linalg.norm(dx - depth * u) > .5 * depth:
      return None
    delta[s] = fit.x
    projected.append(depth)
  # Equalise to the least reachable finger, never amplify a bounded correction.
  delta[:12] *= np.repeat(min(projected) / np.array(projected), 4)
  return delta


class NormalHold:
  def __init__(self, mover, asset):
    mm = float(os.getenv("TPG_RB_PRELOAD_MM", "2"))
    if not 0 <= mm <= 5:
      raise ValueError("TPG_RB_PRELOAD_MM must be finite and in [0,5]")
    self.info = dict(mode="normal", requested_mm=mm, applied=False)
    self.base = mover.qh.copy()
    if not mm:
      self.info.update(reason="zero")
      return
    c = mover.ctrl
    if (getattr(c.robot_spec, "mode", None) != "rb13" or not mover.holding
        or mover.core is not None or mover.effort_hold is not None):
      self.info.update(reason="requires frozen RB13 grasp")
      return
    qa, qh, _ = mover.b.read()
    T, age = mover.b.tracked_pose()
    if (age is None or not np.isfinite(age) or not 0 <= age <= .1 or np.shape(T) != (4, 4)
        or not np.isfinite(T).all() or not np.isfinite(np.r_[qa, qh, self.base]).all()
        or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-4)):
      self.info.update(reason="invalid or stale measurement")
      return
    c._set(qa, qh)
    mesh = asset.mesh()
    tri = np.asarray(mesh.triangles)
    lower, upper = tri.min(1), tri.max(1)
    R, t = T[:3, :3], T[:3, 3]
    points, normals, gaps, jacs = [], [], [], []
    self.local = []
    for i in range(3):
      body = c.m.body(f"right_finger{i + 1}_link4").id
      hits = []
      for entry in c.r.hand_points:
        if entry[0] == body:
          _, pts, radius = c.r._world_points(entry)
          hit = _contact((pts - t) @ R, radius, tri, lower, upper)
          if hit is not None:
            hits.append(hit)
      if not hits:
        self.info.update(reason=f"finger {i + 1} not near surface")
        return
      gap, point, face = min(hits, key=lambda h: h[0])
      u = -mesh.face_normals[face]
      if (mesh.bounds.mean(0) - point) @ u <= 0:
        self.info.update(reason="uncertain inward normal")
        return
      x = R @ point + t
      points.append(x)
      normals.append(R @ u)
      gaps.append(float(1000 * gap))
      self.local.append((body, (x - c.d.xpos[body]) @ c.d.xmat[body].reshape(3, 3)))
      jac = np.zeros((3, c.m.nv))
      mujoco.mj_jac(c.m, c.d, jac, None, x, body)
      jacs.append(jac[:, c.r.dof[-12:][4*i:4*i+4]])
    self.points, self.normals, self.qa = np.array(points), np.array(normals), qa.copy()
    self.info.update(gap_mm=gaps, inward=self.normals.tolist())
    if not _opposed(self.points, self.normals):
      self.info.update(reason="not opposed")
      return
    delta = _solve(jacs, self.normals, self.base, mm, hand_soft_limits())
    if delta is None:
      self.info.update(reason="infeasible normal motion")
      return
    n = max(1, round(.3 / mover.dt))
    weights = .5 * (1 - np.cos(np.pi * np.arange(1, n+1) / n))
    self.commands = self.base + weights[:, None] * delta
    self.tick = 0
    self.info.update(applied=True, ramp_ticks=n, delta_rad=delta[:12].tolist(),
                     projected_mm=self.project(c, qh + delta))
    c._set(qa, qh)

  def project(self, c, hand):
    # Freeze arm FK to remove transport motion from the measured hand displacement.
    c._set(self.qa, hand)
    now = [c.d.xpos[b] + c.d.xmat[b].reshape(3, 3) @ p for b, p in self.local]
    return (1000 * ((now - self.points) * self.normals).sum(1)).tolist()

  def advance(self, mover):
    if self.tick < len(self.commands):
      mover.qh = self.commands[self.tick].copy()
      self.tick += 1
      self.info["ticks"] = self.tick
    elif self.tick == len(self.commands):
      self.info["measured_mm"] = self.project(mover.ctrl, mover.b.read()[1])
      self.tick += 1
