"""Dependency-light renderer for previews on the robot PC (numpy + OpenCV only).

Offscreen OpenGL is not available to the deploy account there, so the scene is drawn as depth-
sorted point splats: points sampled on the robot's and the object's meshes, the table grid, and
the three-point interface. Good enough to see what a planned run does.
"""

from __future__ import annotations

import cv2
import mujoco
import numpy as np

from tpg.robot import xarm6_wuji as rw

FINGER_COLORS = ((50, 50, 235), (70, 200, 40), (255, 110, 60))  # BGR: thumb, index, middle


class Sketch:
  def __init__(self, model: mujoco.MjModel, object_points: np.ndarray, object_body: int, size=(720, 540),
               table_z: float = 0.0):
    self.m, self.w, self.h, self.table_z = model, size[0], size[1], table_z
    self.object_body = object_body
    rng = np.random.default_rng(0)
    self.parts = []  # (body id, local points, BGR colour, radius px)
    for g in range(model.ngeom):
      if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
        continue
      name, body = model.geom(g).name, int(model.geom_bodyid[g])
      if body == object_body or not (name.endswith("_visual") or name.endswith("_col")):
        continue
      mesh = model.geom_dataid[g]
      verts = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
      n = 260 if name.startswith("link") else 90
      pts = verts[rng.choice(len(verts), size=min(n, len(verts)), replace=False)]
      R = np.zeros(9)
      mujoco.mju_quat2Mat(R, model.geom_quat[g])
      pts = pts @ R.reshape(3, 3).T + model.geom_pos[g]
      hand = name.startswith("right_")
      self.parts.append((body, pts, (215, 170, 110) if hand else (190, 190, 190), 2 if hand else 3))
    obj = np.asarray(object_points)
    self.object_points = obj[rng.choice(len(obj), size=min(1400, len(obj)), replace=False)]
    self.set_camera((0.42, 0.0, 0.14), distance=0.95, azimuth=150.0, elevation=24.0)

  def set_camera(self, lookat, distance: float, azimuth: float, elevation: float) -> None:
    az, el = np.radians(azimuth), np.radians(elevation)
    eye = np.asarray(lookat) + distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = np.asarray(lookat) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    self.R = np.stack([right, np.cross(right, fwd), fwd])
    self.eye = eye
    self.f = 0.95 * self.w

  def _project(self, p: np.ndarray):
    c = (np.asarray(p) - self.eye) @ self.R.T
    z = np.maximum(c[:, 2], 1e-3)
    return np.stack([self.w / 2 + self.f * c[:, 0] / z, self.h / 2 - self.f * c[:, 1] / z], axis=1), c[:, 2]

  def render(self, data: mujoco.MjData, interface: np.ndarray | None, lines: list[str]) -> np.ndarray:
    img = np.full((self.h, self.w, 3), 34, np.uint8)
    # Table grid.
    for v in np.arange(-0.2, 0.91, 0.1):
      for a, b in (((v, -0.5, self.table_z), (v, 0.5, self.table_z)), ((-0.2, v - 0.4, self.table_z), (0.9, v - 0.4, self.table_z))):
        uv, depth = self._project(np.array([a, b]))
        if depth.min() > 0.05:
          cv2.line(img, tuple(int(x) for x in uv[0]), tuple(int(x) for x in uv[1]), (70, 70, 70), 1, cv2.LINE_AA)
    pts, cols, rads = [], [], []
    for body, local, colour, radius in self.parts:
      world = local @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
      pts.append(world)
      cols.append(np.tile(colour, (len(world), 1)))
      rads.append(np.full(len(world), radius))
    world = self.object_points @ data.xmat[self.object_body].reshape(3, 3).T + data.xpos[self.object_body]
    pts.append(world)
    cols.append(np.tile((60, 140, 240), (len(world), 1)))
    rads.append(np.full(len(world), 2))
    pts, cols, rads = np.vstack(pts), np.vstack(cols), np.concatenate(rads)
    uv, depth = self._project(pts)
    shade = np.clip(1.25 - 0.45 * (depth - depth.min()) / max(float(np.ptp(depth)), 1e-6), 0.5, 1.2)
    for i in np.argsort(-depth):
      if depth[i] > 0.05:
        colour = tuple(int(min(255, c * shade[i])) for c in cols[i])
        cv2.circle(img, (int(uv[i, 0]), int(uv[i, 1])), int(rads[i]), colour, -1, cv2.LINE_AA)
    if interface is not None:
      uv, _ = self._project(np.asarray(interface))
      tri = uv.astype(int)
      for a, b in ((0, 1), (1, 2), (2, 0)):
        cv2.line(img, tuple(tri[a]), tuple(tri[b]), (40, 220, 255), 2, cv2.LINE_AA)
      for p, colour in zip(tri, FINGER_COLORS, strict=True):
        cv2.circle(img, tuple(p), 6, colour, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(p), 6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (self.w, 8 + 22 * len(lines)), (0, 0, 0), -1)
    for i, line in enumerate(lines):
      cv2.putText(img, line, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def robot_only_model() -> mujoco.MjModel:
  return rw.compile_model()
