"""Distance-row Jacobians of many points on one body from a single ``mj_jac`` call.

Every column of a point Jacobian is a rigid-body twist, so for points ``x`` fixed to one body
``v(x) = v(x0) + w x (x - x0)`` and the row of a distance constraint along ``n`` is
``n . Jp(x) = n . Jp(x0) + ((x - x0) x n) . Jr``. This holds for hinge, slide, ball and free-joint dofs alike.
"""

from __future__ import annotations

import mujoco
import numpy as np


def normal_rows(model: mujoco.MjModel, data: mujoco.MjData, body: int, points: np.ndarray, normals: np.ndarray,
                dof: np.ndarray) -> np.ndarray:
  """Rows ``normals[i] @ Jp(points[i])[:, dof]`` (h, len(dof)) for world ``points`` (h, 3) fixed to ``body``.
  Needs ``mj_kinematics`` and ``mj_comPos`` on ``data``, like ``mj_jac``."""
  points = np.asarray(points, float).reshape(-1, 3)
  normals = np.asarray(normals, float).reshape(-1, 3)
  if not len(points):
    return np.zeros((0, len(dof)))
  ref = points[0].copy()
  jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
  mujoco.mj_jac(model, data, jacp, jacr, ref, body)
  return normals @ jacp[:, dof] + np.cross(points - ref, normals) @ jacr[:, dof]
