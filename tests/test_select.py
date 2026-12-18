import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from tpg.heatmap.affordance import compute_heatmap
from tpg.select.three_point import select_target

UP = np.array([0.0, 0.0, 1.0])


def _dense(mesh, edge=0.004):
  v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=edge)
  return trimesh.Trimesh(v, f, process=True)


@pytest.fixture(scope="module")
def can():
  mesh = _dense(trimesh.creation.cylinder(radius=0.033, height=0.10, sections=64))
  return compute_heatmap(mesh, np.zeros(3))


def _pose(yaw=0.0, xyz=(0.4, 0.0, 0.05)):
  T = np.eye(4)
  T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
  T[:3, 3] = xyz
  return T


def _select(can, T, tips, **kw):
  R = T[:3, :3]
  return select_target(
    can, can.score, T, tips, palm_finger_axis_world=-UP, reach_dir_object=R.T @ UP, ground_z=0.0, **kw
  )


def test_upright_can_top_down(can):
  T = _pose()
  tips = np.array([[0.40, -0.06, 0.12], [0.42, 0.06, 0.12], [0.38, 0.06, 0.12]])
  tgt = _select(can, T, tips)
  assert tgt is not None and tgt.score > 0.7
  # Thumb on the -y side (nearest the thumb tip), wrap contacts on +y, all on the can side.
  assert tgt.points[0, 1] < -0.02 and tgt.points[1:, 1].min() > 0.02
  assert abs(tgt.axis[2]) < 0.2
  # Index and middle sit side by side horizontally, 30 mm apart, and are not crossed.
  d = tgt.points[1] - tgt.points[2]
  assert abs(np.linalg.norm(d) - 0.03) < 1e-6 and abs(d[2]) < 0.01
  assert tgt.points[1, 0] > tgt.points[2, 0]
  assert tgt.points[:, 2].min() > 0.012


def test_follows_object_pose(can):
  tips = np.array([[0.40, -0.06, 0.12], [0.42, 0.06, 0.12], [0.38, 0.06, 0.12]])
  a = _select(can, _pose(), tips)
  shift = np.array([0.05, 0.02, 0.0])
  b = _select(can, _pose(xyz=np.array([0.4, 0.0, 0.05]) + shift), tips + shift)
  np.testing.assert_allclose(b.points, a.points + shift, atol=1e-9)


def test_ground_clearance_rejects_lying_can_underside(can):
  # Can lying on its side: axis along world x, resting on the table.
  T = np.eye(4)
  T[:3, :3] = Rotation.from_euler("y", np.pi / 2).as_matrix()
  T[:3, 3] = (0.4, 0.0, 0.033)
  tips = np.array([[0.40, -0.06, 0.10], [0.42, 0.06, 0.10], [0.38, 0.06, 0.10]])
  tgt = select_target(
    can, can.score, T, tips, palm_finger_axis_world=-UP, reach_dir_object=T[:3, :3].T @ UP, ground_z=0.0
  )
  assert tgt is not None
  assert tgt.points[:, 2].min() > 0.012
  assert abs(tgt.axis[2]) < 0.3  # pinched across the horizontal diameter, not top-bottom


def test_hysteresis_keeps_previous_choice(can):
  T = _pose()
  tips = np.array([[0.40, -0.06, 0.12], [0.42, 0.06, 0.12], [0.38, 0.06, 0.12]])
  first = _select(can, T, tips)
  again = _select(can, T, tips + 0.002, prev_index=first.index)
  assert again.index == first.index
