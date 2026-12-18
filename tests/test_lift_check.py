"""Object-based lift check (``tpg.deploy.lift_check``) and its use in the pipeline: a turn of the object must not
count as a lift (RB13 Isaac R1, 2026-12-17: origin +33-50 mm, centre +5-13 mm, lowest point on the pile)."""

import numpy as np
import pytest

from tpg.deploy.lift_check import LiftCheck


def _box(hx=0.04, hy=0.03, hz=0.05, origin=(0.0, 0.0, 0.0)):
  """Corner points of a box with its origin offset from the centre (as a scanned mesh's frame often is)."""
  c = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
  return c - np.asarray(origin)


def _pose(R=None, p=(0.0, 0.0, 0.0)):
  T = np.eye(4)
  T[:3, :3], T[:3, 3] = (np.eye(3) if R is None else R), p
  return T


def _rot_y(a):
  c, s = np.cos(a), np.sin(a)
  return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def test_clean_lift():
  chk = LiftCheck(_box(), com=np.zeros(3))
  T0 = _pose(p=(0.4, 0.0, 0.05))
  m = chk.measure(T0, _pose(p=(0.4, 0.0, 0.15)))
  assert m.centre == pytest.approx(0.10) and m.lowest == pytest.approx(0.10) and m.origin == pytest.approx(0.10)
  assert m.held(0.05) and not m.turn_inflated() and m.tilt == pytest.approx(0.0, abs=1e-6)


def test_turn_about_the_support_edge_is_not_a_lift():
  # Mesh origin at the box's top edge on the -x side (scanned meshes often have it off-centre); the box tips 59 deg
  # about its bottom edge on the +x side, so the -x side and the origin go up while the box stays on the support.
  o = np.array([-0.04, 0.0, 0.05])
  verts = _box(origin=o)
  chk = LiftCheck(verts, com=-o)
  T0 = _pose(p=(0.4, 0.0, 0.10))  # bottom face (object frame z = -0.10) on z = 0
  edge = T0[:3, :3] @ (np.array([0.04, 0.0, -0.05]) - o) + T0[:3, 3]
  R = _rot_y(np.radians(59.0))  # tips over the +x bottom edge: the -x side goes up
  T = _pose(R, edge + R @ (T0[:3, 3] - edge))
  m = chk.measure(T0, T)
  assert m.lowest == pytest.approx(0.0, abs=1e-9)  # still on the support
  assert m.origin > 2 * m.centre - 1e-9 and m.origin > 0.015  # the origin rises twice as much as the centre
  assert m.turn_inflated(margin=0.005) and not m.held(0.005)
  assert m.tilt == pytest.approx(59.0, abs=1e-6)


def test_slip_in_palm():
  chk = LiftCheck(_box(), com=np.zeros(3))
  T = _pose(p=(0.4, 0.0, 0.05))
  palm0 = (np.array([0.4, 0.0, 0.12]), np.eye(3))
  palm1 = (np.array([0.4, 0.0, 0.22]), np.eye(3))  # the palm rose 10 cm, the object stayed
  m = chk.measure(T, T, (T, *palm0), palm1)
  assert m.slip == pytest.approx(0.10) and m.palm_turn == pytest.approx(0.0, abs=1e-6)
  m = chk.measure(T, _pose(p=(0.4, 0.0, 0.15)), (T, *palm0), palm1)  # carried along
  assert m.slip == pytest.approx(0.0, abs=1e-9)


def test_up_axis_and_subsample():
  verts = np.random.default_rng(0).normal(size=(20000, 3)) * 0.03
  chk = LiftCheck(verts, com=np.zeros(3), up=(0.0, 0.0, 2.0), max_vertices=500)
  assert len(chk.vertices) == 500 and np.allclose(chk.up, (0, 0, 1))


def test_pipeline_measures_a_turn_as_not_lifted():
  """``Pipeline.lift_measure`` on a CPU MuJoCo scene: the tracked object turned on the table is not held."""
  pytest.importorskip("mujoco")
  from tpg.deploy.pipeline import Pipeline, RunConfig
  from tpg.deploy.policy import NumpyPolicy
  from tpg.deploy.sim_backend import SimWorld
  from tpg.objects import ycb
  from tpg.sim import scene

  policy_path = "deploy/policy/g1_base_s1_999.npz"
  try:
    asset = ycb.load("cracker_box")
    policy = NumpyPolicy(policy_path)
  except FileNotFoundError:
    pytest.skip("assets or policy missing")
  world = SimWorld(asset, seed=0)
  T0 = scene.resting_pose(asset, (0.45, 0.0), 0.3)
  world.set_state(scene.ARM_STARTS["fingers down"], scene.nominal_hand_pose(), T0)
  world.settle()
  pipe = Pipeline(world, asset, policy, RunConfig(place=False), log=lambda *_: None)
  T_start = world.object_pose()
  pipe._T_handoff = T_start.copy()
  m = pipe.lift_measure()
  assert abs(m.centre) < 1e-3 and abs(m.lowest) < 1e-3 and not m.held(0.05)
  # Lifted straight up by 8 cm (teleported): held.
  T_up = T_start.copy()
  T_up[2, 3] += 0.08
  world.set_state(scene.ARM_STARTS["fingers down"], scene.nominal_hand_pose(), T_up)
  m = pipe.lift_measure()
  assert m.centre == pytest.approx(0.08, abs=2e-3) and m.lowest == pytest.approx(0.08, abs=2e-3) and m.held(0.05)
