import mujoco
import numpy as np
import pytest

from tpg.reach.box_jacobian import normal_rows

FLOATING = """
<mujoco>
  <worldbody>
    <body name="base" pos="0.1 -0.2 0.3">
      <freejoint/>
      <geom type="box" size="0.1 0.05 0.02"/>
      <body name="l1" pos="0.2 0 0">
        <joint type="hinge" axis="0 0 1"/>
        <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
        <body name="l2" pos="0.2 0 0" quat="0.9 0.1 0.3 0.2">
          <joint type="slide" axis="1 0 0"/>
          <joint type="hinge" axis="0 1 0"/>
          <geom type="sphere" size="0.03"/>
          <body name="l3" pos="0 0.1 0.05">
            <joint type="ball"/>
            <geom type="sphere" size="0.02"/>
          </body>
        </body>
      </body>
    </body>
    <body name="other" pos="0 1 0">
      <joint type="hinge" axis="1 0 0"/>
      <geom type="sphere" size="0.02"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("dof", [None, [0, 1, 2, 3, 4, 5], [6, 8, 9, 10, 11], [2, 7, 5, 12, 0]])
def test_normal_rows_match_mj_jac(dof):
  """Batched rows against one ``mj_jac`` per point, including free-joint (floating base) and ball dofs, for
  any dof selector."""
  m = mujoco.MjModel.from_xml_string(FLOATING)
  d = mujoco.MjData(m)
  dof = np.arange(m.nv) if dof is None else np.asarray(dof)
  rng = np.random.default_rng(0)
  for _ in range(5):
    d.qpos[:] = rng.normal(size=m.nq)
    d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
    d.qpos[10:14] /= np.linalg.norm(d.qpos[10:14])
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    for body in range(1, m.nbody):
      pts = d.xpos[body] + rng.normal(scale=0.3, size=(40, 3))
      nrm = rng.normal(size=(40, 3))
      nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
      got = normal_rows(m, d, body, pts, nrm, dof)
      ref = np.zeros((len(pts), len(dof)))
      for i in range(len(pts)):
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, None, pts[i], body)
        ref[i] = nrm[i] @ jacp[:, dof]
      np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
  assert normal_rows(m, d, 1, np.zeros((0, 3)), np.zeros((0, 3)), dof).shape == (0, len(dof))


def _controller_with_boxes():
  from tpg.heatmap.affordance import Heatmap
  from tpg.objects import ycb
  from tpg.reach.controller import ReachController, ReachParams
  from tpg.sim import scene

  asset = ycb.load("tomato_soup_can")
  T = scene.resting_pose(asset, [0.42, 0.03], yaw=0.5)
  probe = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"))
  q = np.concatenate([scene.ARM_HOME, probe.q_hand_nominal[:12]])
  probe._set_state(q, T)
  rng = np.random.default_rng(1)
  boxes = []
  # Boxes around the hand and wrist (axis-aligned and rotated, with and without their own margins), plus far ones.
  for k, c in enumerate(rng.normal(scale=0.06, size=(40, 3)) + probe.tip_positions().mean(axis=0)):
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R *= np.sign(np.linalg.det(R))
    half = tuple(rng.uniform(0.005, 0.03, 3))
    rot = tuple(R.ravel()) if k % 2 else None
    boxes.append((tuple(c), half, rot, 0.004 if k % 3 == 0 else None) if k % 5 else (tuple(c), half))
  boxes += [((2.0, 0, k * 0.1), (0.01, 0.01, 0.01)) for k in range(5)]
  ctrl = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"), ReachParams(boxes=tuple(boxes)))
  ctrl._set_state(q, T)
  return ctrl, T


def _rows(ctrl, T, batched):
  ctrl._batch_box_rows = batched
  rows, dists, margins = ctrl._distance_rows(T)
  return (np.array(rows), list(dists), list(margins), list(ctrl.row_labels), list(ctrl._row_group),
          list(ctrl._row_key))


def assert_same_rows(a, b, atol=1e-12):
  rows_a, *rest_a = a
  rows_b, *rest_b = b
  for x, y in zip(rest_a, rest_b, strict=True):
    assert x == y  # distances, margins, labels, groups and keys: identical, in the same order
  assert rows_a.shape == rows_b.shape
  np.testing.assert_allclose(rows_a, rows_b, rtol=0, atol=atol)


@pytest.mark.parametrize("backend", ["fast", "bvh", "esdf"])
def test_batched_box_rows_match_per_row(backend):
  from tpg.objects import ycb

  if not (ycb.OUT_DIR / "tomato_soup_can" / "heatmap.npz").exists():
    pytest.skip("YCB assets not built")
  ctrl, T = _controller_with_boxes()
  ctrl.qp_backend = backend
  ref = _rows(ctrl, T, False)
  got = _rows(ctrl, T, True)
  assert sum(g >= 0 for g in ref[4]) > 20  # the case has box rows
  assert_same_rows(got, ref)
  assert_same_rows(_rows(ctrl, T, True), ref)  # again, with the cached labels


def test_legacy_backend_ignores_batching():
  from tpg.objects import ycb

  if not (ycb.OUT_DIR / "tomato_soup_can" / "heatmap.npz").exists():
    pytest.skip("YCB assets not built")
  ctrl, T = _controller_with_boxes()
  ctrl.qp_backend = "legacy"
  ref = _rows(ctrl, T, False)
  got = _rows(ctrl, T, True)
  assert sum(g >= 0 for g in ref[4]) > 20
  assert_same_rows(got, ref, atol=0.0)  # the legacy path is untouched: bit-identical
