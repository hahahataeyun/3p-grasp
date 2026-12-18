"""RB13 carry preload geometry, scheduling, and release without a simulator."""

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from tpg.deploy import normal_hold as nh
from tpg.deploy.move import Mover


@pytest.fixture
def mover(monkeypatch):
  monkeypatch.delenv("TPG_RB_PRELOAD_MM", raising=False)
  monkeypatch.setattr(nh, "hand_soft_limits", lambda: (-np.ones(20), np.ones(20)))
  mesh = trimesh.creation.box(extents=[.05, .1, .1])
  mv = Mover.__new__(Mover)
  mv.dt = .01
  mv.hold(None, np.zeros(13), np.zeros(20), np.ones(20), squeeze=0)
  mv.b = SimpleNamespace(read=lambda: (mv.qa, mv.qh, None), tracked_pose=lambda: (np.eye(4), 0), sent=[])
  mv.b.command = lambda a, h: mv.b.sent.append(h)
  points = np.array([[-.027, 0., 0.], [.027, .01, 0.], [.027, -.01, 0.]])
  r = SimpleNamespace(dof=np.arange(12), hand_points=[(i, p[None], .002) for i, p in enumerate(points)],
                      _world_points=lambda e: e)
  model = SimpleNamespace(nv=12, body=lambda name: SimpleNamespace(id=int(name[12]) - 1))
  d = SimpleNamespace(xmat=np.tile(np.eye(3).ravel(), (3, 1)), xpos=points.copy())

  def fk(qa, qh):
    d.xpos = points + qh[:12].reshape(3, 4)[:, :3] * .05

  def jac(m, d, J, rot, x, i):
    J[:, 4*i:4*i+3] = np.eye(3) * .05

  monkeypatch.setattr(nh.mujoco, "mj_jac", jac)
  mv.ctrl = SimpleNamespace(robot_spec=SimpleNamespace(mode="rb13"), m=model, r=r, d=d, _set=fk, boxes=[])
  mv.asset = SimpleNamespace(mesh=lambda: mesh)
  return mv


@pytest.mark.parametrize("unload", [0, .15])
def test_ramp_and_release(mover, unload):
  info = mover.normal_preload(mover.asset)
  assert info["applied"] and info["ramp_ticks"] == 30
  with pytest.raises(ValueError):
    mover.normal_preload(mover.asset)
  for _ in range(35):
    mover._tick()
  sent = np.array(mover.b.sent)
  assert (np.diff(sent[:30, 0]) > 0).all() and (sent[29:] == sent[29]).all()
  assert sent[29, 0] == -sent[29, 4] == -sent[29, 8] and not sent[:, 12:].any()
  np.testing.assert_allclose(info["measured_mm"], info["projected_mm"])
  assert 1.9 < min(info["projected_mm"]) <= 2
  mover.release(np.ones(20), measured_unload_s=unload)
  np.testing.assert_allclose(mover.qh, .6)
  assert mover._preload is None


def test_bounds_and_open(mover, monkeypatch):
  monkeypatch.setenv("TPG_RB_PRELOAD_MM", "5")
  mover.qh[0] = .99
  info = mover.normal_preload(mover.asset)
  assert info["applied"]
  np.testing.assert_allclose(info["projected_mm"], .5)
  assert np.max(np.abs(info["delta_rad"])) <= .06
  mover._tick()
  mover.open_fully(np.zeros(20))
  assert mover._preload is None


@pytest.mark.parametrize("mode", ["same_side", "far", "stale", "other_robot", "missing", "zero"])
def test_fail_closed(mover, mode, monkeypatch):
  if mode == "zero":
    monkeypatch.setenv("TPG_RB_PRELOAD_MM", "0")
    mover.b.read = lambda: pytest.fail("read on zero")
  elif mode == "other_robot":
    mover.ctrl.robot_spec.mode = "other"
  elif mode == "stale":
    mover.b.tracked_pose = lambda: (np.eye(4), 1.)
  elif mode == "missing":
    mover.b.tracked_pose = lambda: (None, None)
  else:
    mover.ctrl.r.hand_points[0][1][0, 0] = .027 if mode == "same_side" else -.04
  assert not mover.normal_preload(mover.asset)["applied"]
  assert mover._preload is None and not mover.qh.any()


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "5.1"])
def test_bad_setting(mover, monkeypatch, value):
  monkeypatch.setenv("TPG_RB_PRELOAD_MM", value)
  with pytest.raises(ValueError, match="TPG_RB_PRELOAD_MM"):
    mover.normal_preload(mover.asset)
