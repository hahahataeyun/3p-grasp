"""Release commands and validation using a recording stub, without a simulator."""

from types import SimpleNamespace

import numpy as np
import pytest

from tpg.deploy.move import Mover


@pytest.fixture
def mv():
  mover = Mover.__new__(Mover)
  mover.dt = .01
  mover.qa = np.arange(13.) / 20
  mover.qh = np.linspace(.2, 1., 20)
  mover.holding, mover.effort_hold = True, object()
  backend = SimpleNamespace(measured=.8 * mover.qh, sent=[], reads=0, tracked_pose=lambda: (np.eye(4), 0))

  def read():
    assert not backend.sent
    backend.reads += 1
    return mover.qa, backend.measured, None

  def command(qa, qh):
    np.testing.assert_array_equal(qa, mover.qa)
    backend.sent.append(qh)
    backend.measured[:] = qh  # Reuse the feedback buffer like a live backend.

  backend.command, backend.read = command, read
  mover.b = backend
  r = SimpleNamespace(hand_points=[0], _world_points=lambda _: (None, np.ones((1, 3)), .01))
  mover.ctrl = SimpleNamespace(boxes=[], r=r, _set=lambda qa, qh: None)
  return mover


@pytest.mark.parametrize("kwargs", [{}, {"measured_unload_s": 0.}])
def test_legacy_release_exact_commands_without_feedback(mv, kwargs):
  start = mv.qh.copy()
  opened = -start
  mv.release(opened, **kwargs)
  assert mv.b.reads == 0 and len(mv.b.sent) == 100
  for i, qh in enumerate(mv.b.sent, 1):
    s = .5 * (1 - np.cos(np.pi * i / 100))
    np.testing.assert_array_equal(qh, start + s * .6 * (opened - start))


@pytest.mark.parametrize("seconds,split", [(.15, 15), (.001, 1), (.999, 99)])
def test_release_unloads_once_then_reaches_original_target(mv, seconds, split):
  start = mv.qh.copy()
  measured = mv.b.measured.copy()
  opened = -.1 * start
  final = start + .6 * (opened - start)
  pose = mv.release(opened, measured_unload_s=seconds)
  assert mv.b.reads == 1 and len(mv.b.sent) == 100
  np.testing.assert_array_equal(mv.b.sent[split - 1], measured)
  np.testing.assert_array_equal(mv.qh, final)
  for prev, goal, segment in [(start, measured, mv.b.sent[:split]), (measured, final, mv.b.sent[split:])]:
    s = .5 * (1 - np.cos(np.pi * np.arange(1, len(segment) + 1) / len(segment)))
    np.testing.assert_allclose(segment, prev + s[:, None] * (goal - prev), atol=1e-15)
  np.testing.assert_array_equal(pose, np.eye(4))
  assert not mv.holding and mv.effort_hold is None and len(mv.ctrl.boxes) == 1


@pytest.mark.parametrize("kwargs", [dict(measured_unload_s=v) for v in (-.1, 1., 1.1, np.nan, np.inf)] + [
  dict(measured_unload_s=.15, seconds=np.inf), dict(measured_unload_s=.005, seconds=.01),
  dict(measured_unload_s=.15, fraction=np.nan)])
def test_bad_release_settings_preserve_hold(mv, kwargs):
  with pytest.raises(ValueError):
    mv.release(np.zeros(20), **kwargs)
  assert not mv.b.sent and mv.holding and mv.effort_hold is not None


@pytest.mark.parametrize("field", ["start", "measured", "open"])
@pytest.mark.parametrize("bad", [np.ones((1, 20)), np.ones(19), np.full(20, np.inf), np.full(20, np.nan)])
def test_bad_hand_vector_preserves_hold(mv, field, bad):
  if field == "start":
    mv.qh = bad
  elif field == "measured":
    mv.b.measured = bad
  with pytest.raises(ValueError):
    mv.release(bad if field == "open" else np.zeros(20), measured_unload_s=.15)
  assert not mv.b.sent and mv.holding and mv.effort_hold is not None
