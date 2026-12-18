"""Reach retry boundaries, without a robot, controller model or simulator."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tpg.deploy import pipeline
from tpg.deploy.pipeline import Abort, Pipeline, RunConfig, SafetyStop


def make_pipe(recover, lever):
  pipe = Pipeline.__new__(Pipeline)
  pipe.cfg = RunConfig(recover=recover, grasp_attempts=2, place=False, reach_timeout=.03)
  pipe._lever, pipe._lever_failed = lever, False
  pipe.log = Mock()
  pipe.confirm = None
  pipe.dt, pipe.n_arm = .01, 1
  pipe.kin = SimpleNamespace(arm_joints=["arm"], robot="test")
  pipe.b = Mock()
  pipe.b.read.return_value = np.zeros(1), np.zeros(20), np.zeros(20)
  pipe.b.tracked_pose.return_value = np.eye(4), 0.
  pipe.b.fault.return_value = None
  pipe.safety = Mock()
  pipe.asset, pipe._select_default = None, None
  pipe.q_idle = np.zeros(8)
  pipe.reach = Mock(anchor_object=None)
  pipe._grasp = Mock(return_value=True)
  return pipe


@pytest.mark.parametrize(("recover", "lever"), [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("cause", ["backend", "safety", "malformed", "cancel", "interrupt", "unknown"])
def test_abort_never_restarts_reach(monkeypatch, recover, lever, cause):
  pipe = make_pipe(recover, lever)
  monkeypatch.setattr(pipeline, "choose_reach_direction", lambda *a, **kw: "top")

  def stop():
    if cause == "backend":
      pipe.b.fault.return_value = "fault"
    elif cause == "safety":
      pipe.safety.filter.side_effect = SafetyStop("unsafe")
    elif cause == "malformed":
      pipe.reach.step.return_value = np.zeros(12), None
      return pipe._reach_loop(None)
    elif cause == "cancel":
      raise Abort("reach cancelled by supervisor")
    elif cause == "interrupt":
      raise KeyboardInterrupt
    else:
      # Only the explicit subtype is recoverable, regardless of message text.
      raise Abort("reach timed out")
    pipe._send("reach", np.zeros(1), np.zeros(20))

  pipe._reach = Mock(side_effect=stop)
  result = pipe.run()
  assert result["outcome"] == "aborted" and result["reason"]
  assert "recoveries" not in result and not pipe._lever_failed
  pipe._reach.assert_called_once()
  pipe.b.command.assert_not_called()
  pipe._grasp.assert_not_called()


@pytest.mark.parametrize(("recover", "lever"), [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize("cause", ["selection", "no_target", "timeout", "convergence"])
def test_only_normal_reach_misses_are_retryable(monkeypatch, recover, lever, cause):
  pipe = make_pipe(recover, lever)
  monkeypatch.setattr(pipeline, "choose_reach_direction", lambda *a, **kw: None if cause == "selection" else "top")
  target = SimpleNamespace(points=np.zeros((3, 3)), width=.04, score=1)
  state = SimpleNamespace(target=None if cause == "no_target" else target, converged=False, handoff=False,
                          tip_error=np.full(3, .025), reselect=cause == "convergence")
  pipe.reach.step.return_value = np.zeros(13), state
  pipe._tx = Mock(return_value=(np.zeros(1), np.zeros(20)))

  def reach():
    if pipe._reach.call_count == 1:
      try:
        return pipe._reach_loop(None)
      finally:
        pipe._lever = lever  # mimic a selected lever grasp for the fallback branch
    return target

  pipe._reach = Mock(side_effect=reach)
  result = pipe.run()
  assert result["outcome"] == ("lifted" if recover or lever else "aborted")
  assert pipe._reach.call_count == (2 if recover or lever else 1)
  assert result.get("recoveries", 0) == int(recover)
  assert pipe._lever_failed == lever
