"""U-trap carry regression (scripts/qp_trap.py): the fixed scene traps the legacy carry QP, and one waypoint within
10 cm of the stall point gets the same Mover around it. Kinematic, CPU only, a few seconds per move.

The local supervisor must reach the original goal in one move after worker prewarming.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
qp_trap = pytest.importorskip("qp_trap")

pytestmark = pytest.mark.skipif(not (ROOT / "assets" / "objects" / "ycb" / "tomato_soup_can").exists(),
                                reason="YCB assets not prepared (uv run python -m tpg.objects.ycb)")

# Verified offset from the stall point (candidates.json of `qp_trap.py search`); within the 10 cm budget.
OFFSET = np.array([-0.03, 0.07, 0.0])


@pytest.fixture(autouse=True)
def _no_supervisor(monkeypatch):
  for k in qp_trap.SUPERVISOR_VARS:
    monkeypatch.delenv(k, raising=False)


def _stalled_world():
  world = qp_trap.build()
  res = world.mover.move(world.T_goal, timeout=world.fx.timeout, stall_time=world.fx.stall_time)
  return world, res


def test_start_configuration_matches_ik():
  q, e_pos, e_rot = qp_trap.start_q()
  assert e_pos < 1e-3 and e_rot < 1e-2
  assert np.allclose(q, qp_trap.FIX.q_start, atol=2e-3)


def test_scene_is_clear_at_start():
  world = qp_trap.build()
  ctrl, b = world.mover.ctrl, world.backend  # constraint clearance at the start: nothing inside a margin
  ctrl.attach(b.qa, b.qh, b.tracked_pose()[0])
  _, status = ctrl.step(b.qa, b.qh, world.T_goal)
  assert status.min_distance > 0.0, status


def test_legacy_controller_stalls_in_trap():
  world, res = _stalled_world()
  assert not res.reached and res.stalled
  assert res.pos_error > 0.20  # stuck in front of the bracket, the goal is ~0.31 m away
  assert res.closest.startswith(("robot vs trap_", "object vs trap_")) and abs(res.closest_mm) < 2.0
  assert not res.at_limit and not res.lost  # a geometric trap, not a joint limit


def test_bounded_waypoint_recovers():
  from tpg.deploy.move import pose

  world, res = _stalled_world()
  stall = world.backend.tracked_pose()[0][:3, 3].copy()
  assert np.linalg.norm(OFFSET) <= world.fx.waypoint_budget
  r1 = world.mover.move(pose(world.T_goal[:3, :3], stall + OFFSET), timeout=world.fx.timeout, stall_time=world.fx.stall_time)
  assert r1.reached
  r2 = world.mover.move(world.T_goal, timeout=world.fx.timeout, stall_time=world.fx.stall_time)
  assert r2.reached, r2.summary()
  assert np.linalg.norm(world.backend.tracked_pose()[0][:3, 3] - world.T_goal[:3, 3]) < 0.03


def test_naive_lift_does_not_recover():
  """Straight up 4 cm (what a goal-agnostic nudge would try) leaves the hand trapped: the fixture needs a real detour."""
  from tpg.deploy.move import pose

  world, _ = _stalled_world()
  stall = world.backend.tracked_pose()[0][:3, 3].copy()
  world.mover.move(pose(world.T_goal[:3, :3], stall + np.array([0.0, 0.0, 0.04])), timeout=4.0)
  r2 = world.mover.move(world.T_goal, timeout=world.fx.timeout, stall_time=world.fx.stall_time)
  assert not r2.reached and r2.stalled


def test_local_supervisor_recovers(tmp_path):
  """Pre-warm process workers outside the loop. Pace at 2x wall time for contended CI machines."""
  env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
  cmd = [sys.executable, str(ROOT / "scripts" / "qp_async_demo.py"), "--modes", "C",
         "--no-render", "--out", str(tmp_path), "--pace", "2"]
  p = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True, timeout=300)
  assert p.returncode == 0, p.stderr[-2000:]
  result = json.loads((tmp_path / "mode_C" / "result.json").read_text())
  assert result["process_rollouts"] > 0 and result["waypoint_ticks"] > 0, result
  assert "local" in result["accepted_sources"] and "resumed" in result["events"], result
  assert result["reached"] and result["error_mm"] < 30, result
  with np.load(tmp_path / "mode_C" / "trace.npz") as trace:
    assert np.allclose(trace["goal_in_force"][-1], trace["T_goal"][:3, 3])
