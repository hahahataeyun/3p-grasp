"""Time the reach and carry QP controllers on recorded demo situations, and save their commands for comparison.

Runs ``scripts/reach_replay.py`` and ``scripts/carry_replay.py`` (kinematic replays of one five-carton attempt) with
``ReachController.step`` and ``CarryController.step`` wrapped: each call's wall time and returned joint velocity
are recorded. Only actual ``_solve`` calls contribute to the printed percentiles. Held commands
remain in *_q and *_t for stepwise comparison with older logs. Use bench_qp_fixed.py to compare
solvers on identical poses with a breakdown of wall time and constraint residuals.

  uv run python scripts/bench_qp.py OUT.npz [--compare BASE.npz]
"""

from __future__ import annotations

import argparse
import runpy
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "outputs/dexbench"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("out")
  ap.add_argument("--compare", default=None)
  ap.add_argument("--reach-seconds", type=float, default=8.0)
  args = ap.parse_args()

  from tpg.reach.carry import CarryController
  from tpg.reach.controller import ReachController

  log = {"reach": ([], []), "carry": ([], [])}
  solves = {key: [] for key in log}

  def wrap(cls, key):
    f = cls.step
    solve = cls._solve

    def timed_solve(self, *a, **k):
      start = time.perf_counter()
      result = solve(self, *a, **k)
      solves[key].append(time.perf_counter() - start)
      return result

    def timed(self, *a, **k):
      t0 = time.perf_counter()
      out = f(self, *a, **k)
      log[key][0].append(time.perf_counter() - t0)
      log[key][1].append(np.asarray(out[0], float).copy())
      return out

    cls._solve = timed_solve
    cls.step = timed

  wrap(ReachController, "reach")
  wrap(CarryController, "carry")
  four, one = DEMO / "demo_four", DEMO / "demo_one"
  sys.argv = ["reach_replay.py", str(four / "req_002.json"), "--resp", str(four / "resp_002.json"),
              "--trace", str(four / "trace_a02.npz"), "--seconds", str(args.reach_seconds), "--every", "100"]
  runpy.run_path(str(ROOT / "scripts/reach_replay.py"), run_name="__main__")
  sys.argv = ["carry_replay.py", str(one / "trace_a03.npz"), str(one / "resp_003.json")]
  runpy.run_path(str(ROOT / "scripts/carry_replay.py"), run_name="__main__")

  out = {}
  for key, (times, cmds) in log.items():
    t = np.asarray(solves[key])
    out[f"{key}_t"] = np.array(times)
    out[f"{key}_solve_t"] = t
    out[f"{key}_q"] = np.array(cmds)
    if len(t):
      p50, p95, p99, worst = np.percentile(1e3 * t, [50, 95, 99, 100])
      print(f"{key}: {len(t)} solves over {len(times)} ticks, "
            f"p50 {p50:.2f} p95 {p95:.2f} p99 {p99:.2f} max {worst:.2f} ms")
    else:
      print(f"{key}: no solves")
  np.savez(args.out, **out)
  if args.compare:
    base = np.load(args.compare)
    for key in ("reach", "carry"):
      a, b = out[f"{key}_q"], base[f"{key}_q"]
      n = min(len(a), len(b))
      if not n:
        print(f"{key}: no common ticks")
        continue
      diff = np.abs(a[:n] - b[:n]).max(axis=1)
      first = int(np.argmax(diff > 1e-6)) if np.any(diff > 1e-6) else None
      print(f"{key}: {n} common steps (this {len(a)}, base {len(b)}), max |dqdot| {diff.max():.2e}, "
            f"first step differing by > 1e-6: {first}")


if __name__ == "__main__":
  main()
