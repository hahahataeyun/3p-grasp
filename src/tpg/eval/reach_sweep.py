"""Reach-convergence sweep (Sec. III-A, Table I).

The reactive controller's commanded joint velocities are integrated without physics over
randomised object poses, which isolates reaching from contact dynamics. A reach converges when
every fingertip is within the tolerance of its pre-grasp target; the table reports the
fraction converged within each fine-adjustment budget.

  uv run python -m tpg.eval.reach_sweep --object tomato_soup_can --poses 200 --jobs 12
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

TOLS_MM = (10, 15, 20, 30, 50)
BUDGETS_S = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0)


def _run(args):
  name, seeds, max_time = args
  from tpg.heatmap.affordance import Heatmap
  from tpg.objects import ycb
  from tpg.reach.controller import ReachController, ReachParams
  from tpg.sim import scene

  asset = ycb.load(name)
  params = ReachParams(fine_budget=1e9)  # never time out; budgets are applied afterwards
  ctrl = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"), params)
  out = []
  for seed in seeds:
    rng = np.random.default_rng(seed)
    T = scene.resting_pose(asset, [rng.uniform(0.33, 0.50), rng.uniform(-0.12, 0.12)], rng.uniform(-np.pi, np.pi))
    q = np.concatenate([scene.ARM_HOME, ctrl.q_hand_nominal[:12]])
    q[0] = np.arctan2(T[1, 3], T[0, 3]) + rng.uniform(-0.3, 0.3)
    ctrl.reset()
    fine_time = 0.0
    # time (within the fine-adjustment phase) at which each tolerance was first met and held
    first = {tol: np.inf for tol in TOLS_MM}
    min_dist, final_err, no_target = np.inf, np.inf, False
    for _ in range(int(max_time / params.dt)):
      qdot, st = ctrl.step(q, T)
      if st.target is None:
        no_target = True
        break
      q = q + qdot * params.dt
      emax = float(st.tip_error.max())
      fine_time = fine_time + params.dt if emax < params.fine_start else 0.0
      min_dist = min(min_dist, st.min_distance)
      final_err = emax
      for tol in TOLS_MM:
        if emax * 1e3 <= tol and st.tip_speed < params.handoff_speed and not np.isfinite(first[tol]):
          first[tol] = fine_time
      if fine_time > BUDGETS_S[-1]:
        break
    out.append({"seed": int(seed), "first": first, "final_err": final_err, "min_dist": min_dist, "no_target": no_target})
  return out


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--object", default="tomato_soup_can")
  parser.add_argument("--poses", type=int, default=200)
  parser.add_argument("--jobs", type=int, default=8)
  parser.add_argument("--max-time", type=float, default=14.0)
  parser.add_argument("--out", type=Path, default=None)
  args = parser.parse_args()

  chunks = np.array_split(np.arange(args.poses), args.jobs)
  with mp.get_context("spawn").Pool(args.jobs) as pool:
    results = [r for part in pool.map(_run, [(args.object, c, args.max_time) for c in chunks]) for r in part]

  n = len(results)
  print(f"{args.object}: {n} poses; no admissible target in {sum(r['no_target'] for r in results)}")
  print("convergence rate (%) by tolerance (rows, mm) and fine-adjustment budget (columns, s)")
  print("tol   " + "".join(f"{b:>7.1f}" for b in BUDGETS_S))
  table = {}
  for tol in TOLS_MM:
    row = [100.0 * np.mean([r["first"][tol] <= b for r in results]) for b in BUDGETS_S]
    table[tol] = row
    print(f"{tol:<6d}" + "".join(f"{v:7.1f}" for v in row))
  final = np.array([r["final_err"] for r in results if np.isfinite(r["final_err"])]) * 1e3
  dmin = np.array([r["min_dist"] for r in results if np.isfinite(r["min_dist"])]) * 1e3
  print(f"final largest fingertip error: median {np.median(final):.1f} mm, 90th pct {np.percentile(final, 90):.1f} mm")
  print(f"closest approach to object/ground: min {dmin.min():.1f} mm, 5th pct {np.percentile(dmin, 5):.1f} mm")
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"object": args.object, "n": n, "table": table}, indent=2))


if __name__ == "__main__":
  main()
