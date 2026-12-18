"""Summarize output of bench_qp_fixed. Usage: uv run python scripts/bench_qp_report.py outputs/overnight/bench"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CASES = ("r1", "r2", "reach", "carry", "tabletop", "shelf50", "shelf200", "shelf1000")


def audit_rows(oracle, command, recorded):
  """Independently recover each original gap, including the 50% penetration-recovery rule."""
  A, rhs, offsets = oracle["rows"], oracle["rhs"], oracle["offsets"]
  gap = -np.maximum(rhs, 2 * rhs)
  predicted = np.empty(len(command))
  for i, velocity in enumerate(command):
    j = i % (len(offsets) - 1)
    part = slice(offsets[j], offsets[j + 1])
    delta = np.einsum("ij,j->i", A[part], velocity)
    residual = np.max(rhs[part] - delta, initial=0.0) * 1000
    if abs(residual - recorded[i]) > 1e-8:
      raise ValueError(f"Independent legacy-row audit disagrees at solve {i}")
    predicted[i] = np.min(gap[part] + delta, initial=np.inf) * 1000
  return predicted


def extract(path, case, name, oracle):
  report = json.loads((path / name / f"{case}.json").read_text())
  baseline = json.loads((path / "legacy" / f"{case}.json").read_text())
  with np.load(path / name / f"{case}.npz") as archive:
    a = dict(archive)
  if report["digest"] != baseline["digest"] or report["n"] != baseline["n"]:
    raise ValueError(f"{case} inputs differ")
  comp = report.get("compare", {})
  row = dict(
    case=case,
    variant=name,
    boxes=report["boxes"],
    neighbours=report["neighbours"],
    states=report["states"],
    n=report["n"],
    solver_name=report.get("solver", "osqp"),
    solver_calls=report.get("solver_calls", report["osqp_calls"]),
    dense_fallback=report.get("dense", {}).get("fallback", 0),
    osqp_calls=report["osqp_calls"],
    cpu=report["cpus"][0],
    **report["ms"]["total"],
    speedup=baseline["ms"]["total"]["p50"] / report["ms"]["total"]["p50"],
  )
  for key, times in report["ms"].items():
    if key != "total":
      row.update({f"{key}_{k}": v for k, v in times.items()})
  for k in (
    "failures",
    "relaxed",
    "fallback",
    "retries",
    "fail_closed",
    "mean_rows",
    "mean_active",
    "handoff",
    "max_bound_violation",
    "min_clearance_mm",
  ):
    row[k] = report[k]
  for k in (
    "newly_failed",
    "newly_solved",
    "status_changes",
    "target_changes",
    "handoff_changes",
    "differing_over_1e_6",
    "clearance_presence_changes",
  ):
    row[k] = comp.get(k, 0)
  for k in ("qdot_abs_max", "qdot_abs_max_both_ok", "goal_delta_mm", "clearance_delta_mm"):
    entry = comp.get(k, {"max": 0.0})
    row[k] = entry["max"] if entry else None
  row["end_goal_mm"] = a["goal_mm"][report["states"] - 1]
  row["max_own_mm"] = (report["violation_mm_solved"] or {}).get("max")
  err = a.get("legacy_violation_mm", a["violation_mm"])
  predicted = audit_rows(oracle, a["qdot"], err)
  row["min_predicted_gap_mm_solved"] = min(predicted[a["ok"]], default=None)
  row["min_predicted_gap_mm_all"] = min(predicted)
  row["max_legacy_mm"] = max(err[a["ok"]], default=None)
  row["over_0_1mm"] = int(sum(a["ok"] & (err > 0.1)))
  row["max_with_failures_mm"] = max(err)
  row["over_10ms"] = int(sum(a["total"] > 10))
  row["over_20ms"] = int(sum(a["total"] > 20))
  row["statuses"] = json.dumps(report["statuses"])
  return row


def write(path, names, cases=CASES):
  rows = []
  for case in cases:
    with np.load(path / "legacy" / f"{case}_rows.npz") as f:
      oracle = dict(f)
    rows.extend(extract(path, case, name, oracle) for name in names)
  with (path / "summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  lines = [
    "# CPU QP benchmark on fixed states",
    "",
    "Wall times in ms per actual solve including retries. Gain is the ratio of legacy to candidate median. "
    "The last column gives the worst post-clip violation in mm over successful commands against the original legacy distance rows.",
    "",
    "|Case|Variant|Solves|P50|P95|P99|Max|Gain|Failed|Relaxed|Full fallback|DAQP fallback|Max Δq̇ (rad/s)|Max violation (mm)|",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
  ]
  for row in rows:
    lines.append(
      (
        "|{case}|{variant}|{n}|{p50:.2f}|{p95:.2f}|{p99:.2f}|{max:.2f}|{speedup:.2f}×|{failures}|"
        "{relaxed}|{fallback}|{dense_fallback}|{qdot_abs_max:.3g}|{max_legacy_mm:.4g}|"
      ).format(**row)
    )
  if all("cpu_p99" in row for row in rows):
    lines += [
      "",
      "## P99 stage and CPU times (ms)",
      "",
      "|Case|Variant|Distance rows|Solver|Wall|Thread CPU|Process CPU|Off CPU|",
      "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
      process = f"{row['process_p99']:.2f}" if "process_p99" in row else "—"
      lines.append(
        (
          "|{case}|{variant}|{distance_p99:.2f}|{solver_p99:.2f}|{p99:.2f}|{cpu_p99:.2f}|"
          + process
          + "|{off_cpu_p99:.2f}|"
        ).format(**row)
      )
  lines += [
    "",
    "## Median stage times (ms)",
    "",
    "|Case|Variant|FK|Selection|Distance rows|Assembly and other|Solver|Mean rows|Mean active|",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
  ]
  for row in rows:
    lines.append(
      (
        "|{case}|{variant}|{fk_p50:.3f}|{selection_p50:.3f}|{distance_p50:.3f}|{assembly_p50:.3f}|"
        "{solver_p50:.3f}|{mean_rows:.1f}|{mean_active:.1f}|"
      ).format(**row)
    )
  lines += [
    "",
    "## Interpretation",
    "",
    "- All inputs are frozen. These data test computational cost and one-step constraints. They cannot establish closed-loop success.",
    "- Each reach resets state between passes. A partial last pass fills the requested count. Carry uses all 1,184 original solves and the recorded previous command. The solver stays warm within each pass.",
    "- R1 and R2 select Reach-caption frames from r1_run9 and r2_run14 (265 and 338 poses, 30 ms apart), replayed with the nominal 20 ms QP period. Both plans aborted in the source runs. The scene uses the feasibility base transforms, original static boxes, reported plans, apple recipe s60000 and fixed first-frame neighbours. Movable bounds use imported assets in place of USD bounds. The supervisor and reselection policy are absent.",
    "- R3 reach uses 401 solves from demo_four attempt 2. That source attempt placed its carton. The 8 s kinematic replay reselected without a handoff. The fixed sweep uses the first selector scores throughout. Carry uses demo_one attempt 3, whose kinematic replay reached all ten goals.",
    "- Tabletop is a can with a ground plane and no extra boxes. Each shelf uses these same 300 poses against 52, 213 or 992 tiles. The path intentionally intersects the synthetic environment, so many poses have infeasible constraints.",
    "- FK includes the carry frame transform. Selection is the reach select_target call. Distance includes generation of distance Jacobians. Solver includes WarmQP setup, updates, solve and retry. Assembly is remaining wall time, including objective, bounds, reduction bookkeeping, status, clipping and instrumentation overhead. Stage medians need not sum to the total median.",
    "- Rebuilding the scene at reset counts toward solve latency. Input loading, compilation of the native library and residual audits are excluded. Timings include scheduling noise on a shared host.",
    "- Relaxed counts samples with an acceleration-limit retry. Full fallback counts reduced problems retried with every row. Failed samples include infeasibility and iteration limits. Their stopped commands can still violate a recovery constraint. summary.csv includes these separately in max_with_failures_mm.",
    "- Clearance means the controller's reported minimum (reach object/ground distance, carry box distance minus margin), excluding missing pairs. Goal error is maximum fingertip error for reach and position error for carry. Equal input-pose error does not imply equal trajectories.",
    "- The CSV also reports the minimum linearized gap to the margin over all original rows at their prediction horizons. A negative gap can satisfy the QP when starting inside the margin, as only half the penetration must be recovered. The report independently rechecks each recorded residual.",
    "- Off CPU is the positive part of wall time minus thread CPU time for each sample. All quantiles are computed separately. CPU clocks also include the cost of reading the inner timers.",
    "- All variants use OSQP except bvh_daqp, which uses the full problem with DAQP. DAQP fallback counts calls sent back to OSQP. JSON files include the reasons and counts for both primary attempts and acceleration retries.",
    "- Each JSON contains stage percentiles and solver statuses. NPZ files store one row per actual solve. Legacy *_rows.npz stores the complete linearized distance constraints by pose. See summary.csv for bound errors, counts, status differences, goal changes and the two deadline miss counts.",
  ]
  (path / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument(
    "--variants", nargs="+", default=["legacy", "fast", "bvh", "esdf", "bvh_reduced"]
  )
  parser.add_argument("--cases", nargs="+", default=CASES, choices=CASES)
  args = parser.parse_args()
  write(args.path, args.variants, args.cases)
