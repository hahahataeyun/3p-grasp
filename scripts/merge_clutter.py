"""Merge ``tpg.rl.handoff_clutter`` datasets into train / held-out files, optionally keeping only some targets.

Object ids are re-indexed into one ``object_names`` list; fields a source lacks (``has_tote``, ``tote_pose``,
``gen_mode``) are filled in. Each source is split by ``--test-frac`` (seeded) before merging, so every kind of pile
is represented in the held-out set; the held-out rows of each source are also written on their own
(``<out>_test_<label>.npz``) for per-kind evaluation.

  uv run python scripts/merge_clutter.py --out assets/handoff/clutter_r2 \
    --source ycb=assets/handoff/clutter_v2.npz --source db=assets/handoff/clutter_db.npz \
    --source tote=assets/handoff/clutter_tote.npz --keep-targets-from outputs/exp/g1_base_s1_999.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PER_ROW = ("q_arm", "q_hand", "object_pose", "targets_object", "normals_object", "side", "anchored", "anchor_object",
           "reach_dir_object", "covered", "min_distance", "neighbour_pushed", "neighbour_poses")


def load(path: Path, label: str) -> dict:
  d = dict(np.load(path, allow_pickle=True))
  n = len(d["object_id"])
  d.setdefault("has_tote", np.zeros(n))
  d.setdefault("tote_pose", np.zeros((n, 3)))
  d.setdefault("gen_mode", np.array([label] * n))
  return d


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--source", action="append", required=True, help="label=path")
  ap.add_argument("--out", type=Path, required=True, help="prefix: <out>_train.npz, <out>_test.npz, <out>_test_<label>.npz")
  ap.add_argument("--test-frac", type=float, default=0.15)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--keep-targets-from", type=Path, default=None,
                  help="grasp_eval JSON: drop YCB targets with single-object success below --min-success (others kept)")
  ap.add_argument("--min-success", type=float, default=40.0)
  args = ap.parse_args()

  drop = set()
  if args.keep_targets_from:
    per = json.load(open(args.keep_targets_from))["per_object"]
    drop = {o for o, v in per.items() if v.get("episodes") and v["success_pct"] < args.min_success}
  sources = []
  for spec in args.source:
    label, path = spec.split("=", 1)
    sources.append((label, load(Path(path), label)))
  names = sorted({str(x) for _, d in sources for x in d["object_names"]})
  index = {n: i for i, n in enumerate(names)}
  rng = np.random.default_rng(args.seed)
  parts = {"train": [], "test": []}
  report = []
  for label, d in sources:
    src_names = [str(x) for x in d["object_names"]]
    target = np.array([src_names[int(i)] for i in d["object_id"]])
    keep = np.array([t not in drop for t in target])
    rows = np.flatnonzero(keep)
    rows = rows[rng.permutation(len(rows))]
    k = int(round(args.test_frac * len(rows)))
    split = {"test": np.sort(rows[:k]), "train": np.sort(rows[k:])}
    for part, idx in split.items():
      out = {key: np.asarray(d[key])[idx] for key in PER_ROW + ("has_tote", "tote_pose", "gen_mode")}
      out["object_id"] = np.array([index[target[i]] for i in idx], dtype=int)
      nb = np.asarray(d["neighbour_ids"])[idx]
      remap = np.array([index[n] for n in src_names] + [-1])  # -1 maps through the extra last entry
      out["neighbour_ids"] = remap[np.where(nb >= 0, nb, len(src_names))]
      out["source"] = np.array([label] * len(idx))
      parts[part].append(out)
      if part == "test":
        single = dict(out, object_names=np.array(names))
        np.savez_compressed(f"{args.out}_test_{label}.npz", **single)
    report.append(f"{label}: {len(target)} rows, {int((~keep).sum())} dropped (target below {args.min_success:.0f}%), "
                  f"train {len(split['train'])}, test {len(split['test'])}")
  for part, chunks in parts.items():
    merged = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    merged["object_names"] = np.array(names)
    np.savez_compressed(f"{args.out}_{part}.npz", **merged)
    print(f"{args.out}_{part}.npz: {len(merged['object_id'])} rows, covered {merged['covered'].mean():.0%}, "
          f"tote {merged['has_tote'].mean():.0%}")
  print("\n".join(report))
  if drop:
    print("dropped targets:", ", ".join(sorted(drop)))


if __name__ == "__main__":
  main()
