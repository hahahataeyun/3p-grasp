"""Table of experiment evaluations in outputs/exp: pooled, top-8 and paper-8 success."""

import json
import sys
from pathlib import Path

PAPER8 = ("potted_meat_can", "master_chef_can", "rubiks_cube", "sugar_box", "apple", "tomato_soup_can", "foam_brick", "pitcher_base")

rows = []
for f in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/exp").glob("*.json")):
  r = json.loads(f.read_text())
  per = {k: v["success_pct"] for k, v in r["per_object"].items()}
  top8 = sorted(per.values(), reverse=True)[:8]
  paper8 = [per[k] for k in PAPER8 if k in per]
  rows.append((f.stem, r["pooled"]["success_pct"], sum(top8) / len(top8), sum(paper8) / max(len(paper8), 1), r["pooled"]["never_lifted_pct"], r["pooled"]["lifted_not_held_pct"]))
print(f"{'run_iter':34s} pooled  top8  paper8  never  notheld")
for row in sorted(rows, key=lambda x: -x[1]):
  print(f"{row[0]:34s} {row[1]:6.1f} {row[2]:5.1f} {row[3]:7.1f} {row[4]:6.1f} {row[5]:8.1f}")
