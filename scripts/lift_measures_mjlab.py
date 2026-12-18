"""Object-based lift measures for mjlab evaluations (``tpg.eval.grasp_eval --episodes-out``, files that carry ``poses``).

grasp_eval's own "held" is the rise of the grasp reference point (>= 10 cm), which an object turning in the hand can
fake. From the saved object and palm poses this computes, per episode, the rise of the bounding-box centre and of the
lowest mesh point, the slip of the centre in the palm frame and the turn against the palm from the lift start to the
end (``tpg.deploy.lift_check``), and prints per file:
  ref       grasp_eval's held (reference-point rise >= 10 cm at the end)
  strict    centre and lowest point both >= 5 cm above their start
  stable    strict and slip in the palm <= 15 mm
  fake      reference point counted as held but strict fails (an overstated lift)

  uv run python scripts/lift_measures_mjlab.py outputs/general/mjlab/*_eps.npz [--json out.json]
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache

import numpy as np

from tpg.deploy.lift_check import LiftCheck

MIN_RISE, MAX_SLIP = 0.05, 0.015


def quat_to_R(q: np.ndarray) -> np.ndarray:
  w, x, y, z = q / np.linalg.norm(q)
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def pose(v: np.ndarray) -> np.ndarray:
  T = np.eye(4)
  T[:3, :3], T[:3, 3] = quat_to_R(v[3:]), v[:3]
  return T


@lru_cache(maxsize=None)
def check_for(name: str) -> LiftCheck:
  from tpg.objects import ycb

  try:
    asset = ycb.load(name)
  except FileNotFoundError:
    os.environ["TPG_OBJECT_SET"] = "lab"
    asset = ycb.load(name)
    os.environ.pop("TPG_OBJECT_SET", None)
  return LiftCheck(np.asarray(asset.mesh().vertices), asset.com)


def measures(path: str) -> list[dict]:
  d = np.load(path)
  if "poses" not in d.files:
    raise ValueError(f"{path}: no poses (evaluated before grasp_eval saved them)")
  names = [str(x) for x in d["object_names"]]
  out = []
  for row, p in zip(d["rows"], d["poses"], strict=True):
    chk = check_for(names[int(row[0])])
    lift = None if np.isnan(p[7]) else (pose(p[7:14]), *(lambda T: (T[:3, 3], T[:3, :3]))(pose(p[14:21])))
    palm_end = pose(p[28:35])
    m = chk.measure(pose(p[0:7]), pose(p[21:28]), lift, (palm_end[:3, 3], palm_end[:3, :3]))
    strict = m.held(MIN_RISE)
    out.append(dict(object=names[int(row[0])], ref=bool(row[6] >= 0.10), strict=strict,
                    stable=bool(strict and m.slip <= MAX_SLIP), **m.as_dict()))
  return out


def main() -> None:
  args = [a for a in sys.argv[1:] if not a.startswith("--")]
  js = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
  if js:
    args = [a for a in args if a != js]
  allres = {}
  print(f"{'file':40s} {'n':>5s} {'ref':>6s} {'strict':>7s} {'stable':>7s} {'fake':>6s} {'slip med [mm]':>14s}")
  for path in args:
    r = measures(path)
    allres[path] = r
    n = len(r)
    f = lambda k, r=r, n=n: 100 * sum(x[k] for x in r) / max(n, 1)  # noqa: E731
    fake = 100 * sum(x["ref"] and not x["strict"] for x in r) / max(n, 1)
    slips = [x["slip"] for x in r if x["strict"] and np.isfinite(x["slip"])]
    print(f"{os.path.basename(path):40s} {n:5d} {f('ref'):5.1f}% {f('strict'):6.1f}% {f('stable'):6.1f}% {fake:5.1f}% "
          f"{1e3 * np.median(slips) if slips else float('nan'):14.1f}")
  if js:
    with open(js, "w") as fh:
      json.dump(allres, fh)


if __name__ == "__main__":
  main()
