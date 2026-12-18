"""Compute and cache the grasp-affordance heatmap of every processed object, and render a grid.

  uv run python scripts/build_heatmaps.py [--only NAME ...] [--out outputs/heatmaps.png]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tpg.heatmap.affordance import Heatmap, compute_heatmap
from tpg.objects import ycb


def render_grid(maps: dict[str, Heatmap], path: Path, scores: dict[str, np.ndarray] | None = None):
  n = len(maps)
  cols = min(7, n)
  rows = int(np.ceil(n / cols))
  fig = plt.figure(figsize=(2.3 * cols, 2.5 * rows))
  for i, (name, hm) in enumerate(maps.items()):
    ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
    s = hm.score if scores is None else scores[name]
    v = hm.thumb
    order = np.argsort(s)  # draw high scores last
    sc = ax.scatter(*v[order].T, c=s[order], cmap="viridis", vmin=0, vmax=1, s=1.5, linewidths=0)
    centre, half = v.mean(0), np.ptp(v, axis=0).max() / 2
    for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centre, strict=True):
      setter(c - half, c + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=-60)
    ax.set_axis_off()
    ax.set_title(f"{name.replace('_', ' ')}\nmax {s.max():.2f}", fontsize=8)
  fig.colorbar(sc, ax=fig.axes, shrink=0.4, label="grasp score", orientation="horizontal", pad=0.02)
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=140, bbox_inches="tight")
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--only", nargs="*", default=None)
  parser.add_argument("--out", type=Path, default=Path("outputs/heatmaps.png"))
  args = parser.parse_args()

  maps = {}
  for name in args.only or ycb.available():
    asset = ycb.load(name)
    t0 = time.perf_counter()
    hm = compute_heatmap(asset.mesh(), asset.com)
    dt = time.perf_counter() - t0
    hm.save(asset.dir / "heatmap.npz")
    maps[name] = hm
    s = hm.score
    print(
      f"{name:22s} {dt:5.1f}s  max={s.max():.2f}  mean={s.mean():.3f}  "
      f">0.5: {100 * (s > 0.5).mean():5.1f}%  "
      + "  ".join(f"{k}={v.mean():.2f}" for k, v in hm.terms.items())
    )
  render_grid(maps, args.out)
  print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
