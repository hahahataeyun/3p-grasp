"""One five-carton episode as a single real-world timeline: Astra's planning and the robot's stages, attempt by
attempt, failures included. Robot stages take their simulated duration (what they take on the robot); Astra takes
the time from writing a plan request to its answer arriving.

  uv run python scripts/episode_timeline.py OUT.png TRACE_DIR "astra s per attempt, comma separated" "outcomes"

TRACE_DIR holds trace_a01.npz .. trace_aNN.npz (dexbench/multi_goals.py); outcomes is one entry per attempt, "ok" or
the failure's short reason, separated by "|".
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, RED, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#6a4ce2"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
CATS = [("Astra plans", VIOLET), ("Arm reach", BLUE), ("Grasp RL", AQUA), ("Arm carry", ORANGE), ("Withdraw", YELLOW),
        ("Failure recovery", RED)]
COLOR = dict(CATS)

plt.rcParams.update({
  "font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 15, "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED,
  "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": SURFACE,
  "xtick.major.size": 0, "ytick.major.size": 0,
})


def category(caption: str) -> str:
  c = caption.lower()
  if "not confirmed" in c or "slipped" in c or "putting it back" in c or "carrying it back" in c:
    return "Failure recovery"
  if "back to the start" in c or "reach" in c:
    return "Arm reach"
  if "closes the fingers" in c or "lift (" in c:
    return "Grasp RL"
  if "release" in c or "palm rises" in c or "opening the hand" in c:
    return "Withdraw"
  return "Arm carry"  # grasp check, goals, set-down


def spans(trace: Path):
  d = np.load(trace, allow_pickle=True)
  t = np.asarray(d["t"], float)
  dt = np.diff(t, append=t[-1] + (t[-1] - t[-2] if len(t) > 1 else 0.03))
  out = []
  for cat, grp in itertools.groupby(zip((category(str(c)) for c in d["caption"]), dt, strict=True), key=lambda x: x[0]):
    out.append((cat, float(sum(g[1] for g in grp))))
  return out


def main() -> None:
  out, trace_dir = sys.argv[1], Path(sys.argv[2])
  astra = [float(v) for v in sys.argv[3].split(",")]
  outcomes = sys.argv[4].split("|")
  traces = sorted(trace_dir.glob("trace_a*.npz"))
  assert len(traces) == len(astra) == len(outcomes), (len(traces), len(astra), len(outcomes))

  fig, ax = plt.subplots(figsize=(26, 7.5), dpi=100)
  t, totals, marks, placed = 0.0, dict.fromkeys(COLOR, 0.0), [], 0
  for trace, a, outcome in zip(traces, astra, outcomes, strict=True):
    start = t
    segs = [("Astra plans", a)] + spans(trace)
    for cat, w in segs:
      ax.barh(0, w, left=t, height=0.6, color=COLOR[cat], edgecolor=SURFACE, linewidth=0.6)
      totals[cat] += w
      t += w
    ok = outcome == "ok"
    placed += ok
    marks.append((start, t, ok, outcome, placed))
  for k, (s, e, ok, why, n) in enumerate(marks, start=1):
    ax.plot([s, s], [-0.42, 0.42], color=TEXT, lw=1.2)
    col = GREEN_OK if ok else RED
    ax.text((s + e) / 2, -0.5, f"{k}", ha="center", va="top", fontsize=14, fontweight="bold", color=TEXT)
    ax.text((s + e) / 2, -0.68 - 0.17 * ((k + 1) % 2), ("✓ box " + str(n)) if ok else ("✗ " + why), ha="center",
            va="top", fontsize=12, color=col)
  ax.plot([t, t], [-0.42, 0.42], color=TEXT, lw=1.2)
  ax.set_yticks([])
  ax.set_ylim(-1.05, 0.7)
  ax.set_xlim(0, t * 1.005)
  ax.grid(axis="x", color=GRID)
  ax.set_axisbelow(True)
  ax.set_xlabel("minutes of real-world time")
  ticks = np.arange(0, t + 1, 60)
  ax.set_xticks(ticks, [f"{int(v // 60)}" for v in ticks])
  ax.set_title(f"One five-carton episode, end to end: {t / 60:.1f} min, {len(traces)} attempts, {placed} cartons placed",
               loc="left", fontsize=21, fontweight="bold", pad=44)
  ax.text(0, 1.04, "Robot stages at their real duration (simulated time); Astra from plan request to answer. Attempt "
          "numbers below, with how each ended", transform=ax.transAxes, color=MUTED, fontsize=14, va="bottom")
  handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in CATS]
  labels = [f"{n}  {totals[n] / 60:.1f} min ({100 * totals[n] / t:.0f}%)" for n, _ in CATS]
  ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=6, frameon=False, fontsize=14,
            handlelength=1.0, handleheight=1.0, columnspacing=2.0)
  fig.tight_layout()
  fig.savefig(out, facecolor=SURFACE)
  print(f"total {t:.0f} s; " + ", ".join(f"{n} {totals[n]:.0f} s" for n, _ in CATS))


GREEN_OK = "#008a17"

if __name__ == "__main__":
  main()
