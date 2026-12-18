"""Tabulate v2 evaluations (outputs/v2/<tag>_<label>_eps.npz from scripts/after_v2.sh).

Per file: episodes, held (rise at the end >= 10 cm), held per finger set, unused-finger touch rate, and for held
episodes the weakest active finger's mean effort against the grip command (mean |error|, correlation).
  uv run python scripts/summarize_v2.py outputs/v2/*_eps.npz
"""

import os
import sys

import numpy as np

RISE = 0.10
GMAX = float(os.environ.get("TPG_GRIP_MAX", 1.0))  # effort target = GMAX x command


def summarize(path: str) -> str:
  d = np.load(path)
  rows, sp = d["rows"], d["spread"]
  held = rows[:, 6] >= RISE
  fing = sp[:, -6:-3].astype(int)
  grip, unused, eff = GMAX * sp[:, -3], sp[:, -2] > 0.5, sp[:, -1]
  sets = ["".join(map(str, f)) for f in fing]
  out = [f"{path.split('/')[-1]:34s} n={len(rows):5d} held {100 * held.mean():5.1f}%  unused touch {100 * unused.mean():4.1f}%"]
  per = []
  for s in sorted(set(sets)):
    m = np.array([x == s for x in sets])
    per.append(f"{s}:{100 * held[m].mean():.0f}%/{m.sum()}")
  out.append("   per set " + "  ".join(per))
  h = held & (eff > 0)
  if h.sum() > 10 and grip[h].std() > 1e-3:
    err = np.abs(eff[h] - grip[h])
    out.append(f"   grip: |eff-cmd| {err.mean():.3f}, corr {np.corrcoef(eff[h], grip[h])[0, 1]:.2f}, "
               f"eff mean {eff[h].mean():.2f}, cmd mean {grip[h].mean():.2f}")
  elif h.sum() > 10:
    out.append(f"   effort while held: mean {eff[h].mean():.3f} (fixed grip {grip[h].mean():.2f})")
  return "\n".join(out)


if __name__ == "__main__":
  for p in sys.argv[1:]:
    print(summarize(p))
