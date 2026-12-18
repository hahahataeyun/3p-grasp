"""Policy as plain numpy (the robot PC's deploy environment has no torch).

``export`` (needs torch) turns an rsl_rl checkpoint into an ``.npz`` with the actor MLP, the
observation normaliser and the settings the policy was trained with. ``NumpyPolicy`` runs it.

  uv run python -m tpg.deploy.policy outputs/best/<run>/model_999.pt --out deploy/policy/<name>.npz \
      --finger-scale 1.0 --lift-delay 0.4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_FINGER, N_ARM = 12, 6
OBS_DIM = 2 * (N_FINGER + N_FINGER + N_FINGER + N_ARM)  # two stacked steps


class NumpyPolicy:
  def __init__(self, path: Path | str):
    data = np.load(path)
    self.weights = [data[f"w{i}"] for i in range(3)]
    self.biases = [data[f"b{i}"] for i in range(3)]
    self.mean, self.std, self.eps = data["obs_mean"], data["obs_std"], float(data["obs_eps"])
    self.meta = json.loads(str(data["meta"]))
    # A policy trained with TPG_SUPPORT_ACT also sees and drives the ring and little finger (8 joints).
    self.n_support = self.weights[-1].shape[0] - (N_FINGER + N_ARM)
    expected = 2 * (2 * (N_FINGER + self.n_support) + N_FINGER + N_ARM + self.n_support)
    if self.n_support not in (0, 8) or self.weights[0].shape[1] != expected:
      raise ValueError(f"{path}: unexpected policy shape")

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    x = (np.asarray(obs, dtype=np.float64) - self.mean) / (self.std + self.eps)
    for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
      x = w @ x + b
      if i < 2:
        x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))  # ELU
    return x


class ObsHistory:
  """Observation of the RL task: finger position, finite-difference velocity and previous
  action, each stacked over two steps (oldest first), concatenated term by term."""

  def __init__(self):
    self._terms = None

  def reset(self, q_fingers: np.ndarray, n_action: int = N_FINGER + N_ARM) -> None:
    q = np.asarray(q_fingers, float)
    first = (q, np.zeros(len(q)), np.zeros(n_action))
    self._terms = [[t.copy(), t.copy()] for t in first]

  def push(self, q_fingers, finger_vel, prev_action) -> np.ndarray:
    for hist, new in zip(self._terms, (q_fingers, finger_vel, prev_action), strict=True):
      hist[0], hist[1] = hist[1], np.asarray(new, float).copy()
    return self.vector()

  def vector(self) -> np.ndarray:
    return np.concatenate([x for hist in self._terms for x in hist])


def export(checkpoint: Path, out: Path, meta: dict) -> None:
  import torch

  sd = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
  arrays = {}
  for i, k in enumerate((0, 2, 4)):
    arrays[f"w{i}"] = sd[f"mlp.{k}.weight"].double().numpy()
    arrays[f"b{i}"] = sd[f"mlp.{k}.bias"].double().numpy()
  arrays["obs_mean"] = sd["obs_normalizer._mean"].double().numpy()[0]
  arrays["obs_std"] = sd["obs_normalizer._std"].double().numpy()[0]
  arrays["obs_eps"] = np.float64(1e-2)  # rsl_rl EmpiricalNormalization default
  arrays["meta"] = np.array(json.dumps({**meta, "checkpoint": str(checkpoint)}))
  out.parent.mkdir(parents=True, exist_ok=True)
  np.savez(out, **arrays)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--finger-scale", type=float, required=True)
  parser.add_argument("--arm-scale", type=float, default=0.15)
  parser.add_argument("--press-speed", type=float, default=0.01)
  parser.add_argument("--lift-delay", type=float, required=True)
  parser.add_argument("--finger-lead", type=float, default=0.30)
  parser.add_argument("--finger-lead-fraction", type=float, default=0.8)
  parser.add_argument("--vendor-hand", action="store_true")
  parser.add_argument("--targets-follow-palm", action="store_true", help="trained with TPG_CARRY_HAND=policy")
  args = parser.parse_args()
  meta = {k: v for k, v in vars(args).items() if k not in ("checkpoint", "out")}
  export(args.checkpoint, args.out, meta)
  print(f"wrote {args.out}: {meta}")


if __name__ == "__main__":
  main()
