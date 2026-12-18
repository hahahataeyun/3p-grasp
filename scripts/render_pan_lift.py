"""Caption-free video of one frying pan handle grasp through the deployment pipeline (CPU MuJoCo).

The episode is one of ``scripts/goal_eval.py --groups pan --seed <block>``: same seed, same pan
pose, same handle anchor.

  MUJOCO_GL=egl TPG_OBJECT_SET=lab uv run python scripts/render_pan_lift.py 31005 --out outputs/videos/goal
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("seed", type=int)
  parser.add_argument("--policy", default="deploy/policy/g1_base_s1_999.npz")
  parser.add_argument("--lever-policy", default=None, help="policy for the lever grasp; turns that grasp on")
  parser.add_argument("--hold", type=float, default=3.0)
  parser.add_argument("--out", type=Path, default=Path("outputs/videos/goal"))
  args = parser.parse_args()
  import imageio.v2 as imageio
  import sim_pipeline as sp

  from tpg.deploy.pipeline import Pipeline, RunConfig
  from tpg.deploy.policy import NumpyPolicy
  from tpg.deploy.sim_backend import SimWorld, placed_pose, upright_rotation
  from tpg.heatmap.affordance import Heatmap
  from tpg.objects import ycb
  from tpg.sim import scene

  asset = ycb.load("circular_frying_pan")
  heatmap = Heatmap.load(asset.dir / "heatmap.npz")
  rng = np.random.default_rng(args.seed)
  T = placed_pose(asset, upright_rotation(asset), [rng.uniform(0.40, 0.52), rng.uniform(-0.10, 0.10)], rng.uniform(-np.pi, np.pi))
  world = SimWorld(asset, seed=args.seed)
  noise = 0.3 * rng.uniform(-1, 1, 6) * np.array([0.5, 0.35, 0.35, 0.5, 0.35, 0.6])
  world.set_state(scene.ARM_HOME_PALM_DOWN + noise, scene.nominal_hand_pose(), T)
  world.settle()
  args.out.mkdir(parents=True, exist_ok=True)
  path = args.out / f"pan_handle_{'lever' if args.lever_policy else 'lift'}_{args.seed}.mp4"
  writer = imageio.get_writer(path, fps=25, codec="libx264", quality=7, macro_block_size=1)

  class Recorder(sp._Recorder):
    """Real time, no captions."""

    def command(self, qa, qh):
      self.w.command(qa, qh)
      if self.k % 4 == 0:
        self.cam.lookat[:] = [0.40, 0.0, 0.18]
        self.renderer.update_scene(self.w.data, self.cam)
        self._interface()
        self.last = self.renderer.render()
        self.writer.append_data(np.asarray(self.last))
      self.k += 1

  rec = Recorder(world, writer, "", 0.0)
  rec.cam.distance, rec.cam.elevation, rec.cam.azimuth = 1.15, -20.0, 150.0
  lever = NumpyPolicy(args.lever_policy) if args.lever_policy else None
  pipe = Pipeline(rec, asset, NumpyPolicy(args.policy), RunConfig(place=False, hold_time=args.hold, lever_grasp=lever is not None),
                  log=print, lever_policy=lever)
  rec.pipe = pipe
  good = np.flatnonzero(heatmap.base > 0.5)
  far = np.linalg.norm(heatmap.thumb[good] - asset.com, axis=1)
  pipe.reach.set_anchor(heatmap.thumb[good[np.argsort(far)[int(rng.uniform(0.3, 0.8) * len(good))]]], 0.03)
  result = pipe.run()
  writer.close()
  verts = np.asarray(asset.mesh().vertices)
  Tn = world.object_pose()
  T0 = placed_pose(asset, upright_rotation(asset), [0.0, 0.0], 0.0)
  up = Tn[:3, :3] @ T0[:3, :3].T[:, 2]
  print(f"tilt from flat {float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))):.0f} deg")
  print(result["outcome"], f"lowest point {1e3 * float((verts @ Tn[:3, :3].T + Tn[:3, 3])[:, 2].min()):.0f} mm above the table ->", path)


if __name__ == "__main__":
  main()
