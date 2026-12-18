"""Render consecutive policy rollouts of one object into a single annotated video.

One environment is stepped through several episodes (each reset draws a new handoff state),
and every frame is overlaid with the episode number, time, task stage, per-finger contact flags
and object rise. The outcome is shown on a short freeze-frame at the end of each episode.

  MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=5 uv run python scripts/render_rollouts.py \
    --object potted_meat_can --checkpoint logs/rsl_rl/tpg_grasp/<run>/model_499.pt --episodes 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from tpg.eval.grasp_eval import _make_policy
from tpg.rl import task

COLORS = {"success": (40, 200, 80), "never_lifted": (230, 60, 60), "lifted_not_held": (240, 170, 30),
          "held": (40, 200, 80), "dropped": (240, 170, 30)}


def _font(size: int):
  for path in (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf",
  ):
    if Path(path).exists():
      return ImageFont.truetype(path, size)
  return ImageFont.load_default()


def _overlay(frame: np.ndarray, lines: list[str], banner: tuple[str, tuple] | None, font, big):
  img = Image.fromarray(frame)
  draw = ImageDraw.Draw(img, "RGBA")
  h = 8 + 26 * len(lines)
  draw.rectangle((0, 0, 560, h), fill=(0, 0, 0, 150))
  for i, line in enumerate(lines):
    draw.text((10, 6 + 26 * i), line, fill=(255, 255, 255), font=font)
  if banner is not None:
    text, color = banner
    w = draw.textlength(text, font=big)
    x, y = (img.width - w) / 2, img.height - 90
    draw.rectangle((x - 20, y - 10, x + w + 20, y + 60), fill=(0, 0, 0, 190))
    draw.text((x, y), text, fill=color, font=big)
  return np.asarray(img)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--object", default=None, help="single-object mode: the object")
  parser.add_argument("--clutter-row", type=int, default=None,
                      help="clutter mode (TPG_CLUTTER set): render this pile of the clutter file")
  parser.add_argument("--checkpoint", type=Path, default=None, help="omit for zero residual actions")
  parser.add_argument("--episodes", type=int, default=12)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--distance", type=float, default=0.55)
  parser.add_argument("--azimuth", type=float, default=140.0)
  parser.add_argument("--elevation", type=float, default=-20.0)
  parser.add_argument("--frame-skip", type=int, default=2, help="render every n-th control step")
  parser.add_argument("--fps", type=int, default=25, help="25 fps with skip 2 is half speed")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--out", type=Path, default=None)
  parser.add_argument("--world-cam", action="store_true",
                      help="fixed world camera re-aimed at each episode's start (conveyor: shows the belt moving)")
  parser.add_argument("--held-banner", action="store_true", help="banner says held / dropped / never lifted")
  parser.add_argument("--tag", default=None, help="label shown in the overlay instead of the run name")
  args = parser.parse_args()
  import os

  if args.clutter_row is not None:
    os.environ["TPG_CLUTTER_ROWS"] = str(args.clutter_row)
    os.environ["TPG_CLUTTER_FRAC"] = "1.0"
    c = np.load(task._HANDOFF_DIR / os.environ["TPG_CLUTTER"] if "/" not in os.environ["TPG_CLUTTER"] else os.environ["TPG_CLUTTER"])
    args.object = str(c["object_names"][int(c["object_id"][args.clutter_row])])
  if args.object is None:
    parser.error("--object or --clutter-row is required")

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  from tpg.eval import grasp_eval

  cfg = grasp_eval.make_env_cfg(
    task.GraspEnvOptions(object_names=None if args.clutter_row is not None else (args.object,), num_envs=1), play=True
  )
  cfg.seed = args.seed
  cfg.viewer.width, cfg.viewer.height = args.width, args.height
  cfg.viewer.distance, cfg.viewer.azimuth, cfg.viewer.elevation = (
    args.distance,
    args.azimuth,
    args.elevation,
  )
  if args.world_cam:
    from mjlab.viewer import ViewerConfig

    cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
  raw = ManagerBasedRlEnv(cfg, device=args.device, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(raw, clip_actions=grasp_eval.make_ppo_cfg().clip_actions)
  policy = _make_policy(env, args.checkpoint, args.device)
  term = raw.command_manager.get_term(task.TASK_NAME)
  origin_z = raw.scene.env_origins[:, 2]
  dt = raw.step_dt

  label = args.tag or (args.checkpoint.parent.name if args.checkpoint else "zero-action")
  stem = args.object if args.clutter_row is None else f"pile{args.clutter_row}_{args.object}"
  out = args.out or Path("outputs/videos") / f"{stem}_{label}.mp4"
  out.parent.mkdir(parents=True, exist_ok=True)
  writer = imageio.get_writer(out, fps=args.fps, codec="libx264", quality=7, macro_block_size=1)
  font, big = _font(20), _font(44)

  log = []
  obs = env.get_observations()
  with torch.inference_mode():
    for ep in range(args.episodes):
      rec = {"episode": ep + 1, "t_lift_stage": None, "contacts_at_lift": None, "max_rise_mm": 0.0}
      ever_lifted, k, last = False, 0, None
      while True:
        rise = float(term.ref_pos_w[0, 2] - origin_z[0] - term.reset_obj_z[0])
        stage = int(term.stage[0])
        contact = term.contact[0].tolist()
        success = bool(term.success[0])
        ever_lifted |= rise >= term.cfg.success_rise
        rec["max_rise_mm"] = max(rec["max_rise_mm"], 1e3 * rise)
        if stage == 1 and rec["t_lift_stage"] is None:
          rec["t_lift_stage"] = round(k * dt, 2)
          rec["contacts_at_lift"] = "".join(c for c, on in zip("TIM", contact, strict=True) if on)
        lines = [
          f"{args.object}  [{label}]  episode {ep + 1}/{args.episodes}",
          f"t = {k * dt:4.2f} s   stage: {'LIFT' if stage else 'CLOSE'}",
          "contact  thumb:{}  index:{}  middle:{}".format(*("X" if c else "-" for c in contact)),
          f"object rise = {1e3 * rise:6.1f} mm" + ("   SUCCESS" if success else ""),
        ]
        if k == 0 and args.world_cam:  # aim between the start and where the belt carries the object in 1 s
          v = term.conv_v[0].cpu().numpy() if hasattr(term, "conv_v") else np.zeros(3)
          p0 = term.ref_pos_w[0].cpu().numpy() - raw.scene.env_origins[0].cpu().numpy()
          raw._offline_renderer._cam.lookat[:] = p0 + 0.5 * v + np.array([0.0, 0.0, 0.05])
        if hasattr(term, "fing"):  # policy v2
          names = {1: "thumb", 2: "index", 3: "middle", 4: "ring", 5: "little"}
          lines[2] = "contact  " + "  ".join(f"{names[int(f)]}:{'X' if c else '-'}" for f, c in zip(term.fing[0].tolist(), contact, strict=True))
          lines.append(f"grip command {float(term.grip[0]):.2f}   weakest finger effort {float(term.finger_effort()[0][term.mask[0]].min()):.2f}")
        if hasattr(term, "conv_v") and float(term.cfg.conveyor) > 0:
          ve = (term.conv_v_est[0] - term.conv_v[0])[:2].norm()
          lines.append(f"belt {100 * float(term.conv_v[0].norm()):4.1f} cm/s   estimate err {100 * float(ve):3.1f} cm/s")
        if k % args.frame_skip == 0:
          last = raw.render()
          writer.append_data(_overlay(last, lines, None, font, big))
        obs, _, dones, _ = env.step(policy(obs))
        k += 1
        if bool(dones[0]):
          if args.held_banner:  # judged by the rise at the end of the episode, not the latched success flag
            outcome = "held" if rise >= term.cfg.success_rise else ("dropped" if ever_lifted else "never_lifted")
          else:
            outcome = "success" if success else ("lifted_not_held" if ever_lifted else "never_lifted")
          rec.update(outcome=outcome, duration_s=round(k * dt, 2), final_rise_mm=round(1e3 * rise, 1))
          rec["max_rise_mm"] = round(rec["max_rise_mm"], 1)
          frame = _overlay(last, lines, (outcome.replace("_", " ").upper(), COLORS[outcome]), font, big)
          for _ in range(args.fps):
            writer.append_data(frame)
          break
      log.append(rec)
      print(rec, flush=True)
  writer.close()
  out.with_suffix(".json").write_text(json.dumps(log, indent=2))
  n_ok = sum(r["outcome"] in ("success", "held") for r in log)
  print(f"{n_ok}/{len(log)} success; wrote {out}")


if __name__ == "__main__":
  main()
