"""Replay recorded retail poses in MuJoCo if the Isaac camera is blank.

uv run python scripts/qp_trace_render.py --task r1 --modes AB
uv run python scripts/qp_comparison.py --tasks r1 --modes AB --replay

Renders at the measured simulator trace rate without solving physics or changing
poses. The robot and movable objects use their local visual meshes. Fixture geometry
uses the nearby boxes from the QP and colors are illustrative. CPU Mesa by default.
"""

import argparse
import ctypes
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault(
  "__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
)
os.environ.setdefault("LP_NUM_THREADS", "4")
os.environ.setdefault("TPG_OBJECT_SET", "lab")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from tpg.objects import ycb
from tpg.robot import xarm6_wuji as rw

ROOT = Path("outputs/dexbench")
OUT = Path("outputs/overnight/videos/replay")
RECIPE = (
  Path.home()
  / "DexBench/outputs/db_conditions/db_r1_layouts/eval/apple_pile_evaluation_s60000.json"
)


def select_renderer():
  """Mesa enumerates hardware devices too. Select its CPU device explicitly."""
  if os.environ["MUJOCO_GL"] != "egl" or "MUJOCO_EGL_DEVICE_ID" in os.environ:
    return
  from mujoco.egl import egl_ext as egl

  query = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
    egl.eglGetProcAddress(b"eglQueryDeviceStringEXT")
  )
  for i, device in enumerate(egl.eglQueryDevicesEXT()):
    if b"EGL_MESA_device_software" in (query(device, egl.EGL_EXTENSIONS) or b""):
      os.environ["MUJOCO_EGL_DEVICE_ID"] = str(i)
      return
  raise RuntimeError("Mesa software EGL unavailable. Set MUJOCO_EGL_DEVICE_ID or MUJOCO_GL=osmesa.")


def setup(task, z, selected):
  folder = ROOT / task
  base = np.array(json.loads((folder / "feasibility.json").read_text())["base_T_w"])
  R = base[:3, :3]
  origin = base[:3, 3]
  names = list(z["object_names"])
  variants = dict.fromkeys(names, "dexbench_tc2")
  if task == "r1":
    recipe = json.loads(RECIPE.read_text())["objects"]
    variants = {o["name"]: "dexbench_" + o["variant_id"] for o in recipe}
    for o in recipe:
      np.testing.assert_allclose(
        z["object_poses"][0, names.index(o["name"]), :3], o["position_xyz"], atol=0.002
      )
  spec = rw.build_spec()
  world = spec.worldbody
  world.add_light(
    pos=[-0.1, -0.2, 1.3], dir=[0.4, 0.2, -1.0], castshadow=False, diffuse=[0.52, 0.52, 0.52]
  )
  for name in set(variants.values()):
    spec.add_mesh(name=name, file=str(ycb.load(name).mesh_path))
  for i, n in enumerate(names):
    obj = world.add_body(name=n, mocap=True)
    color = (
      [0.47, 0.92, 0.16, 1]
      if n == selected
      else [[0.89, 0.48, 0.13, 1], [0.67, 0.19, 0.08, 1], [0.76, 0.28, 0.13, 1]][i % 3]
    )
    obj.add_geom(
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=variants[n],
      rgba=color,
      contype=0,
      conaffinity=0,
      group=2,
    )
  boxes = json.loads((folder / "scene_boxes.json").read_text())
  for b in boxes:
    p = (b["centre"] - origin) @ R
    half = b["half"] @ abs(R)
    # Local cutaway of the shelf and basket. Include bounds, not only box centres.
    if np.any(p + half < [0.03, -0.72, -0.16]) or np.any(p - half > [1.05, 0.42, 0.56]):
      continue
    color = [0.27, 0.36, 0.44, 1] if p[2] < 0.22 else [0.44, 0.51, 0.57, 1]
    world.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=p,
      size=half,
      rgba=color,
      contype=0,
      conaffinity=0,
      group=2,
    )
  model = spec.compile()
  data = mujoco.MjData(model)
  adr = [model.joint(str(n)).qposadr[0] for n in z["joint_names"]]
  motion = z["object_poses"].astype(float)
  pos = (motion[:, :, :3] - origin) @ R
  rotations = Rotation.from_matrix(R.T) * Rotation.from_quat(motion[:, :, 3:].reshape(-1, 4))
  quat = rotations.as_quat().reshape(*pos.shape[:2], 4)[:, :, [3, 0, 1, 2]]
  mocap = [model.body(str(n)).mocapid[0] for n in names]
  q = z["q"]

  def update(i):
    data.qpos[adr] = q[i]
    data.mocap_pos[mocap] = pos[i]
    data.mocap_quat[mocap] = quat[i]
    mujoco.mj_forward(model, data)

  return model, data, update


def replay(task, folder, width, preview):
  select_renderer()
  z = np.load(folder / f"trace_{task}.npz")
  t = z["t"]
  hz = Fraction(1 / np.median(np.diff(t))).limit_denominator(10000)
  np.testing.assert_allclose(np.diff(t), 1 / float(hz), atol=1e-6)
  report = json.loads((folder / "report.json").read_text())
  selected = report["attempts"][0]["object"]
  model, data, update = setup(task, z, selected)
  height = width * 9 // 16
  model.vis.global_.offwidth = width
  model.vis.global_.offheight = height
  model.vis.quality.offsamples = 0
  model.vis.global_.fovy = 42
  cam = mujoco.MjvCamera()
  cam.lookat[:] = [0.565, -0.11, 0.36] if task == "r1" else [0.53, 0.0, 0.35]
  cam.azimuth = 54
  cam.elevation = -29
  cam.distance = 0.78
  out = OUT / folder.name
  out.mkdir(parents=True, exist_ok=True)
  target = out / f"{task}_side.mp4"
  with mujoco.Renderer(model, height, width, max_geom=model.ngeom + 128) as renderer:

    def frame(i):
      update(i)
      renderer.update_scene(data, cam)
      return renderer.render()

    if preview is not None:
      from PIL import Image

      Image.fromarray(frame(preview)).save(out / f"preview_{preview}.png")
      return
    tmp = target.with_suffix(".part.mp4")
    cmd = [
      "ffmpeg",
      "-v",
      "error",
      "-nostdin",
      "-y",
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      f"{width}x{height}",
      "-r",
      str(hz),
      "-i",
      "-",
      "-vf",
      "drawtext=font=DejaVu Sans:text='MuJoCo replay  /  QP boxes  /  target in green':fontcolor=white:fontsize=h/30:box=1:boxcolor=black@0.75:boxborderw=7:x=16:y=h-th-16",
      "-c:v",
      "libx264",
      "-crf",
      "17",
      "-threads",
      "3",
      "-preset",
      "veryfast",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
      str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
      for i in range(len(t)):
        proc.stdin.write(frame(i).tobytes())
        if i % 100 == 0:
          print(folder.name, i, len(t), flush=True)
      proc.stdin.close()
      if proc.wait():
        raise RuntimeError("ffmpeg failed")
    tmp.replace(target)
    print(target)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", choices=["r1", "r2"], default="r1")
  ap.add_argument("--modes", default="A")
  ap.add_argument("--width", type=int, default=960)
  ap.add_argument("--preview", type=int)
  ap.add_argument("--source", type=Path, help="Explicit trace directory for a single replay")
  args = ap.parse_args()
  if args.width % 32:
    ap.error("width must be a multiple of 32")
  folders = (
    [args.source] if args.source else [ROOT / f"qpnight_{args.task}_{m}" for m in args.modes]
  )
  for folder in folders:
    replay(args.task, folder, args.width, args.preview)
