"""Export the compiled xArm6 + Wuji Hand 1 model (``tpg.robot.xarm6_wuji``) to URDF with OBJ meshes.

The URDF is what Isaac Sim imports (DexBench scenes). Kinematics, inertias and geometry come from the compiled
MuJoCo model, so the calibrated mount and joint offsets carry over. Visual geoms are the non-colliding meshes,
collision geoms the colliding ones (meshes and capsules).

    uv run python scripts/export_urdf.py --out assets/robot_urdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from tpg.robot.xarm6_wuji import compile_model


def quat_to_rpy(q) -> tuple[float, float, float]:
  """(w, x, y, z) to URDF fixed-axis roll, pitch, yaw."""
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, np.asarray(q, float))
  R = R.reshape(3, 3)
  pitch = np.arcsin(-np.clip(R[2, 0], -1.0, 1.0))
  if abs(np.cos(pitch)) > 1e-6:
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
  else:
    roll = np.arctan2(-R[1, 2], R[1, 1])
    yaw = 0.0
  return float(roll), float(pitch), float(yaw)


def origin(pos, quat) -> str:
  r, p, y = quat_to_rpy(quat)
  return f'<origin xyz="{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}" rpy="{r:.6g} {p:.6g} {y:.6g}"/>'


def write_obj(path: Path, m: mujoco.MjModel, mesh_id: int) -> None:
  v0, nv = m.mesh_vertadr[mesh_id], m.mesh_vertnum[mesh_id]
  f0, nf = m.mesh_faceadr[mesh_id], m.mesh_facenum[mesh_id]
  verts = m.mesh_vert[v0 : v0 + nv]
  faces = m.mesh_face[f0 : f0 + nf] + 1
  lines = [f"v {a:.7g} {b:.7g} {c:.7g}" for a, b, c in verts]
  lines += [f"f {a} {b} {c}" for a, b, c in faces]
  path.write_text("\n".join(lines) + "\n")


def geometry(m: mujoco.MjModel, g: int, mesh_dir: Path, written: set[int]) -> str | None:
  t = m.geom_type[g]
  size = m.geom_size[g]
  if t == mujoco.mjtGeom.mjGEOM_MESH:
    mid = int(m.geom_dataid[g])
    name = f"mesh_{mid:03d}.obj"
    if mid not in written:
      write_obj(mesh_dir / name, m, mid)
      written.add(mid)
    return f'<mesh filename="meshes/{name}"/>'
  if t == mujoco.mjtGeom.mjGEOM_BOX:
    return f'<box size="{2 * size[0]:.6g} {2 * size[1]:.6g} {2 * size[2]:.6g}"/>'
  if t == mujoco.mjtGeom.mjGEOM_SPHERE:
    return f'<sphere radius="{size[0]:.6g}"/>'
  if t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
    # URDF has no capsule that every importer reads; a cylinder of the full length is close enough.
    extra = 2 * size[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
    return f'<cylinder radius="{size[0]:.6g}" length="{2 * size[1] + extra:.6g}"/>'
  return None


def pedestal(height: float, side: float = 0.26) -> list[str]:
  """A fixed box stand under ``link_base``: the URDF's root link, its bottom at z = 0."""
  box = f'<origin xyz="0 0 {height / 2:.6g}" rpy="0 0 0"/><geometry><box size="{side} {side} {height:.6g}"/></geometry>'
  return [
    '  <link name="pedestal">',
    f'    <inertial><origin xyz="0 0 {height / 2:.6g}"/><mass value="50"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>',
    f'    <visual>{box}<material name="pedestal"><color rgba="0.25 0.25 0.27 1"/></material></visual>',
    f"    <collision>{box}</collision>",
    "  </link>",
    f'  <joint name="pedestal_to_link_base" type="fixed"><parent link="pedestal"/><child link="link_base"/>'
    f'<origin xyz="0 0 {height:.6g}" rpy="0 0 0"/></joint>',
  ]


def export(out: Path, name: str = "xarm6_wuji1_right", pedestal_height: float = 0.0) -> Path:
  m = compile_model()
  mesh_dir = out / "meshes"
  mesh_dir.mkdir(parents=True, exist_ok=True)
  written: set[int] = set()
  parts = [f'<?xml version="1.0"?>\n<robot name="{name}">']
  if pedestal_height > 0:
    parts += pedestal(pedestal_height)
  for b in range(1, m.nbody):
    body = m.body(b).name
    parts.append(f'  <link name="{body}">')
    mass = float(m.body_mass[b])
    if mass > 0:
      inertia = m.body_inertia[b]
      parts.append(
        f"    <inertial>{origin(m.body_ipos[b], m.body_iquat[b])}<mass value=\"{mass:.6g}\"/>"
        f'<inertia ixx="{inertia[0]:.6g}" iyy="{inertia[1]:.6g}" izz="{inertia[2]:.6g}" ixy="0" ixz="0" iyz="0"/></inertial>'
      )
    for g in np.flatnonzero(m.geom_bodyid == b):
      geo = geometry(m, int(g), mesh_dir, written)
      if geo is None:
        continue
      collides = m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0
      if collides:
        parts.append(f"    <collision>{origin(m.geom_pos[g], m.geom_quat[g])}<geometry>{geo}</geometry></collision>")
      elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        rgba = m.geom_rgba[g]
        if m.geom_matid[g] >= 0:
          rgba = m.mat_rgba[m.geom_matid[g]]
        parts.append(
          f"    <visual>{origin(m.geom_pos[g], m.geom_quat[g])}<geometry>{geo}</geometry>"
          f'<material name="m{g}"><color rgba="{rgba[0]:.3g} {rgba[1]:.3g} {rgba[2]:.3g} {rgba[3]:.3g}"/></material></visual>'
        )
    parts.append("  </link>")
    parent = m.body(int(m.body_parentid[b])).name
    if parent == "world":
      continue
    jnum = m.body_jntnum[b]
    if jnum == 0:
      parts.append(
        f'  <joint name="{parent}_to_{body}" type="fixed"><parent link="{parent}"/><child link="{body}"/>'
        f"{origin(m.body_pos[b], m.body_quat[b])}</joint>"
      )
      continue
    assert jnum == 1, body
    j = int(m.body_jntadr[b])
    assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and np.allclose(m.jnt_pos[j], 0), body
    lo, hi = m.jnt_range[j]
    ax = m.jnt_axis[j]
    effort = 50.0 if m.joint(j).name.startswith("joint") else 2.0
    parts.append(
      f'  <joint name="{m.joint(j).name}" type="revolute"><parent link="{parent}"/><child link="{body}"/>'
      f"{origin(m.body_pos[b], m.body_quat[b])}"
      f'<axis xyz="{ax[0]:.6g} {ax[1]:.6g} {ax[2]:.6g}"/>'
      f'<limit lower="{lo:.6g}" upper="{hi:.6g}" effort="{effort}" velocity="3.14"/></joint>'
    )
  parts.append("</robot>\n")
  path = out / f"{name}.urdf"
  path.write_text("\n".join(parts))
  return path


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, default=Path("assets/robot_urdf"))
  ap.add_argument("--name", default="xarm6_wuji1_right")
  ap.add_argument("--pedestal-height", type=float, default=0.0, help="add a box stand of this height under the base")
  args = ap.parse_args()
  path = export(args.out, args.name, args.pedestal_height)
  print(path)


if __name__ == "__main__":
  main()
