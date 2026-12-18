"""Per-joint actuator parameters of ``tpg.robot.xarm6_wuji`` (calibrated hand gains) for the Isaac embodiment.

  uv run python scripts/export_actuators.py   # -> assets/robot_urdf/actuators.json

Each joint: position-servo stiffness (MuJoCo kp), damping (kv plus the joint's own damping), effort limit
(actuator force range), armature and friction loss. Isaac's implicit PD actuators take the same quantities.
"""

from __future__ import annotations

import json
from pathlib import Path

from tpg.robot import xarm6_wuji as rw


def main() -> None:
  m = rw.compile_model()
  out = {}
  for name in list(rw.ARM_JOINTS) + list(rw.HAND_JOINTS):
    a, j = m.actuator(name), m.joint(name)
    d = int(j.dofadr[0])
    out[name] = dict(stiffness=float(a.gainprm[0]), damping=float(-a.biasprm[2] + m.dof_damping[d]),
                     effort=float(a.forcerange[1]), armature=float(m.dof_armature[d]),
                     friction=float(m.dof_frictionloss[d]))
  path = Path(__file__).resolve().parents[1] / "assets" / "robot_urdf" / "actuators.json"
  path.write_text(json.dumps(out, indent=1))
  print(f"{len(out)} joints -> {path}")


if __name__ == "__main__":
  main()
