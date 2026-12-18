"""Move the arm to the reach start posture (robot PC only). Read-only unless ``--execute``.

One slow joint-space move, streamed in servo mode like everything else here (through the ROS
bridge by default). The path is checked on the kinematic model for the wrist dipping towards the
table; cameras, the other arm and anything else in the cell are NOT modelled, so watch the motion.

  run.sh go_start            # print the current and target joints, check the path
  run.sh go_start --execute
"""

from __future__ import annotations

import argparse
import os
import time

import mujoco
import numpy as np

from tpg.deploy import real_backend as rb
from tpg.robot import xarm6_wuji as rw
from tpg.sim import scene


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--arm", choices=("ros", "sdk"), default="ros")
  parser.add_argument("--arm-ip", default=os.environ.get("TPG_ARM_IP"), help="only with --arm sdk (default: $TPG_ARM_IP)")
  parser.add_argument("--bridge-ports", type=int, nargs=3, default=[5621, 5622, 5623])
  parser.add_argument("--posture", choices=tuple(scene.ARM_STARTS), default="palm down")
  parser.add_argument("--speed", type=float, default=20.0, help="largest joint speed [deg/s]")
  parser.add_argument("--table-z", type=float, default=0.0)
  parser.add_argument("--execute", action="store_true")
  args = parser.parse_args()

  arm = rb.RosArm(*args.bridge_ports) if args.arm == "ros" else rb.SdkArm(args.arm_ip)
  armed = False
  try:
    q0 = arm.read()
    q1 = scene.ARM_STARTS[args.posture].copy()
    print(f"[arm] current joints (deg) {np.round(np.degrees(q0), 1).tolist()}")
    print(f"[arm] target  joints (deg) {np.round(np.degrees(q1), 1).tolist()}")

    model = rw.compile_model()
    data = mujoco.MjData(model)
    arm_adr, hand_adr = rw.joint_qpos_adr(model, rw.ARM_JOINTS), rw.joint_qpos_adr(model, rw.HAND_JOINTS)
    data.qpos[hand_adr] = scene.nominal_hand_pose()
    bodies = [model.body(n).id for n in ("link4", "link5", "link6", rw.PALM_BODY)]
    lowest = np.inf
    for s in np.linspace(0.0, 1.0, 101):
      data.qpos[arm_adr] = q0 + s * (q1 - q0)
      mujoco.mj_kinematics(model, data)
      lowest = min(lowest, min(float(data.xpos[b][2]) for b in bodies))
    move = float(np.abs(q1 - q0).max())
    duration = max(move / np.radians(args.speed) * 1.6, 1.0)  # cosine profile: peak = 1.57 x mean speed
    print(f"[path] largest joint move {np.degrees(move):.1f} deg in {duration:.0f} s; lowest wrist/palm origin along "
          f"the path {1e3 * (lowest - args.table_z):.0f} mm above the table")
    if lowest - args.table_z < 0.12:
      print("[abort] the path brings the wrist within 12 cm of the table; move the arm up by hand first")
      return
    if arm.fault():
      print(f"[abort] {arm.fault()}")
      return
    if not args.execute:
      print("[preview] nothing moved; add --execute to move")
      return
    print("[arm] moving now (cameras and the other arm are not checked)")
    arm.arm_servo()
    armed = True
    n = int(duration / 0.01)
    t_next = time.monotonic()
    for i in range(n + 1):
      s = 0.5 * (1.0 - np.cos(np.pi * i / n))
      arm.send(q0 + s * (q1 - q0))
      if arm.fault():
        print(f"[abort] {arm.fault()}")
        return
      t_next += 0.01
      time.sleep(max(t_next - time.monotonic(), 0.0))
    time.sleep(0.5)
    err = float(np.degrees(np.abs(arm.read() - q1).max()))
    print(f"[arm] reached within {err:.2f} deg")
  finally:
    arm.close(armed)


if __name__ == "__main__":
  main()
