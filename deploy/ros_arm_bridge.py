#!/usr/bin/env python3
"""xArm6 through the ROS 2 driver that is already running on the robot PC, behind ZMQ.

Runs in the robot PC's ROS environment (Python 3.8, rclpy, xarm_msgs); it imports nothing from
this project. The grasp runner (another Python) talks to it over three local sockets:

  state    PUB   one JSON per joint_states message: joints, robot state / mode / error, bridge status
  target   PULL  {"q": [6 joint angles, rad]}: the newest one is streamed with set_servo_angle_j
  control  REP   {"cmd": "status" | "arm" | "disarm"}

Default is READ-ONLY: only subscriptions exist, no service client is created and nothing can be
commanded. With ``--allow-motion`` the control command "arm" puts the arm in servo mode
(set_mode 1, set_state 0) and targets are streamed at 100 Hz. Streaming stops by itself when no
target arrived for ``--watchdog`` seconds, and latches a fault (stop, operator must restart the
bridge) on a driver error, a failed service call, or a target too far from the measured joints.
Errors are never cleared and the driver is never started, stopped or reconfigured from here.

  source ~/ros2_humble/install/setup.bash; source ~/xarm_ws/install/setup.bash
  ~/anaconda3/envs/robot/bin/python ros_arm_bridge.py                  # read-only
  ~/anaconda3/envs/robot/bin/python ros_arm_bridge.py --allow-motion   # can move the arm
"""
import argparse
import json
import math
import threading
import time

import rclpy
import zmq
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from xarm_msgs.msg import RobotMsg

JOINTS = ["joint%d" % i for i in range(1, 7)]


class Bridge(Node):
  def __init__(self, args):
    super().__init__("tpg_arm_bridge")
    self.args = args
    ns = args.namespace.rstrip("/")
    self.lock = threading.Lock()
    self.q = None
    self.q_time = None
    self.effort = None
    self.robot = dict(state=None, mode=None, err=None, warn=None)
    self.armed = False
    self.fault = None
    self.target = None
    self.target_time = None
    self.sent = 0
    self.skipped = 0
    self.pending = None
    qos = QoSProfile(depth=5, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)
    self.create_subscription(JointState, ns + "/joint_states", self._on_joints, qos)
    self.create_subscription(RobotMsg, ns + "/robot_states", self._on_robot, qos)
    self.clients_ready = False
    if args.allow_motion:
      from xarm_msgs.srv import MoveJoint, SetInt16

      self.MoveJoint = MoveJoint
      self.SetInt16 = SetInt16
      self.cli_servo = self.create_client(MoveJoint, ns + "/set_servo_angle_j")
      self.cli_mode = self.create_client(SetInt16, ns + "/set_mode")
      self.cli_state = self.create_client(SetInt16, ns + "/set_state")
      self.create_timer(1.0 / args.rate, self._stream)

    ctx = zmq.Context.instance()
    self.pub = ctx.socket(zmq.PUB)
    self.pub.setsockopt(zmq.SNDHWM, 2)
    self.pub.bind("tcp://127.0.0.1:%d" % args.state_port)
    self.pull = ctx.socket(zmq.PULL)
    self.pull.setsockopt(zmq.RCVHWM, 4)
    self.pull.bind("tcp://127.0.0.1:%d" % args.target_port)
    self.rep = ctx.socket(zmq.REP)
    self.rep.bind("tcp://127.0.0.1:%d" % args.control_port)
    threading.Thread(target=self._target_loop, daemon=True).start()
    threading.Thread(target=self._control_loop, daemon=True).start()

  # -- ROS callbacks -------------------------------------------------------------------------------
  def _on_joints(self, msg):
    try:
      idx = [list(msg.name).index(j) for j in JOINTS]
      q = [float(msg.position[i]) for i in idx]
    except ValueError:
      return
    effort = [float(msg.effort[i]) for i in idx] if len(msg.effort) >= 6 else None
    now = time.monotonic()
    with self.lock:
      self.q, self.q_time, self.effort = q, now, effort
      payload = self._status_locked(now)
    try:
      self.pub.send_string(json.dumps(payload), flags=zmq.NOBLOCK)
    except zmq.Again:
      pass

  def _on_robot(self, msg):
    with self.lock:
      self.robot = dict(state=int(msg.state), mode=int(msg.mode), err=int(msg.err), warn=int(msg.warn))
      if self.armed and msg.err != 0:
        self._fault_locked("driver reports error %d" % msg.err)

  def _status_locked(self, now):
    return dict(
      t=now, q=self.q, effort=self.effort, q_age=None if self.q_time is None else now - self.q_time, robot=self.robot,
      armed=self.armed, fault=self.fault, allow_motion=bool(self.args.allow_motion), sent=self.sent,
      skipped=self.skipped, target_age=None if self.target_time is None else now - self.target_time,
    )

  def _fault_locked(self, text):
    if self.fault is None:
      self.fault = text
      self.get_logger().error("FAULT: %s (streaming stopped)" % text)
    self.armed = False

  # -- streaming -----------------------------------------------------------------------------------
  def _stream(self):
    now = time.monotonic()
    with self.lock:
      if not self.armed or self.target is None:
        return
      if now - self.target_time > self.args.watchdog:
        return  # stale: stop sending, the arm holds its last servo target
      if self.q_time is None or now - self.q_time > 0.3:
        self._fault_locked("joint states are stale")
        return
      target = list(self.target)
      if max(abs(a - b) for a, b in zip(target, self.q)) > self.args.max_lead:
        self._fault_locked("target more than %.2f rad from the measured joints" % self.args.max_lead)
        return
      if self.pending is not None and not self.pending.done():
        self.skipped += 1
        return
    req = self.MoveJoint.Request()
    req.angles = target
    future = self.cli_servo.call_async(req)
    future.add_done_callback(self._servo_done)
    with self.lock:
      self.pending = future
      self.sent += 1

  def _servo_done(self, future):
    try:
      ret = future.result().ret
    except Exception as exc:  # noqa: BLE001
      ret = "exception %r" % (exc,)
    if ret != 0:
      with self.lock:
        self._fault_locked("set_servo_angle_j returned %s" % (ret,))

  def _target_loop(self):
    while True:
      try:
        msg = json.loads(self.pull.recv_string())
        q = [float(x) for x in msg["q"]]
      except Exception:  # noqa: BLE001  (a malformed target is dropped)
        continue
      if len(q) != 6 or not all(math.isfinite(x) for x in q):
        continue
      with self.lock:
        self.target, self.target_time = q, time.monotonic()

  # -- control -------------------------------------------------------------------------------------
  def _call(self, client, value):
    req = self.SetInt16.Request()
    req.data = int(value)
    future = client.call_async(req)
    t0 = time.monotonic()
    while not future.done():
      if time.monotonic() - t0 > 3.0:
        return "timeout"
      time.sleep(0.01)
    return future.result().ret

  def _control(self, cmd):
    now = time.monotonic()
    if cmd == "status":
      with self.lock:
        return dict(ok=True, **self._status_locked(now))
    if not self.args.allow_motion:
      return dict(ok=False, error="bridge is read-only (start it with --allow-motion)")
    if cmd == "arm":
      with self.lock:
        if self.fault:
          return dict(ok=False, error="latched fault: %s (restart the bridge)" % self.fault)
        if self.q_time is None or now - self.q_time > 0.3:
          return dict(ok=False, error="no fresh joint states from the driver")
        if self.robot["err"] not in (0,):
          return dict(ok=False, error="driver error %s; clear it on site" % self.robot["err"])
        self.target, self.target_time = list(self.q), now
      if not (self.cli_servo.wait_for_service(2.0) and self.cli_mode.wait_for_service(2.0)):
        return dict(ok=False, error="driver services not available")
      r1 = self._call(self.cli_mode, 1)
      r2 = self._call(self.cli_state, 0)
      if r1 != 0 or r2 != 0:
        return dict(ok=False, error="set_mode(1) -> %s, set_state(0) -> %s" % (r1, r2))
      time.sleep(0.2)
      with self.lock:
        self.target, self.target_time = list(self.q), time.monotonic()
        self.armed = True
      return dict(ok=True)
    if cmd == "disarm":
      with self.lock:
        was = self.armed
        self.armed = False
      r1 = r2 = None
      if was:
        r1 = self._call(self.cli_mode, 0)
        r2 = self._call(self.cli_state, 0)
      return dict(ok=True, set_mode=r1, set_state=r2)
    return dict(ok=False, error="unknown command")

  def _control_loop(self):
    while True:
      try:
        cmd = json.loads(self.rep.recv_string()).get("cmd")
        out = self._control(cmd)
      except Exception as exc:  # noqa: BLE001
        out = dict(ok=False, error=repr(exc))
      self.rep.send_string(json.dumps(out))


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--namespace", default="/right/xarm")
  parser.add_argument("--allow-motion", action="store_true")
  parser.add_argument("--rate", type=float, default=100.0)
  parser.add_argument("--watchdog", type=float, default=0.25, help="[s] stop streaming without a new target")
  parser.add_argument("--max-lead", type=float, default=0.20, help="[rad] largest target - measured joint error")
  parser.add_argument("--state-port", type=int, default=5621)
  parser.add_argument("--target-port", type=int, default=5622)
  parser.add_argument("--control-port", type=int, default=5623)
  args = parser.parse_args()
  rclpy.init()
  node = Bridge(args)
  node.get_logger().info("arm bridge on %s: %s" % (args.namespace, "MOTION ALLOWED" if args.allow_motion else "read-only"))
  executor = MultiThreadedExecutor(num_threads=4)
  executor.add_node(node)
  try:
    executor.spin()
  except KeyboardInterrupt:
    pass
  finally:
    if node.armed:
      node._control("disarm")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
  main()
