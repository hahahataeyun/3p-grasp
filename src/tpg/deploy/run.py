"""Run the grasp pipeline on the real robot (robot PC only).

Default is a PREVIEW: the arm and hand are read once, the tracker is listened to, and the reach
is rolled out kinematically on the live object pose. Nothing moves. Add ``--execute`` to move:
it starts at once, without a keyboard prompt, so a person holding the E-stop must be at the robot.

  $PY -m tpg.deploy.run --object lemon                       # preview
  $PY -m tpg.deploy.run --object lemon --execute --stop-after reach
  $PY -m tpg.deploy.run --object lemon --execute --stop-after close
  $PY -m tpg.deploy.run --object lemon --execute             # reach, close, lift, hold, place
"""

from __future__ import annotations

import argparse
import builtins
import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from tpg.deploy import real_backend as rb
from tpg.deploy.pipeline import STAGES, Pipeline, RunConfig
from tpg.deploy.policy import NumpyPolicy
from tpg.deploy.safety import SafetyConfig
from tpg.objects import ycb

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POLICY = ROOT / "deploy" / "policy" / "b2_d04_hold5_s1_999.npz"


def _latest_session() -> str:
  sessions = sorted(p.name for p in rb.CAM_PARAM.iterdir() if (rb.HANDEYE / p.name).is_dir())
  if not sessions:
    raise FileNotFoundError("no camera calibration session with a hand-eye result")
  return sessions[-1]


class _NullBackend:
  """Placeholder while the controllers are built ahead of the robot being ready."""

  def fault(self):
    return None


def _confirm(question: str) -> bool:
  return input(f"{question} Type 'yes' to continue: ").strip().lower() == "yes"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--object", required=True, help="processed object name (assets/objects/lab/<name>)")
  parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
  parser.add_argument("--no-policy", action="store_true", help="model-based closing only (zero residuals)")
  parser.add_argument("--handle-policy", type=Path, default=None,
                      help="policy for handles of standing objects (the jug), e.g. deploy/policy/r11_jug.npz")
  parser.add_argument("--execute", action="store_true", help="move the robot (default: preview only)")
  parser.add_argument("--stop-after", choices=STAGES, default="lift")
  parser.add_argument("--confirm-close", action="store_true", help="ask on the keyboard before closing the fingers")
  parser.add_argument("--no-place", action="store_true", help="after the hold, keep holding instead of placing")
  parser.add_argument("--speed-scale", type=float, default=0.5, help="reaching speed relative to simulation")
  parser.add_argument("--hand-speed-scale", type=float, default=None, help="finger speed while reaching (default: --speed-scale)")
  parser.add_argument("--approach", choices=("auto", "top", "side"), default="auto", help="reach direction")
  parser.add_argument("--lift-speed", type=float, default=None, help="scripted lift speed [m/s] (default: 0.15, as trained)")
  parser.add_argument("--anchor", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                      help="grasp anchor in the object (mesh) frame [m]; default: the centre of mass")
  parser.add_argument("--anchor-sigma", type=float, default=0.03, help="[m] extent of the preferred region")
  parser.add_argument("--arm", choices=("ros", "sdk"), default="ros", help="ros: through deploy/run.sh bridge")
  parser.add_argument("--arm-ip", default=os.environ.get("TPG_ARM_IP"), help="only with --arm sdk (default: $TPG_ARM_IP)")
  parser.add_argument("--bridge-ports", type=int, nargs=3, default=[5621, 5622, 5623], help="state target control")
  parser.add_argument("--no-hand", action="store_true", help="do not open the hand (plumbing tests)")
  parser.add_argument("--endpoint", default="tcp://127.0.0.1:5591", help="live tracker ZMQ endpoint")
  parser.add_argument("--calib-session", default=None, help="camera calibration session (default: newest)")
  parser.add_argument("--c2r", type=Path, default=None, help="C2R.npy (default: hand-eye result of the session)")
  parser.add_argument("--table-z", type=float, default=0.0085,
                      help="table top in the arm base frame [m] (rig value; checked against the tracked object)")
  parser.add_argument("--effort-limit", type=float, default=1.0, help="hand current limit [A]")
  parser.add_argument("--effort-threshold", type=float, default=0.35, help="contact: fraction of the limit")
  parser.add_argument("--pad-max", type=float, default=70.0, help="handoff pad-angle gate [deg]")
  parser.add_argument("--guards", choices=("essential", "full"), default="essential",
                      help="full adds the current / torque guards and the stop after a long hold")
  parser.add_argument("--no-record", action="store_true", help="do not record the cameras during an executed run")
  parser.add_argument("--record-root", default="tpg-3point", help="capture root (Paradex protocol)")
  parser.add_argument("--record-serials", default=os.environ.get("TPG_RECORD_SERIALS", ""),
                      help="comma-separated camera serials to record (default: $TPG_RECORD_SERIALS)")
  parser.add_argument("--wait-pose", type=float, default=10.0, help="seconds to wait for a first tracker pose")
  parser.add_argument("--log-dir", type=Path, default=ROOT.parent / "logs")
  args = parser.parse_args()

  t_start = time.monotonic()
  plain_print = builtins.print

  def print(*parts, **kw):  # noqa: A001  (every line carries the time since the command started)
    plain_print(f"[{time.monotonic() - t_start:5.1f}s]", *parts, **kw, flush=True)

  asset = ycb.load(args.object)
  policy = None if args.no_policy else NumpyPolicy(args.policy)
  handle_policy = NumpyPolicy(args.handle_policy) if args.handle_policy and not args.no_policy else None
  session = args.calib_session or _latest_session()
  c2r_path = args.c2r or rb.find_c2r(session)
  print(f"[cfg] object={asset.name} policy={'none' if policy is None else args.policy.name} "
        f"calibration={session} C2R={c2r_path}")
  if policy is not None:
    print(f"[cfg] policy settings: {policy.meta}")

  tracker = rb.TrackerClient(args.endpoint, asset.name, rb.load_c2r(c2r_path), session)
  t0 = time.monotonic()
  T = None
  while time.monotonic() - t0 < args.wait_pose:
    T, age = tracker.latest()
    if T is not None and age < 0.5:
      break
    time.sleep(0.1)
  if T is None:
    print(f"[tracker] no valid pose for '{asset.name}' within {args.wait_pose:.0f} s "
          f"(messages {tracker.counts}, last status '{tracker.last_status}'). Is live_tracker.sh running "
          f"with this object and calibration session?")
    tracker.close()
    return
  verts = np.asarray(asset.mesh().vertices)
  low = float((verts @ T[:3, :3].T + T[:3, 3])[:, 2].min())
  centre = (0.5 * (asset.bbox_min + asset.bbox_max)) @ T[:3, :3].T + T[:3, 3]
  print(f"[tracker] pose age {1e3 * age:.0f} ms; object centre in the arm base frame "
        f"{np.round(centre, 3).tolist()} m; lowest point z = {1e3 * low:.1f} mm")
  # The table height is the rig's measured value, never taken from the tracker alone: an estimate
  # 6 mm too low was part of the table-press incident of the existing deployment. The tracked
  # object's lowest point is a cross-check, and the higher of the two is used.
  if abs(low - args.table_z) > 0.015:
    print(f"[abort] the tracked object's lowest point ({1e3 * low:.1f} mm) and the table height "
          f"({1e3 * args.table_z:.1f} mm) differ by more than 15 mm. Check the calibration session, C2R and "
          "--table-z before going on.")
    tracker.close()
    return
  table_z = max(args.table_z, low)
  print(f"[cfg] table top {1e3 * table_z:.1f} mm in the arm base frame (rig {1e3 * args.table_z:.1f} mm, "
        f"object lowest point {1e3 * low:.1f} mm)")
  if not 0.15 < np.linalg.norm(centre[:2]) < 0.75:
    print("[abort] the object is outside the expected workspace. Check the calibration session and C2R.")
    tracker.close()
    return

  cfg = RunConfig(
    stop_after=args.stop_after,
    speed_scale=args.speed_scale,
    hand_speed_scale=args.hand_speed_scale,
    lift_speed=args.lift_speed,
    approach=args.approach,
    table_z=table_z,
    place=not args.no_place,
    handoff_pad_max_deg=args.pad_max,
    safety=SafetyConfig(level=args.guards),
  )
  if not args.execute:
    cfg = RunConfig(**{**cfg.__dict__, "stop_after": "reach"})  # nothing to close on without physics
  else:
    print(f"[run] EXECUTE on the real robot up to '{args.stop_after}' at speed scale {args.speed_scale}")

  # Camera recording through the Paradex capture protocol (the recorder of the existing Wuji
  # deployment, used as it is): videos stay on the capture PCs, timestamps / calibration go to
  # shared_data/capture/<root>/<object>/<index>/. Uploading the videos to the NAS is a separate step.
  rec = None
  if args.execute and not args.no_record:
    import sys

    sys.path.insert(0, str(rb.WUJI_APP))
    from wdeploy.paradex_client import ParadexRecorder

    rec = ParadexRecorder(args.record_serials.split(","), root=args.record_root, name=asset.name)

  # Everything that takes seconds runs side by side: the recorder (camera pipelines restart and
  # are validated), the hand (connect, enable, ramp to the open posture) and building the
  # controllers. Done one after the other this took about 50 s before the arm moved.
  rec_state: dict = {}

  def start_recording() -> None:
    try:
      info = rec.init()
      print(f"[rec] recorder ready: cameras {info['serials']} on {info['pcs']}")
      rec_state["info"] = rec.start()
    except Exception as exc:  # noqa: BLE001
      rec_state["error"] = exc

  rec_thread = None
  if rec is not None:
    rec_thread = threading.Thread(target=start_recording, daemon=True)
    rec_thread.start()
  built: dict = {}

  def build_pipeline() -> None:
    built["args"] = (asset, policy, cfg)
    built["warm"] = Pipeline(_NullBackend(), asset, policy, cfg, log=lambda *_: None, handle_policy=handle_policy)  # loads meshes, hulls, QP

  build_thread = threading.Thread(target=build_pipeline, daemon=True)
  build_thread.start()

  world = None
  try:
    arm = rb.RosArm(*args.bridge_ports) if args.arm == "ros" else rb.SdkArm(args.arm_ip)
    world = rb.RealWorld(arm=arm, tracker=tracker, execute=args.execute, effort_limit_a=args.effort_limit,
                         use_hand=not args.no_hand)
    world.prepare_hand()
    build_thread.join()
    if rec_thread is not None:
      rec_thread.join()
      if "error" in rec_state:
        raise RuntimeError(f"camera recorder could not start ({rec_state['error']}); fix the capture system "
                           "or run with --no-record")
  except Exception as exc:  # noqa: BLE001  (nothing has been commanded to the arm yet)
    print(f"[abort] could not get the robot ready: {exc}")
    if rec is not None:
      if rec_thread is not None:
        rec_thread.join(timeout=30.0)
      try:
        rec.stop()
      except Exception:  # noqa: BLE001
        pass
      rec.end()
    if world is not None:
      world.close()
    else:
      tracker.close()
    return
  confirm = _confirm if args.execute and args.confirm_close else None
  pipe = built["warm"]
  if args.anchor is not None:
    pipe.reach.set_anchor(np.asarray(args.anchor, dtype=float), args.anchor_sigma)
    print(f"[cfg] grasp anchor {np.round(args.anchor, 3).tolist()} m (object frame), sigma {1e3 * args.anchor_sigma:.0f} mm")
  pipe.b, pipe.log, pipe.safety.log, pipe.confirm = world, print, print, confirm
  pipe.detector.effort_threshold = args.effort_threshold
  result = {}
  try:
    if rec is not None:
      info = rec_state["info"]
      print(f"[rec] RECORDING {info['rel']} -> {info['shared_path']}; waiting for the tracker stream to resume")
      t_end = time.monotonic() + 20.0
      while time.monotonic() < t_end:
        T_now, age_now = tracker.latest()
        if T_now is not None and age_now < 0.3:
          break
        time.sleep(0.05)
      else:
        raise RuntimeError("the tracker did not come back within 20 s of the recording start")
      print("[rec] tracker stream is back")
    result = pipe.run()
    print(f"[result] {result}")
    if args.execute and result.get("outcome") == "lifted" and args.no_place:
      print("[hold] holding the object for 15 s; the hand releases when this ends, support the object")
      time.sleep(15.0)
  except RuntimeError as exc:
    print(f"[abort] {exc}")
  finally:
    args.log_dir.mkdir(parents=True, exist_ok=True)
    stem = args.log_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{asset.name}_{'exec' if args.execute else 'preview'}"
    np.savez_compressed(f"{stem}.npz", **pipe.log_arrays())
    Path(f"{stem}.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                 "result": {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                                            for k, v in result.items()},
                                                 "tracker": tracker.counts}, indent=2))
    print(f"[log] {stem}.npz")
    if rec is not None:
      try:
        if rec.started:
          rec.stop()
          dest = Path(rec.info["shared_path"]) / "tpg_deploy"
          dest.mkdir(parents=True, exist_ok=True)
          for suffix in (".npz", ".json"):
            shutil.copy2(f"{stem}{suffix}", dest)
          print(f"[rec] recording stopped: {rec.info['shared_path']} (run log copied to {dest.name}/)")
      except Exception as exc:  # noqa: BLE001
        print(f"[rec] !! stopping the recording failed: {exc!r}")
      rec.end()
    world.close()


if __name__ == "__main__":
  main()
