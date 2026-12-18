"""Steerable grasp policy v2 on the robot: a numpy port of ``tpg.rl.task_v2`` (finger set and grip command).

``export`` (needs torch) turns a v2 rsl_rl checkpoint into an ``.npz``; ``PolicyV2`` runs it and ``GraspCoreV2``
is the per-tick controller, the v2 counterpart of ``tpg.deploy.grasp_core.GraspCore``:

* ``reset(q_arm, q_hand, targets_w, normals_w, fingers, grip)``: ``fingers`` names the three fingers (thumb first,
  then two of 2..5, in the order of the targets), ``grip`` in [0.15, 1] is the commanded grip strength. The two
  unused fingers hold the pose they have at the reset (their tuck pose) within ``tuck_range``.
* ``step(q_arm, q_hand, contact5, effort20)``: ``contact5`` the five fingers' contact flags (thumb..little),
  ``effort20`` the hand joints' |effort| as a share of their limits (motor current on the robot, actuator force in
  simulation). Returns (arm position target (n_arm,), hand position target (20,)).

The last six outputs depend on the NPZ metadata. Legacy policies (missing ``arm_action`` or ``joint``) command xArm
joint velocity residuals, disabled on RB. With ``arm_action=palm_twist_v1``, they command linear and angular velocity
at the origin of right_palm_link in its current local axes. All robots (xarm6, rb7, rb8, rb13) use the same actor
and solve for their own active joints after adding the scripted vertical lift. Explicit ``arm_residual=False``
zeros the residuals and their observation history in both modes.

  uv run python -m tpg.deploy.grasp_core_v2 <model.pt> --out deploy/policy/<name>.npz --env-file logs/v2_<run>.env
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from tpg.deploy import arm_kin
from tpg.deploy.grasp_core import GraspParams, _dls, lift_twist
from tpg.robot import xarm6_wuji as rw

N_HAND, N_ARM = 20, 6  # Actor output widths, independent of the number of active joints.
PALM_TWIST = "palm_twist_v1"
FLEXION = np.array([0, 2, 3])  # joints 1, 3, 4 of a finger (joint 2 is abduction)


def _arm_action(meta: dict) -> str:
  """The shape alone cannot distinguish a joint policy from a Cartesian policy."""
  mode = meta.get("arm_action", "joint")
  if mode == "joint":
    return mode
  if mode != PALM_TWIST:
    raise ValueError(f"unknown arm_action {mode!r}")
  if meta.get("v2") is not True or meta.get("effort_obs") is not True:
    raise ValueError("palm_twist_v1 requires a v2 policy with effort_obs (254 inputs)")
  for name in ("palm_linear_scale", "palm_angular_scale"):
    value = meta.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
      raise ValueError(f"{name} must be a finite positive number, got {value!r}")
  return mode


class PolicyV2:
  """Actor MLP (any depth, ELU) with its observation normaliser."""

  def __init__(self, path: Path | str):
    data = np.load(path)
    n = sum(1 for k in data.files if k.startswith("w"))
    self.weights = [data[f"w{i}"] for i in range(n)]
    self.biases = [data[f"b{i}"] for i in range(n)]
    self.mean, self.std, self.eps = data["obs_mean"], data["obs_std"], float(data["obs_eps"])
    self.meta = json.loads(str(data["meta"]))
    if not self.meta.get("v2"):
      raise ValueError(f"{path}: not a v2 policy")
    self.arm_action = _arm_action(self.meta)
    self.effort_obs = bool(self.meta["effort_obs"])
    step = 2 * N_HAND + (N_HAND + N_ARM) + 5 + 1 + 45 + 5 + (5 if self.effort_obs else 0)
    if self.weights[0].shape[1] != 2 * step or self.weights[-1].shape[0] != N_HAND + N_ARM:
      raise ValueError(f"{path}: unexpected policy shape {self.weights[0].shape} / {self.weights[-1].shape}")

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    x = (np.asarray(obs, dtype=np.float64) - self.mean) / (self.std + self.eps)
    last = len(self.weights) - 1
    for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
      x = w @ x + b
      if i < last:
        x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))  # ELU
    return x


class History:
  """Observation terms stacked over two steps (oldest first), concatenated term by term, as mjlab does with
  ``history_length=2``; the reset observation fills both steps."""

  def __init__(self):
    self._terms: list[list[np.ndarray]] | None = None

  def reset(self, terms) -> np.ndarray:
    self._terms = [[np.asarray(t, float).copy(), np.asarray(t, float).copy()] for t in terms]
    return self.vector()

  def push(self, terms) -> np.ndarray:
    for hist, new in zip(self._terms, terms, strict=True):
      hist[0], hist[1] = hist[1], np.asarray(new, float).copy()
    return self.vector()

  def vector(self) -> np.ndarray:
    return np.concatenate([x for hist in self._terms for x in hist])


def finger_effort(effort20: np.ndarray) -> np.ndarray:
  """(5,) largest flexion-joint |effort| share of each finger (``GraspTaskV2.finger_effort``)."""
  return np.abs(np.asarray(effort20, float)).reshape(5, 4)[:, FLEXION].max(axis=1)


def support_target_m(mode: str, mm: float | None) -> float:
  if mm is None:
    return .002
  if mode != "support" or not 0 <= mm <= 12:
    raise ValueError("v2_support_mm requires support mode and a finite value in [0, 12] mm")
  return float(mm) * .001


def _support_delta(J, normal, up, lead, damping, target_m=.002):
  """Simulation experiment: reduce downward fingertip lead while preserving first-order normal pressure."""
  length = np.linalg.norm(normal)
  if not np.isfinite(length) or length < 1e-8:
    return np.zeros_like(lead)
  n = normal / length
  tangent = up - n * (n @ up)
  magnitude = np.linalg.norm(tangent)
  if magnitude < .2:  # little vertical support available on a nearly horizontal face
    return np.zeros_like(lead)
  u = tangent / magnitude
  error = target_m - u @ (J @ lead)
  if error <= 0:
    return np.zeros_like(lead)
  # Constrain the correction to the null space of normal displacement. Scaling the whole
  # correction preserves this constraint even if one joint reaches its per-tick cap.
  row = n @ J
  norm2 = row @ row
  if norm2 > 1e-16:
    J = J - np.outer(J @ row, row) / norm2
  delta = _dls(J, u * (.15 * error), damping)
  return delta * (.015 / max(.015, np.max(np.abs(delta))))


class GraspCoreV2:
  def __init__(self, params: GraspParams, policy: PolicyV2 | None, *, effort_obs: bool | None = None,
               tuck_gain: float | None = None, tuck_range: float | None = None, robot: str | arm_kin.ArmKin | None = None,
               arm_residual: bool | None = None, v2_lift_hand: str = "policy", v2_support_mm: float | None = None):
    if v2_lift_hand not in ("policy", "hold", "palm", "support"):
      raise ValueError("v2_lift_hand must be policy, hold, palm or support")
    self.v2_lift_hand = v2_lift_hand
    self._support_target_m = support_target_m(v2_lift_hand, v2_support_mm)
    self.p = params
    self.policy = policy
    meta = getattr(policy, "meta", {})
    self.arm_action = _arm_action(meta)
    self.effort_obs = bool(meta.get("effort_obs", False)) if effort_obs is None else effort_obs
    self.tuck_gain = float(meta.get("tuck_gain", 5.0)) if tuck_gain is None else tuck_gain
    self.tuck_range = float(meta.get("tuck_range", 0.15)) if tuck_range is None else tuck_range
    self.kin = robot if isinstance(robot, arm_kin.ArmKin) else arm_kin.load(robot)
    palm_twist = self.arm_action == PALM_TWIST
    self.arm_residual = (palm_twist or self.kin.is_xarm) if arm_residual is None else bool(arm_residual)
    if palm_twist:
      if not self.effort_obs:
        raise ValueError("palm_twist_v1 requires effort_obs")
      self.palm_linear_scale = meta["palm_linear_scale"]
      self.palm_angular_scale = meta["palm_angular_scale"]
      if self.arm_residual and (not np.isfinite(params.lift_w_rot) or params.lift_w_rot <= 0):
        raise ValueError("palm_twist_v1 requires a finite positive lift_w_rot")
    elif self.arm_residual and self.kin.n_arm != N_ARM:
      raise ValueError(f"{self.kin.robot}: the policy's {N_ARM} arm residuals do not map onto {self.kin.n_arm} joints")
    self.model = self.kin.model
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.n_arm = self.kin.n_arm
    self.arm_adr, self.hand_adr, self.arm_dofs = self.kin.arm_adr, self.kin.hand_adr, self.kin.arm_dofs
    self.up = self.kin.up
    dof = lambda names: np.array([m.jnt_dofadr[m.joint(n).id] for n in names])  # noqa: E731
    self.dofs5 = [dof(rw.joints_of((f,))) for f in rw.FINGERS]
    # The reach_v1 finger datasets were solved for the tip ends (no ``pad_misalignment``).
    self.sites5 = [m.site(s).id for s in rw.tips_of(rw.FINGERS)]
    self.bodies5 = [m.body(f"right_finger{f}_link4").id for f in rw.FINGERS]
    self.palm = m.site(rw.PALM_SITE).id
    self.palm_body = m.body(rw.PALM_BODY).id
    self.hand_lower, self.hand_upper = rw.hand_soft_limits()
    self.arm_lower, self.arm_upper = self.kin.arm_lower, self.kin.arm_upper
    act = rw.hand_actuator_params()
    kp = np.asarray(act["kp_nominal" if params.vendor_hand else "kp"], float)[:N_HAND]
    self.hand_lead = np.minimum(params.finger_lead_fraction * np.asarray(act["forcerange"], float)[:N_HAND] / kp,
                                params.finger_lead)
    self.hist = History()
    self.active = False

  # -- kinematics --------------------------------------------------------------------------------
  def _forward(self, q_arm, q_hand) -> None:
    self.data.qpos[self.arm_adr] = q_arm
    self.data.qpos[self.hand_adr] = q_hand
    mujoco.mj_kinematics(self.model, self.data)
    mujoco.mj_comPos(self.model, self.data)

  def palm_pos(self) -> np.ndarray:
    return self.data.site_xpos[self.palm].copy()

  def _palm_R(self) -> np.ndarray:
    return self.data.site_xmat[self.palm].reshape(3, 3)

  def height(self) -> float:
    """Palm height along the world's vertical (model frame units)."""
    return float(self.palm_pos() @ self.up)

  def rise(self) -> float:
    """Palm rise since the lift stage began."""
    return self.height() - self.lift_palm_z0

  def slot_tips(self) -> np.ndarray:
    return np.stack([self.data.site_xpos[self.sites5[f - 1]] for f in self.fingers])

  # -- episode -----------------------------------------------------------------------------------
  def reset(self, q_arm, q_hand, targets_w, normals_w, fingers=(1, 2, 3), grip: float = 0.7) -> None:
    fingers = tuple(int(f) for f in fingers)
    if len(fingers) != 3 or fingers[0] != 1 or len(set(fingers)) != 3 or not set(fingers) <= set(rw.FINGERS):
      raise ValueError(f"fingers must be the thumb and two of 2..5, got {fingers}")
    self.fingers = fingers
    self.mask = np.zeros(5, dtype=bool)
    self.mask[np.array(fingers) - 1] = True
    self.used = np.repeat(self.mask, 4)
    self.grip = float(np.clip(grip, 0.0, 1.0))
    self.q_arm_target = np.asarray(q_arm, float).copy()
    self.q_hand_target = np.asarray(q_hand, float).copy()
    self.tuck = self.q_hand_target.copy()
    self._lift_hand_command = self._palm_contacts = None
    self.targets, self.normals = np.asarray(targets_w, float), np.asarray(normals_w, float)
    self.stage, self.stage_time, self.lift_time, self.lift_palm_z0 = 0, 0.0, 0.0, 0.0
    self.contact = np.zeros(3, dtype=bool)  # of the three slots
    self.q_prev = self.q_hand_target.copy()
    self.raw = np.zeros(N_HAND + N_ARM)
    self._forward(self.q_arm_target, self.q_hand_target)
    self._obs0 = None
    self.active = True

  def _terms(self, q_hand, hand_vel, contact_obs5, effort20):
    R = self._palm_R()
    palm = self.palm_pos()
    goals = np.zeros((5, 9))
    tips = self.slot_tips()
    for k, f in enumerate(self.fingers):
      goals[f - 1] = np.concatenate([(self.targets[k] - palm) @ R, self.normals[k] @ R, (self.targets[k] - tips[k]) @ R])
    terms = [q_hand, hand_vel, self.raw, self.mask.astype(float), [self.grip], goals.ravel(),
             np.asarray(contact_obs5, float)]
    if self.effort_obs:
      terms.append(finger_effort(effort20))
    return terms

  def lifting(self) -> bool:
    return self.stage == 1 and self.lift_time >= self.p.lift_delay

  def lift_done(self) -> bool:
    return self.stage == 1 and self.rise() >= self.p.lift_height

  def step(self, q_arm, q_hand, contact5, effort20, *, contact_obs5=None, allow_lift: bool = True,
           lift_contact_slots=None):
    """One control tick (see the module docstring). ``contact_obs5``: the flags the policy sees, if they differ
    from those that drive the finger controller (``contact5``). Optional ``lift_contact_slots`` supplies the
    three target-qualified contacts for lift entry only, requiring the thumb in slot zero."""
    p = self.p
    q_arm, q_hand = np.asarray(q_arm, float), np.asarray(q_hand, float)
    contact5 = np.asarray(contact5, dtype=bool)
    contact_obs5 = contact5 if contact_obs5 is None else np.asarray(contact_obs5, dtype=bool)
    self._forward(q_arm, q_hand)

    if self._obs0 is None:  # the reset observation: no step has been taken yet
      self._obs0 = self.hist.reset(self._terms(q_hand, np.zeros(N_HAND), np.zeros(5), effort20))
      obs = self._obs0
    else:
      self.contact = contact5[np.array(self.fingers) - 1]
      hand_vel = (q_hand - self.q_prev) / p.dt
      self.q_prev = q_hand.copy()
      self.stage_time += p.dt
      lift_contacts = self.contact if lift_contact_slots is None else np.asarray(lift_contact_slots, bool)
      n = int(lift_contacts.sum())
      ready = n == 3 or (self.stage_time >= p.two_contact_timeout and n >= 2)
      if self.stage == 0 and allow_lift and ready and (lift_contact_slots is None or lift_contacts[0]):
        if self.v2_lift_hand == "palm":
          # Fixed data in the measured frame at entry, before the lift delay starts.
          R = self._palm_R()
          self._palm_contacts = ((self.targets - self.palm_pos()) @ R, self.normals @ R)
        self.stage, self.stage_time = 1, 0.0
        self.lift_palm_z0 = self.height()
      if self._palm_contacts is not None:
        local, normals = self._palm_contacts
        R = self._palm_R()
        self.targets = local @ R.T + self.palm_pos()
        self.normals = normals @ R.T
      self.lift_time = self.lift_time + p.dt if self.stage == 1 else 0.0
      obs = self.hist.push(self._terms(q_hand, hand_vel, contact_obs5, effort20))

    action = self.policy(obs) if self.policy is not None else np.zeros(N_HAND + N_ARM)
    self.raw = np.clip(action, -1.0, 1.0)
    if not self.arm_residual:  # also what the next observation reports as the previous action
      self.raw[N_HAND:] = 0.0

    # Fingers in use: guidance field to their contacts, a gentle press once in contact; the others are pulled back
    # to their tuck pose. Plus the policy's residuals.
    tips = self.slot_tips()
    delta = self.targets - tips
    dist = np.linalg.norm(delta, axis=1, keepdims=True)
    lin = p.gvf_speed * np.minimum(dist / p.gvf_decay_dist, 1.0) * delta / np.maximum(dist, 1e-6)
    pads = np.stack([self.data.site_xmat[self.sites5[f - 1]].reshape(3, 3)[:, 0] for f in self.fingers])
    ang = p.gvf_rot_gain * np.cross(pads, -self.normals)
    v_des = np.where(self.contact[:, None], -p.press_speed * self.normals, lin)
    jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
    support = [] if self.v2_lift_hand == "support" and self.stage == 1 else None
    v_hand = self.tuck_gain * (self.tuck - self.q_hand_target)
    for k, f in enumerate(self.fingers):
      mujoco.mj_jac(self.model, self.data, jacp, jacr, tips[k], self.bodies5[f - 1])
      dofs = self.dofs5[f - 1]
      J, des = jacp[:, dofs], v_des[k]
      if support is not None and self.contact[k]:
        support.append((slice(4 * (f - 1), 4 * f), J, self.normals[k]))
      if p.closing_w_rot > 0.0:
        J = np.vstack([J, p.closing_w_rot * jacr[:, dofs]])
        des = np.concatenate([des, p.closing_w_rot * ang[k]])
      v_hand[4 * (f - 1) : 4 * f] = _dls(J, des, p.ik_damping)
    v_hand = v_hand + p.finger_scale * self.raw[:N_HAND]
    rising = self.lifting() and self.rise() < p.lift_height
    if self.v2_lift_hand == "hold" and rising and self._lift_hand_command is None:
      # Preserve the previous sent target, even when the lead clamp intervenes on a later tick.
      self._lift_hand_command = self.q_hand_target.copy()
    target = self.q_hand_target + v_hand * p.dt if self._lift_hand_command is None else self._lift_hand_command
    if support:
      for joints, J, normal in support:
        target[joints] += _support_delta(J, normal, self.up, target[joints] - q_hand[joints], p.ik_damping,
                                        self._support_target_m)
    target = np.clip(target, q_hand - self.hand_lead, q_hand + self.hand_lead)
    target = np.where(self.used, target, np.clip(target, self.tuck - self.tuck_range, self.tuck + self.tuck_range))
    self.q_hand_target = np.clip(target, self.hand_lower, self.hand_upper)

    # The palm site is at the body origin. Both velocities rotate into model axes at that same point.
    mujoco.mj_jac(self.model, self.data, jacp, jacr, self.palm_pos(), self.palm_body)
    v = (p.lift_speed if rising else 0.0) * self.up
    omega = np.zeros(3)
    if self.arm_residual and self.arm_action == PALM_TWIST:
      R = self.data.xmat[self.palm_body].reshape(3, 3)
      v += R @ (self.palm_linear_scale * self.raw[N_HAND:N_HAND + 3])
      omega = R @ (self.palm_angular_scale * self.raw[N_HAND + 3:])
    v_arm = lift_twist(jacp[:, self.arm_dofs], jacr[:, self.arm_dofs], v, omega, p)
    if self.arm_residual and self.arm_action == "joint":
      v_arm = v_arm + p.arm_scale * self.raw[N_HAND:]
    target = np.clip(self.q_arm_target + v_arm * p.dt, q_arm - p.arm_lead, q_arm + p.arm_lead)
    self.q_arm_target = np.clip(target, self.arm_lower, self.arm_upper)
    return self.q_arm_target.copy(), self.q_hand_target.copy()


# ------------------------------------------------------------------------------------------
# Export
# ------------------------------------------------------------------------------------------


def _read_env(path: Path | None) -> dict[str, str]:
  if path is None:
    return {}
  return dict(line.strip().split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def _check_training_action(checkpoint: Path, meta: dict) -> None:
  """Cross-check the action saved by mjlab, when the original run directory is available."""
  mode = _arm_action(meta)
  path = checkpoint.parent / "params" / "env.yaml"
  if not path.is_file():
    return
  import yaml

  # mjlab serializes Python objects elsewhere in this file. Compose nodes without constructing
  # any of those objects and read only scalar fields under actions.grasp.
  node = yaml.compose(path.read_text(), Loader=yaml.BaseLoader)
  for key in ("actions", "grasp"):
    if not isinstance(node, yaml.MappingNode):
      raise ValueError(f"{path}: expected actions.grasp mapping")
    matches = [value for name, value in node.value if name.value == key]
    if len(matches) != 1:
      raise ValueError(f"{path}: expected one {key} mapping")
    node = matches[0]
  if not isinstance(node, yaml.MappingNode):
    raise ValueError(f"{path}: expected actions.grasp mapping")

  def scalar(key, default=None):
    matches = [value for name, value in node.value if name.value == key]
    if not matches and default is not None:
      return default
    if len(matches) != 1 or not isinstance(matches[0], yaml.ScalarNode):
      raise ValueError(f"{path}: expected one scalar actions.grasp.{key}")
    return matches[0].value

  # Pre-Cartesian configs do not contain palm_twist.
  saved = scalar("palm_twist", "false").lower()
  if saved != str(mode == PALM_TWIST).lower():
    raise ValueError(f"{path}: palm_twist={saved} conflicts with {mode}, check --env-file")
  if mode == PALM_TWIST:
    expected = dict(palm_linear_scale=meta["palm_linear_scale"], palm_angular_scale=meta["palm_angular_scale"],
                    lift_w_rot=GraspParams.lift_w_rot, lift_damping=GraspParams.lift_damping)
    for key, value in expected.items():
      if float(scalar(key)) != value:
        raise ValueError(f"{path}: {key} differs from export value {value}, check --env-file and controller settings")


def export(checkpoint: Path, out: Path, meta: dict) -> None:
  import torch

  _check_training_action(checkpoint, meta)
  sd = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
  layers = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
  arrays = {}
  for i, k in enumerate(layers):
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
  parser.add_argument("--env-file", type=Path, default=None, help="logs/v2_<run>.env of the training run")
  args = parser.parse_args()
  env = _read_env(args.env_file)
  f = lambda k, d: float(env.get(k, d))  # noqa: E731
  palm_twist = f("TPG_PALM_TWIST", 0.0) > 0
  meta = {
    "v2": True,
    "finger_scale": f("TPG_FINGER_SCALE", 5.0 if palm_twist else 1.0),
    "lift_delay": f("TPG_LIFT_DELAY", 0.0 if palm_twist else 0.4),
    "finger_lead": f("TPG_FINGER_LEAD", 0.30),
    "finger_lead_fraction": f("TPG_LEAD_FRACTION", 0.8),
    "vendor_hand": f("TPG_VENDOR_HAND", 0.0) > 0,
    "effort_obs": f("TPG_EFFORT_OBS", float(palm_twist)) > 0,
    "tuck_range": f("TPG_TUCK_RANGE", 0.15),
    "tuck_gain": 5.0,
    "grip_max": f("TPG_GRIP_MAX", 1.0),
    "grip_range": [0.15, 1.0] if f("TPG_GRIP_CMD", 0.0) > 0 else [0.7, 0.7],
    "train_env": env,
  }
  if palm_twist:
    if f("TPG_LIFT_W_ROT", GraspParams.lift_w_rot) != GraspParams.lift_w_rot:
      raise ValueError(f"palm_twist_v1 export requires TPG_LIFT_W_ROT={GraspParams.lift_w_rot}")
    meta.update(arm_action=PALM_TWIST, palm_linear_scale=f("TPG_PALM_LINEAR_SCALE", 0.03),
                palm_angular_scale=f("TPG_PALM_ANGULAR_SCALE", 0.3), press_speed=f("TPG_PRESS_SPEED", 0.01))
  export(args.checkpoint, args.out, meta)
  print(f"wrote {args.out}: {json.dumps({k: v for k, v in meta.items() if k != 'train_env'})}")


if __name__ == "__main__":
  main()
