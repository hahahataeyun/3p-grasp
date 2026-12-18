import mujoco
import numpy as np
import pinocchio as pin
import pytest

from tpg.robot import xarm6_wuji as rw


@pytest.fixture(scope="module")
def model():
  return rw.compile_model()


def test_structure(model):
  assert model.nq == 26 and model.nu == 26
  names = [model.joint(i).name for i in range(model.njnt)]
  assert tuple(names) == rw.ARM_JOINTS + rw.HAND_JOINTS
  assert tuple(model.actuator(i).name for i in range(model.nu)) == rw.ARM_JOINTS + rw.HAND_JOINTS
  for site in rw.TIP_SITES:
    assert model.site(site).id >= 0


def test_hand_fk_matches_calibrated_urdf(model):
  """Fingertip positions in the flange frame agree with the screw-mount URDF."""
  urdf = pin.buildModelFromUrdf(str(rw.HAND_URDF))
  udata = urdf.createData()
  data = mujoco.MjData(model)
  rng = np.random.default_rng(0)
  hand_adr = rw.joint_qpos_adr(model, rw.HAND_JOINTS)
  arm_adr = rw.joint_qpos_adr(model, rw.ARM_JOINTS)
  flange = model.site("flange_site").id
  worst = 0.0
  for _ in range(50):
    lo, hi = model.jnt_range[6:].T
    q_hand = rng.uniform(lo, hi)
    data.qpos[arm_adr] = rng.uniform(-1.0, 1.0, 6)
    data.qpos[hand_adr] = q_hand
    mujoco.mj_kinematics(model, data)
    R = data.site_xmat[flange].reshape(3, 3)
    p = data.site_xpos[flange]

    q_pin = np.zeros(urdf.nq)
    for name, q in zip(rw.HAND_JOINTS, q_hand, strict=True):
      q_pin[urdf.joints[urdf.getJointId(name)].idx_q] = q
    pin.forwardKinematics(urdf, udata, q_pin)
    pin.updateFramePlacements(urdf, udata)
    for f in range(1, 6):
      tip_mj = R.T @ (data.site_xpos[model.site(f"right_finger{f}_tip").id] - p)
      tip_urdf = udata.oMf[urdf.getFrameId(f"right_finger{f}_tip_link")].translation
      worst = max(worst, float(np.linalg.norm(tip_mj - tip_urdf)))
  assert worst < 5e-4, f"fingertip FK differs from the calibrated URDF by {worst * 1e3:.3f} mm"


def test_joint_limits_follow_urdf(model):
  cal = rw.hand_calibration()
  for name in rw.HAND_JOINTS:
    np.testing.assert_allclose(model.joint(name).range, cal.joint_range[name])


def test_holds_pose_under_gravity(model):
  """Position servos hold a mid-range pose; nothing explodes or drifts."""
  data = mujoco.MjData(model)
  q0 = np.zeros(model.nq)
  q0[:6] = np.deg2rad([0, -30, -60, 0, 90, 0])
  q0[6:] = model.jnt_range[6:].mean(axis=1)
  data.qpos[:] = q0
  data.ctrl[:] = q0
  for _ in range(300):
    mujoco.mj_step(model, data)
  assert np.all(np.isfinite(data.qpos))
  assert np.abs(data.qpos[:6] - q0[:6]).max() < 5e-3
  assert np.abs(data.qpos[6:] - q0[6:]).max() < 0.08
