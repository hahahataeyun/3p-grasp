"""World-space fixture planning without an Isaac runtime."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tpg.deploy.geometry_plan import geometry_plan


def upright(height=.14):
  points = np.array(list(product((-1, 1), repeat=3))) * [.03, .03, height / 2] + [0, 0, height / 2]
  return SimpleNamespace(mesh=lambda: SimpleNamespace(vertices=points))


def rail(x=.04, y=0., z=.035):
  return dict(centre=[x, y, z], half=[.002, .25, .035])


def test_rough_point_bias_is_local_and_frame_invariant():
  T = np.eye(4)
  T[:3, :3] = Rotation.from_euler("xy", [.1, -.04]).as_matrix()
  T[:3, 3] = [.5, .18, .7]
  p = np.array([.021, .002, .061])
  opts = {"sigma": .03, "anchor_refine": 1.}
  local = geometry_plan(upright(), T, dict(opts, anchor=p))["anchor"]
  world = geometry_plan(upright(), T, dict(opts, anchor_world=T[:3, :3] @ p))["anchor_world"]
  assert 0 < np.linalg.norm(p - local) <= .015 + 1e-12
  np.testing.assert_allclose(world, T[:3, :3] @ local, atol=1e-14)
  distal = [.18, .01, .07]
  corrected = geometry_plan(upright(), T, dict(opts, anchor=distal))["anchor"]
  assert np.linalg.norm(np.subtract(corrected, distal)) < 1e-6
  assert geometry_plan(upright(), T, dict(anchor=p))["anchor"] == p.tolist()


def test_rough_default_respects_orientation_and_fixture():
  setup = dict(anchor_refine=1.)
  point = geometry_plan(upright(), np.eye(4), setup)["anchor"]
  assert .07 < point[2] <= .0775
  point = geometry_plan(upright(), np.eye(4), dict(setup, approach="top"))["anchor"]
  assert point == pytest.approx([0, 0, .07])
  point = geometry_plan(upright(), np.eye(4), setup, fixtures=[rail()])["anchor"]
  assert point[2] == pytest.approx(.07 + .015 + .0105)


@pytest.mark.parametrize("bad", [-.001, 1.1, np.nan, np.inf])
def test_rough_point_strength_bounds(bad):
  with pytest.raises(ValueError, match="anchor_refine"):
    geometry_plan(upright(), np.eye(4), dict(anchor_refine=bad))


def test_transverse_cut_not_ramp_end():
  yaw = Rotation.from_euler("z", .63).as_matrix()
  pitch = Rotation.from_euler("x", .12).as_matrix()
  pose = np.eye(4)
  pose[:3, :3], pose[:3, 3] = yaw, [1., 2., .7]
  b = rail(y=.1, z=.05)
  b["rot"] = yaw @ pitch
  b["centre"] = yaw @ b["centre"] + pose[:3, 3]
  result = geometry_plan(upright(), pose, fixtures=[b], ground_z=.7)
  top = .05 - .1 * np.tan(.12) + .035 / np.cos(.12)
  assert result["approach_overrides"]["side_ground_clearance"] == pytest.approx(top + .003)
  assert result["anchor"] == pytest.approx([0, 0, top + .015 + .0105])
  assert result["sigma"] == pytest.approx((.14 - top - .0105) / 2)
  assert result["reach_overrides"]["neighbour_standoff"] is True


@pytest.mark.parametrize("height,box", [
  (.08, rail()), (.14, rail(x=.18)), (.14, rail(y=.34)), (.14, rail(x=0.)),
  (.14, rail(z=.005)), (.14, rail(z=.065))])
def test_skip_low_objects_distant_boxes_support_or_no_room(height, box):
  asset, pose = upright(height), np.eye(4)
  assert geometry_plan(asset, pose, fixtures=[box]) == geometry_plan(asset, pose)


@pytest.mark.parametrize("key", ["anchor", "anchor_world"])
def test_manual_plan_and_finger_spacing(key):
  plan = {key: [0., .002, .045], "sigma": .012,
          "reach_overrides": {"neighbour_standoff": False},
          "approach_overrides": {"side_ground_clearance": .047}}
  args = upright(), np.eye(4)
  assert geometry_plan(*args, plan, fixtures=[rail()]) == geometry_plan(*args, plan)
  result = geometry_plan(*args, dict(select_overrides=dict(wrap_offset=.020)), fixtures=[rail()])
  assert result["anchor"] == pytest.approx([0, 0, .070 + .020 + .0105])
