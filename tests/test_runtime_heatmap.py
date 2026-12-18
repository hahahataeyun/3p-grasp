"""Raw object-to-QP integration for externally simulated RB grasp targets."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from tpg.deploy.pipeline import Pipeline, PolicyV2, RunConfig
from tpg.heatmap.affordance import Heatmap, compute_heatmap
from tpg.heatmap.runtime import MeshTarget, for_asset
from tpg.reach.controller import _neighbour_cloud

ROOT = Path(__file__).resolve().parents[1]


def block():
  return trimesh.creation.box(extents=(.045, .060, .090)).apply_translation([.015, -.025, .003])


def test_sparse_cad_frame_and_deduplication():
  mesh = block()
  item = MeshTarget(mesh)
  ref = mesh.bounds.copy()
  mesh.apply_translation([1., 0., 0.])
  hm = for_asset(item)
  assert len(hm.thumb) > 2000
  np.testing.assert_allclose(item.com, ref.mean(0), atol=1e-12)
  np.testing.assert_allclose([hm.thumb.min(0), hm.thumb.max(0)], ref, atol=1e-12)
  assert np.count_nonzero(hm.score > .5) > 100
  assert for_asset(MeshTarget(block(), name="another")) is hm
  assert for_asset(MeshTarget(block(), com=np.zeros(3))) is not hm
  assert _neighbour_cloud(item) is _neighbour_cloud(MeshTarget(block()))
  different = MeshTarget(block().apply_scale(1.1))
  assert _neighbour_cloud(item) is not _neighbour_cloud(different)


def test_inverted_normals_and_invalid_inputs():
  mesh = block()
  mesh.invert()
  assert MeshTarget(mesh).mesh().is_volume
  assert not mesh.is_volume
  for invalid in (None, trimesh.Trimesh(), block().apply_scale([1., 0., 1.])):
    with pytest.raises(ValueError):
      MeshTarget(invalid)
  for invalid in (np.zeros(2), [0, float("nan"), 0]):
    with pytest.raises(ValueError):
      MeshTarget(block(), com=invalid)
  with pytest.raises(ValueError, match="surface samples"):
    compute_heatmap(block(), np.zeros(3))


def test_missing_file_only(tmp_path):
  asset = SimpleNamespace(dir=tmp_path, name="test", mesh=block, com=np.zeros(3))
  hm = for_asset(asset)
  assert not list(tmp_path.iterdir())
  hm.save(tmp_path / "heatmap.npz")
  loaded = for_asset(asset)
  assert loaded is not hm
  np.testing.assert_array_equal(loaded.score, hm.score)
  (tmp_path / "heatmap.npz").write_bytes(b"bad")
  with pytest.raises(ValueError):
    for_asset(asset)


def test_no_file_reach_with_off_centre_rotated_frame(monkeypatch):
  monkeypatch.setenv("TPG_ROBOT", "rb13")
  monkeypatch.setattr(Heatmap, "load", lambda *_: pytest.fail("unexpected disk map"))
  T = np.eye(4)
  T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
  T[:3, 3] = [.45, -.33, .85]
  point = np.array([.46, -.315, .86])
  backend = SimpleNamespace(tracked_pose=lambda: (T, 0.))
  path = ROOT / "deploy/policy/v2ED_s2_1499.npz"
  if not path.exists():
    pytest.skip("requires deployed V2 checkpoint")
  cfg = RunConfig(place=False, table_z=.8, reach_overrides=(("far_speed_scale", 1.25),))
  pipe = Pipeline.from_mesh(backend, block(), PolicyV2(path), cfg=cfg, point_base=point)
  c = pipe.reach
  np.testing.assert_allclose(c.anchor_object, [.015, -.01, .01])
  refined = Pipeline.from_mesh(backend, block(), PolicyV2(path), cfg=cfg, point_base=point, anchor_refine=1.)
  shift = refined.reach.anchor_object - c.anchor_object
  assert 0 < np.linalg.norm(shift) <= .025
  assert shift[1] < 0
  assert c.p.far_speed_scale == 1.25 and c.p.ground_z == .8
  assert c.select_params.width_comfort == pytest.approx(.05)
  assert not c._has_object_body and len(c.object_points) > 2000
  q = np.r_[c.robot_spec.ready_arm, c.q_hand_nominal[:12]]
  v, st = c.step(q, T)
  assert st.target is not None and v.shape == (25,) and np.isfinite(v).all()
  assert np.linalg.norm(v) > 0


@pytest.mark.parametrize("T,age,options", [
  (None, 0., {}), (np.eye(4), 1., {}), (np.eye(4), np.nan, {}),
  (np.diag([1, 1, -1, 1]), 0., {}), (np.eye(3), 0., {}),
  (np.eye(4), 0., dict(point_base=[1., 1.])), (np.eye(4), 0., dict(point_base=[1., np.nan, 0.])),
  (np.eye(4), 0., dict(sigma=-1.)), (np.eye(4), 0., dict(sigma=np.inf)),
  (np.eye(4), 0., dict(anchor_refine=1.01)), (np.eye(4), 0., dict(anchor_refine=np.nan)),
  (np.eye(4), 0., dict(anchor_refine=True)), (np.eye(4), 0., dict(anchor_refine="1")),
])
def test_invalid_mesh_steering(T, age, options):
  with pytest.raises(ValueError):
    Pipeline.from_mesh(SimpleNamespace(tracked_pose=lambda: (T, age)), block(), object(), robot="rb13", **options)
