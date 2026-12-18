from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from tpg.heatmap import compact
from tpg.heatmap.affordance import Heatmap, compute_heatmap
from tpg.select.three_point import SelectParams


@pytest.fixture
def small(tmp_path):
  mesh = trimesh.creation.icosphere(subdivisions=3, radius=.020)
  source = compute_heatmap(mesh, np.zeros(3))
  source.base[:] = .1
  source.save(tmp_path / "heatmap.npz")
  return SimpleNamespace(dir=tmp_path, com=np.zeros(3), mesh=lambda: mesh)


def test_compact_recomputes_and_preserves_selector_and_file(small):
  source = small.dir / "heatmap.npz"
  before = source.read_bytes()
  path = small.dir / "compact.npz"
  selector = SelectParams(w_tilt=.51)
  result, paired = compact.build_compact(small, path, selector)
  assert result.base.max() >= paired.min_score
  loaded = Heatmap.load(path)
  assert loaded.params == replace(Heatmap.load(source).params, wrap_offset=.011)
  assert paired == replace(selector, wrap_offset=loaded.params.wrap_offset)
  np.testing.assert_array_equal(loaded.wrap, result.wrap)
  assert source.read_bytes() == before
  for existing in [source, path]:
    with pytest.raises(FileExistsError):
      compact.build_compact(small, existing)
  assert source.read_bytes() == before


def test_refuses_ineligible_or_ineffective_maps(small):
  out = small.dir / "compact.npz"
  with pytest.raises(ValueError, match="already"):
    compact.build_compact(small, out, SelectParams(min_score=.1))
  with pytest.raises(ValueError, match="no candidates"):
    compact.build_compact(small, out, SelectParams(min_score=1))
  small.mesh().apply_scale([1., 1., 1.3])
  with pytest.raises(ValueError, match="50 mm"):
    compact.build_compact(small, out)
  assert not out.exists()


def test_cli(small, monkeypatch, capsys):
  out = small.dir / "compact.npz"
  monkeypatch.setattr(compact.ycb, "load", lambda name: small)
  monkeypatch.setattr("sys.argv", ["compact", "test", "--out", str(out)])
  compact.main()
  assert "wrap_offset=0.011" in capsys.readouterr().out
  assert Heatmap.load(out).params.wrap_offset == .011


def test_pipeline_selects_consistent_compact_map(small, monkeypatch):
  from tpg.deploy import pipeline

  path = small.dir / "compact.npz"
  compact.build_compact(small, path)
  seen = []

  def controller(asset, hm, params):
    seen.append(SimpleNamespace(heatmap=hm, select_params=SelectParams()))
    return seen[-1]

  class StopAfterReach(Exception):
    pass

  def stop(*args, **kwargs):
    raise StopAfterReach

  monkeypatch.setattr(pipeline.arm_kin, "load", lambda robot: SimpleNamespace(
    n_arm=6, is_xarm=True, robot=pipeline.arm_kin.robot_name()))
  monkeypatch.setattr(pipeline, "ReachController", controller)
  monkeypatch.setattr(pipeline.GraspParams, "from_policy", stop)
  cfg = pipeline.RunConfig(compact_heatmap=str(path), select_overrides=(("w_tilt", .51),))
  with pytest.raises(StopAfterReach):
    pipeline.Pipeline(None, small, None, cfg)
  assert seen[-1].select_params == SelectParams(w_tilt=.51, wrap_offset=.011)
  assert seen[-1].heatmap.params.wrap_offset == .011
  with pytest.raises(StopAfterReach):
    pipeline.Pipeline(None, small, None, pipeline.RunConfig())
  assert seen[-1].select_params.wrap_offset == seen[-1].heatmap.params.wrap_offset == .015
  with pytest.raises(ValueError, match="supplied reach"):
    pipeline.Pipeline(None, small, None, cfg, reach=seen[-1])
  for key, value, message in [("wrap_offset", .015, "wrap_offset"), ("min_score", .1, "already"),
                              ("min_score", 1., "no candidates")]:
    with pytest.raises(ValueError, match=message):
      pipeline.Pipeline(None, small, None, replace(cfg, select_overrides=((key, value),)))
  assert len(seen) == 2


def test_reject_wrong_mesh_and_corrupt_map(small):
  path = small.dir / "compact.npz"
  hm, _ = compact.build_compact(small, path)
  for field, value in [("base", np.nan), ("thumb", .11), ("wrap", .1), ("width", .2), ("base", .99)]:
    data = getattr(hm, field).copy()
    data.flat[0] = value
    replace(hm, **{field: data}).save(path)
    with pytest.raises(ValueError):
      compact.load_compact(small, path, {})
  replace(hm, params=replace(hm.params, wrap_offset=.012)).save(path)
  with pytest.raises(ValueError, match="wrap_offset"):
    compact.load_compact(small, path, {})
