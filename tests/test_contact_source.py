"""``tpg.rl.contact_source``: the batched detector matches the robot's, the distance grid matches a KD-tree, and the
thinned finger samples stay close to the full covering-sphere model."""

import numpy as np
import pytest
import torch

from tpg.deploy.contact import EffortContactDetector
from tpg.rl import contact_source as cs


def test_effort_detector_matches_deploy():
  rng = np.random.default_rng(0)
  n, steps, dt = 6, 60, 0.01
  det = cs.EffortDetector(n, "cpu")
  ref = [EffortContactDetector(n_fingers=5) for _ in range(n)]
  q0 = rng.uniform(0, 1, (n, 20))
  det.reset(torch.arange(n), torch.tensor(q0, dtype=torch.float))
  for r, q in zip(ref, q0, strict=True):  # the deploy detector reads speed 0 on its first update; prime it with q0
    r.update(q, np.zeros(20), dt)
    r.contact[:] = False
  q = q0.copy()
  for _ in range(steps):
    moving = rng.uniform(size=(n, 5)) < 0.3
    q += np.repeat(np.where(moving, 0.02, 0.001), 4, axis=1) * rng.choice([-1, 1], (n, 20))
    effort = rng.uniform(0, 0.7, (n, 20))
    e5 = np.abs(effort).reshape(n, 5, 4)[:, :, [0, 2, 3]].max(-1)
    got = det.update(torch.tensor(q, dtype=torch.float), torch.tensor(e5, dtype=torch.float), dt).numpy()
    want = np.stack([r.update(qi, ei, dt) for r, qi, ei in zip(ref, q, effort, strict=True)])
    np.testing.assert_array_equal(got, want)


def _box(half=(0.04, 0.03, 0.06)):
  import trimesh

  return trimesh.creation.box(extents=2 * np.asarray(half))


def test_distance_grid_matches_kdtree(tmp_path, monkeypatch):
  from scipy.spatial import cKDTree

  monkeypatch.setattr(cs, "CACHE", tmp_path)
  box = _box()
  grids = cs.DistanceGrids([(box.vertices, box.faces)], "cpu", margin=0.02)
  rng = np.random.default_rng(1)
  p = rng.uniform(-0.07, 0.07, (2000, 3))
  got = grids.query(torch.zeros(1, dtype=torch.long), torch.tensor(p[None], dtype=torch.float))[0].numpy()
  want = cKDTree(cs.surface_samples(box.vertices, box.faces)).query(p)[0]
  near = want < 0.015
  # Within the grid the trilinear field is within half a cell plus the surface sampling error of the samples' field.
  h = float(grids.h[0])
  assert np.abs(got[near] - want[near]).max() < 0.5 * h + 0.002
  # Far outside the grid the lookup reads the margin (never a false "near").
  far = np.abs(p).max(1) > 0.04 + 0.06 + 0.02
  assert (got[far] >= 0.02 - 1e-6).all()
  # A point on a face is at (almost) zero distance, one 5 mm out at about 5 mm.
  q = torch.tensor([[[0.04, 0.0, 0.0], [0.045, 0.0, 0.0]]])
  d = grids.query(torch.zeros(1, dtype=torch.long), q)[0].numpy()
  assert d[0] < 0.002 and abs(d[1] - 0.005) < 0.002


@pytest.mark.parametrize("finger", [1, 2])
def test_thinned_finger_points_cover_the_link(finger):
  """Distance of a probe outside the fingertip: thinned samples overestimate the full model by a few mm at most."""
  pts = {b: (p, r) for b, p, r in cs.finger_points()}
  full = {b: (p, r) for b, p, r in cs.finger_points(max_per_link=100000)}
  body = f"right_finger{finger}_link4"
  (p, r), (pf, rf) = pts[body], full[body]
  rng = np.random.default_rng(2)
  centre = pf.mean(0)
  dirs = rng.normal(size=(200, 3))
  dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
  probes = centre + 0.03 * dirs
  gap = lambda P, R: (np.linalg.norm(probes[:, None] - P[None], axis=-1) - R).min(1)  # noqa: E731
  over = gap(p, r) - gap(pf, rf)
  assert over.min() > -1e-9 and np.percentile(over, 95) < 0.003
