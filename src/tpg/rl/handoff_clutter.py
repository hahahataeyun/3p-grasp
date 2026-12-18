"""Pre-grasp states in clutter: ends of ``ReachController`` rollouts into loose piles.

Like ``tpg.rl.handoff_reach`` (every state is where the reactive reach hands over to the closing policy), but the
target lies in a pile of 5-6 objects and the reach treats the others as obstacles
(``ReachController.set_neighbours``): it keeps the hand and wrist clear of them, and grasp candidates whose contacts
a neighbour covers keep only part of their score, so the reach takes a partly covered contact when nothing better
is open. Per attempt:
  pile     5-6 objects (YCB and the DexBench retail boxes) dropped around a random point of the workspace and
           settled, without the robot (``tpg.rl.clutter.make_pile``)
  target   one object of the pile that the hand can pinch (YCB, or a DexBench box of R3-T1/T2/T3/E1/E2), the highest
           one with probability 0.6, otherwise any
  reach    from a randomised start, with a random anchor half of the time, top or side approach
A rollout that ends in a handoff gives a row with the fields of ``handoff_reach`` plus the neighbours (ids into
``object_names`` and poses, padded with -1 / identity) and whether the chosen contacts were covered.

  uv run python -m tpg.rl.handoff_clutter --states 300 --out assets/handoff/clutter_v1.npz --jobs 4
  uv run python -m tpg.rl.handoff_clutter --states 400 --mix base:0.5,open:0.25,tight:0.25 --out assets/handoff/clutter_v2.npz

Modes (``--mix``): dexbench (DexBench boxes only), cartons (identical R3-T2 cartons), base (covered candidates keep 0.2 of their score, pile spread 7 cm), open (covered candidates
keep their full score), tight (as open, pile spread 4 cm, the target half of the time the lowest object). In loose
piles there is nearly always an open candidate, so base alone never chose a covered contact (v1: 0 of 300).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

ARM_NOISE = np.array([0.5, 0.35, 0.35, 0.5, 0.35, 0.6])
def _rss() -> float:
  """Resident memory of this process [bytes] (Linux /proc; 0 elsewhere)."""
  try:
    with open("/proc/self/statm") as fh:
      return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
  except (OSError, ValueError):
    return 0.0


DEXBENCH_TARGETS = ["dexbench_r3t1", "dexbench_r3t2", "dexbench_r3t3", "dexbench_r3e1", "dexbench_r3e2"]
MAX_NEIGHBOURS = 6


def pools():
  from tpg.rl.clutter import DEXBENCH, HANDOFF

  data = np.load(HANDOFF, allow_pickle=True)
  ycb = [str(n) for n, s in zip(data["object_names"], data["object_sets"], strict=True) if s == "ycb"]
  targets = ycb + DEXBENCH_TARGETS
  everything = ycb + list(DEXBENCH)
  return targets, everything


MODES = {  # name: (neighbour_block_score, pile spread [m], probability of taking the lowest eligible object,
  #        fingertips kept clear of neighbours)
  "base": (0.2, 0.07, 0.0, True),
  "open": (1.0, 0.07, 0.0, False),
  "tight": (1.0, 0.04, 0.5, False),
  # DexBench retail boxes only (as in the DexBench pick-and-place experiments): any of the nine R3 boxes, or five-six
  # identical R3-T2 cartons; targets the pinchable boxes. Covered contacts allowed, as in open.
  "dexbench": (1.0, 0.06, 0.0, False),
  "cartons": (1.0, 0.06, 0.0, False),
  # The same inside a DexBench tote (walls: reach obstacles and collision geometry).
  "dexbench_tote": (1.0, 0.06, 0.0, False),
  "cartons_tote": (1.0, 0.06, 0.0, False),
}
REPLAY_TICKS = 150  # the last 1.5 s of the reach, replayed with physics


def replay(tname: str, T, items_nb, q_hist, hold: float = 0.3, tote=None):
  """Replay the end of a reach in MuJoCo physics: the robot follows the recorded joints (position servos), the
  target and the neighbours are free, so fingertips that reach into a neighbour push it aside as they would.
  Returns (target pose, neighbour poses, arm joints, hand joints) at the end."""
  import mujoco

  from tpg.rl.clutter import _set_pose, build
  from tpg.robot import xarm6_wuji as rw
  from tpg.sim import scene

  m = build(tname, [n for n, _ in items_nb], tote=tote)
  d = mujoco.MjData(m)
  arm_adr, hand_adr = rw.joint_qpos_adr(m, rw.ARM_JOINTS), rw.joint_qpos_adr(m, rw.HAND_JOINTS)
  act = np.array([m.actuator(n).id for n in list(rw.ARM_JOINTS) + list(rw.HAND_JOINTS)])
  idle = scene.nominal_hand_pose()[12:]

  def target(q):
    return np.concatenate([q[:6], q[6:], idle])

  q0 = q_hist[0]
  d.qpos[arm_adr], d.qpos[hand_adr] = q0[:6], np.concatenate([q0[6:], idle])
  quat = np.zeros(4)
  for body, P in [("object", T)] + [(f"n{k}_object", P) for k, (_, P) in enumerate(items_nb)]:
    mujoco.mju_mat2Quat(quat, P[:3, :3].ravel())
    _set_pose(m, d, body, P[:3, 3], quat.copy())
  mujoco.mj_forward(m, d)
  per = max(int(round(0.01 / m.opt.timestep)), 1)
  for q in q_hist:
    d.ctrl[act] = target(q)
    for _ in range(per):
      mujoco.mj_step(m, d)
  for _ in range(int(hold / m.opt.timestep)):
    mujoco.mj_step(m, d)

  def pose(body):
    i = m.body(body).id
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = d.xmat[i].reshape(3, 3), d.xpos[i]
    return P

  return pose("object"), [pose(f"n{k}_object") for k in range(len(items_nb))], d.qpos[arm_adr].copy(), d.qpos[hand_adr].copy()


def _worker(args):
  worker, n_states, seed, mix, opts = args
  from tpg.heatmap.affordance import Heatmap
  from tpg.objects import ycb
  from tpg.reach.approach import choose_reach_direction
  from tpg.reach.controller import ReachController
  from tpg.rl.clutter import _pool_weights, make_pile, tote_boxes
  from tpg.sim import scene

  targets, everything = pools()
  if opts.get("targets"):
    targets = list(opts["targets"])
  neighbours = list(everything)
  if opts.get("exclude"):  # objects never placed in a pile (neither target nor neighbour), e.g. evaluation-only ones
    neighbours = [x for x in neighbours if x not in opts["exclude"]]
    targets = [x for x in targets if x not in opts["exclude"]]
  weights = _pool_weights(neighbours)
  rng = np.random.default_rng(seed)
  rows, attempts, stats = [], 0, {"no_pile": 0, "no_target": 0, "no_handoff": 0, "top": 0, "side": 0}
  ctrls: dict[str, ReachController] = {}
  mode_names, mode_p = list(mix), np.array(list(mix.values()), float)
  rss_cap = float(os.environ.get("TPG_WORKER_RSS_GB", "0")) * 1e9  # 0: no cap
  while len(rows) < n_states and attempts < 12 * n_states:
    if rss_cap > 0 and _rss() > rss_cap:  # stop this chunk with what it has (a fresh worker takes the next one)
      stats["rss_stop"] = stats.get("rss_stop", 0) + 1
      break
    attempts += 1
    gen = str(rng.choice(mode_names, p=mode_p / mode_p.sum()))
    block, spread, p_low, tips_clear = MODES[gen]
    k = int(rng.integers(5, 7))
    if gen.startswith("cartons"):
      names = ["dexbench_r3t2"] * k
    elif gen.startswith("dexbench"):
      from tpg.rl.clutter import DEXBENCH

      first = str(rng.choice([t for t in DEXBENCH_TARGETS if t in targets] or DEXBENCH_TARGETS))
      names = [first] + [str(x) for x in rng.choice(DEXBENCH, size=k - 1, p=_pool_weights(list(DEXBENCH)))]
    else:
      first = str(rng.choice(targets))  # at least one pinchable object
      names = [first] + [str(x) for x in rng.choice(neighbours, size=k - 1, p=weights)]
    centre = (rng.uniform(0.38, 0.54), rng.uniform(-0.15, 0.15))
    tote = None
    if gen.endswith("_tote"):
      tote = (centre, float(rng.uniform(-np.pi, np.pi)))
    poses = make_pile(names, rng, centre=centre, spread=spread, tote=tote)
    items = [(n, T) for n, T in zip(names, poses, strict=True) if T is not None]
    eligible = [i for i, (n, _) in enumerate(items) if n in targets]
    if len(items) < 4 or not eligible:
      stats["no_pile"] += 1
      continue
    tops = [float(T[2, 3] + 0.5 * np.max(ycb.load(n).bbox_max - ycb.load(n).bbox_min)) for n, T in items]
    u = rng.random()
    if u < p_low:
      ti = min(eligible, key=lambda i: tops[i])
    elif u < p_low + 0.6 * (1.0 - p_low):
      ti = max(eligible, key=lambda i: tops[i])
    else:
      ti = int(rng.choice(eligible))
    tname, T = items[ti]
    asset = ycb.load(tname)
    if tname not in ctrls:
      ctrls[tname] = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"))
    ctrl = ctrls[tname]
    from dataclasses import replace as _replace

    walls = tote_boxes(*tote) if tote is not None else []
    ctrl.p = _replace(ctrl.p, neighbour_block_score=block, neighbour_fingertips=tips_clear,
                      boxes=tuple((tuple(c), tuple(h), tuple(np.asarray(R).ravel())) for c, h, R in walls))
    ctrl.reset()
    ctrl.set_anchor(None)
    others = [(ycb.load(n), P) for i, (n, P) in enumerate(items) if i != ti]
    heat = ctrl.heatmap
    good = np.flatnonzero(heat.base > 0.5)
    if len(good) and rng.random() < 0.5:
      ctrl.set_anchor(heat.thumb[good[rng.integers(len(good))]], rng.uniform(0.02, 0.04))
    ctrl.set_neighbours(others, T)
    covered_good = np.flatnonzero(ctrl.covered & (heat.base > 0.5))
    if not tips_clear and len(covered_good) and rng.random() < 0.7:
      # Steer the selection to a covered candidate (as an agent might ask for a spot that is partly covered):
      # on its own the selection almost never takes one (it prefers candidates that suit the approach).
      ctrl.set_anchor(heat.thumb[covered_good[rng.integers(len(covered_good))]], 0.015)
    start = scene.ARM_HOME_PALM_DOWN if rng.random() < 0.75 else scene.ARM_HOME
    q = np.concatenate([start + 0.5 * rng.uniform(-ARM_NOISE, ARM_NOISE), ctrl.q_hand_nominal[:12]])
    q[0] += np.arctan2(T[1, 3], T[0, 3])
    mode = choose_reach_direction(ctrl, asset, T, q, force=opts.get("approach", "auto"), rng=rng)
    if mode is None:
      stats["no_target"] += 1
      continue
    ok, st, q_hist, errs = False, None, [], []
    for _ in range(1200):
      q_hist.append(q.copy())
      qdot, st = ctrl.step(q, T)
      errs.append(float(st.tip_error.max()) if st.target is not None else np.inf)
      if st.target is None or st.reselect:
        break
      if st.handoff:
        ok = True
        break
      q = q + qdot * ctrl.p.dt
    if not ok:
      stats["no_handoff"] += 1
      continue
    q_hist.append(q.copy())
    errs.append(float(st.tip_error.max()))
    early = None
    if rng.random() < opts.get("early", 0.0):
      # Hand-off error augmentation: the state where the fingertips first came within a random 10-25 mm.
      band = rng.uniform(0.010, 0.025)
      hit = [i for i, e in enumerate(errs) if e < band]
      if hit and hit[0] > 0:
        early = band
        q_hist = q_hist[: hit[0] + 1]
    items_nb = [x for i, x in enumerate(items) if i != ti][:MAX_NEIGHBOURS]
    T_end, nb_end, q_arm_end, q_hand_end = replay(tname, T, items_nb, q_hist[-REPLAY_TICKS:], tote=walls or None)
    moved = float(np.linalg.norm(T_end[:3, 3] - T[:3, 3]))
    turned = float(np.degrees(np.arccos(np.clip((np.trace(T_end[:3, :3] @ T[:3, :3].T) - 1) / 2, -1, 1))))
    if moved > 0.010 or turned > 10.0:
      stats["replay_moved_target"] = stats.get("replay_moved_target", 0) + 1
      continue
    stats[mode] += 1
    pushed = max(float(np.linalg.norm(P1[:3, 3] - P0[:3, 3])) for (_, P0), P1 in zip(items_nb, nb_end, strict=True))
    q_hand = q_hand_end
    q = np.concatenate([q_arm_end, q_hand_end[:12]])
    T_reach = T  # the targets are expressed in the target's frame as the reach saw it
    T = T_end  # the target as the replay left it
    nb_names = [n for n, _ in items_nb]
    nb_poses = np.tile(np.eye(4), (MAX_NEIGHBOURS, 1, 1))
    for j, P in enumerate(nb_end):
      nb_poses[j] = P
    rows.append({
      "q_arm": q[:6].copy(), "q_hand": q_hand, "object_pose": T.copy(),
      "targets_object": (st.target.points - T_reach[:3, 3]) @ T_reach[:3, :3],
      "normals_object": st.target.normals @ T_reach[:3, :3],
      "side": float(mode == "side"), "anchored": float(ctrl.anchor_object is not None),
      "anchor_object": np.full(3, np.nan) if ctrl.anchor_object is None else ctrl.anchor_object.copy(),
      "reach_dir_object": np.asarray(ctrl.reach_dir_object, float).copy(),
      "target_name": tname, "neighbour_names": nb_names, "neighbour_poses": nb_poses,
      "covered": float(ctrl.covered[st.target.index]), "min_distance": float(st.min_distance), "gen_mode": gen,
      "neighbour_pushed": pushed,
      "handoff_error_band": float(early) if early is not None else 0.0,
      "has_tote": float(tote is not None),
      "tote_pose": np.array([tote[0][0], tote[0][1], tote[1]]) if tote is not None else np.zeros(3),
    })
  return worker, rows, attempts, stats


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--states", type=int, default=300)
  ap.add_argument("--jobs", type=int, default=4)
  ap.add_argument("--chunks", type=int, default=0, help="split into this many tasks, one fresh worker each (default: --jobs)")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--mix", default="base:1", help="generation modes and weights, e.g. base:0.5,open:0.25,tight:0.25")
  ap.add_argument("--approach", default="auto", choices=("auto", "top", "side"))
  ap.add_argument("--targets", default="", help="comma-separated target names (default: YCB + pinchable DexBench)")
  ap.add_argument("--exclude", default="", help="comma-separated names kept out of the piles entirely (target and neighbour)")
  ap.add_argument("--early", type=float, default=0.0,
                  help="share of states taken where the fingertips first came within 10-25 mm (hand-off error)")
  args = ap.parse_args()
  mix = {k: float(v) for k, v in (kv.split(":") for kv in args.mix.split(","))}
  opts = dict(approach=args.approach, early=args.early, targets=[t for t in args.targets.split(",") if t],
              exclude={t for t in args.exclude.split(",") if t})
  # --chunks > jobs: more, smaller tasks, each in a fresh worker process (maxtasksperchild=1), so that the per-object
  # controller caches of a worker are freed between chunks (RSS grew to 4-5 GB per worker over 300 states).
  chunks = max(args.chunks or args.jobs, args.jobs)
  per = int(np.ceil(args.states / chunks))
  jobs = [(w, per, args.seed * 1000 + w, mix, opts) for w in range(chunks)]
  with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1 if chunks > args.jobs else None) as pool:
    results = pool.map(_worker, jobs)
  _, everything = pools()
  names = sorted(set(everything))
  index = {n: i for i, n in enumerate(names)}
  data: dict[str, list] = {}
  total = {"attempts": 0}
  for _, rows, attempts, stats in results:
    total["attempts"] += attempts
    for key, v in stats.items():
      total[key] = total.get(key, 0) + v
    for row in rows:
      row["object_id"] = index[row.pop("target_name")]
      ids = [index[n] for n in row.pop("neighbour_names")]
      row["neighbour_ids"] = np.array(ids + [-1] * (MAX_NEIGHBOURS - len(ids)))
      for key, value in row.items():
        data.setdefault(key, []).append(value)
  out = {k: np.asarray(v) for k, v in data.items()}
  out["object_names"] = np.array(names)
  out["object_sets"] = np.array(["dexbench" if n.startswith("dexbench") else "ycb" for n in names])
  args.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(args.out, **out)
  n = len(out.get("object_id", []))
  print(f"wrote {args.out}: {n} states from {total['attempts']} attempts; {total}")
  if n:
    print(f"covered contact in {out['covered'].mean():.0%} of states; side approach {out['side'].mean():.0%}")
    for g in mix:
      sel = out["gen_mode"] == g
      if sel.any():
        print(f"  {g:6s} {int(sel.sum()):4d} states, covered {out['covered'][sel].mean():.0%}")


if __name__ == "__main__":
  main()
