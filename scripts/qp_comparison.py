"""Render real recorded Isaac runs and summarize outcomes, without launching Isaac.

uv run python scripts/qp_comparison.py --summary
uv run python scripts/qp_comparison.py --tasks r1 r2 r3 --modes AB
uv run python scripts/qp_comparison.py --modes ABCD --require-all

The default renders all completed, trace-matched runs. Select a common camera
with --camera, otherwise retail uses side and R3 uses wide. Requires FFmpeg
with libass and libx264. The time axis is simulation time, not wall time.
"""

import argparse
import json
import re
import subprocess
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

MODES = {"A": "Legacy", "B": "BVH", "C": "BVH + local recovery", "D": "BVH + Astra recovery"}
COLORS = {"A": "B8C5DC", "B": "54E0D2", "C": "F5C45D", "D": "CAAAFF"}
DEFAULT = Path("outputs/dexbench")
VIDEOS = Path("outputs/overnight/videos")


def lines(path):
  if path.exists():
    for row in path.read_text(errors="replace").splitlines():
      try:
        yield json.loads(row)
      except json.JSONDecodeError:
        # A live writer can have a partial last line.
        continue


def summarize(folder, task, mode):
  r3 = task == "r3"
  file = folder / ("multi_goals.json" if r3 else "report.json")
  report = json.loads(file.read_text()) if file.exists() else {}
  attempts = report.get("report" if r3 else "attempts", [])
  log = folder / "log.txt"
  text = log.read_text(errors="replace") if log.exists() else ""
  state = "missing"
  if report:
    state = "complete"
  elif (folder / "DRY_RUN").exists():
    state = "dry run"
  elif folder.exists():
    state = "incomplete"
  events = list(lines(folder / "supervisor.jsonl"))
  counts = Counter(e.get("event") for e in events)
  sources = Counter(e.get("source", "unknown") for e in events if e.get("event") == "accepted")
  accepted = [
    dict(
      phase=e.get("phase"),
      phase_s=e.get("t"),
      source=e.get("source"),
      action=e.get("proposal", {}).get("action"),
      plan_id=e.get("plan_id"),
    )
    for e in events
    if e.get("event") == "accepted"
  ]
  profile = list(lines(folder / "profile.jsonl"))
  metrics = {}
  for label in ("reach_qp", "carry_qp"):
    calls = sum(row.get("calls", {}).get(label, 0) for row in profile)
    if calls:
      seconds = sum(row.get("comp_s", {}).get(label, 0) for row in profile)
      metrics[label] = dict(calls=calls, mean_ms=round(1000 * seconds / calls, 3))
  outcome = state
  if report and r3:
    placed = sum(bool(a.get("placed")) for a in attempts)
    target = sum(bool(a.get("on_target")) for a in attempts)
    outcome = f"{placed}/5 placed, {target} on target"
  elif report:
    outcome = "Success" if report.get("success") else "Failed"
  item = dict(
    task=task,
    mode=mode,
    label=MODES[mode],
    status=state,
    outcome=outcome,
    attempts=[
      {
        k: a[k]
        for k in (
          "attempt",
          "object",
          "carton",
          "pick",
          "rise_mm",
          "rise",
          "carried",
          "placed",
          "on_target",
          "replans",
          "sim_s",
        )
        if k in a
      }
      for a in attempts
    ],
    terms=report.get("terms"),
    supervisor_events=dict(counts),
    accepted=dict(sources),
    interventions=accepted,
    discarded_frames_logged=text.count("OgnSdOnNewFrame"),
    profile=metrics,
    wall_profile_s=round(sum(r["wall_s"] for r in profile), 3) if profile else None,
    log=[
      s.strip()
      for s in text.splitlines()
      if s.startswith("[tpg]")
      and any(
        k in s
        for k in ("DONE", "[abort]", "no progress", "[reach] fine adjustment", "[tpg] attempt ")
      )
    ],
  )
  return item, events


def probe(path):
  raw = subprocess.check_output(
    [
      "ffprobe",
      "-v",
      "error",
      "-select_streams",
      "v:0",
      "-show_entries",
      "stream=width,height,avg_frame_rate,nb_frames",
      "-of",
      "json",
      str(path),
    ]
  )
  info = json.loads(raw)["streams"][0]
  return Fraction(info["avg_frame_rate"]), int(info["nb_frames"]), info["width"], info["height"]


def sample_frames(path, fps, n):
  """Reject blank camera streams before adding any overlay, even on captioned R3 clips."""
  frames = []
  for frac in (0.1, 0.5, 0.9):
    t = int(frac * n) / float(fps)
    buf = subprocess.check_output(
      [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "2",
        "-ss",
        str(t),
        "-i",
        str(path),
        "-frames:v",
        "1",
        "-vf",
        "crop=iw:ih*0.8:0:0,scale=120:54,format=gray",
        "-f",
        "rawvideo",
        "-",
      ]
    )
    frames.append(np.frombuffer(buf, np.uint8).reshape(54, 120))
  return dict(
    stddev=[round(float(f.std()), 2) for f in frames],
    mean_change=round(float(np.abs(np.diff(np.stack(frames).astype(float), axis=0)).mean()), 3),
  )


def recorded(folder, item, camera, replay=False):
  task = item["task"]
  if task == "r3":
    names = ["start"] + [
      p.stem.removeprefix("trace_") for p in sorted(folder.glob("trace_a[0-9]*.npz"))
    ]
    if not (folder / "trace_start.npz").exists():
      names = names[1:]
    names += [k for k in ("end", "done") if (folder / f"trace_{k}.npz").exists()]
  else:
    names = [task]
  clips = []
  rate = None
  times = []
  captions = []
  for name in names:
    prefix = "goals_" if task == "r3" else ""
    footage = VIDEOS / "replay" / folder.name if replay else folder
    video = footage / f"{prefix}{name}_{camera}.mp4"
    trace = folder / f"trace_{name}.npz"
    if not video.exists() or not trace.exists():
      return None
    fps, n, w, h = probe(video)
    sample = sample_frames(video, fps, n)
    item.setdefault("camera_samples", {})[name] = sample
    if max(sample["stddev"]) < 1 or (n > 100 and sample["mean_change"] == 0):
      print(f"Skipping blank or frozen stream {video}", flush=True)
      item["video_issue"] = f"blank or frozen camera in {video.name}"
      return None
    if clips and rate != (fps, w, h):
      raise ValueError(f"Inconsistent source formats in {folder}")
    rate = fps, w, h
    with np.load(trace) as z:
      if len(z["t"]) != n or len(z["caption"]) != n:
        raise ValueError(f"Frame/trace mismatch in {video}")
      times.extend(z["t"].tolist())
      captions.extend(z["caption"].tolist())
    clips.append(video.resolve())
  if not clips:
    return None
  if not np.allclose(np.diff(times), 1 / float(fps), rtol=0, atol=1e-5):
    raise ValueError(f"Non-contiguous simulation times in {folder}. Cannot align at source fps.")
  item.update(
    camera=camera,
    source="MuJoCo trace replay" if replay else "Isaac camera",
    fps=str(fps),
    frames=len(times),
    first_sim_s=times[0],
    last_sim_s=times[-1],
    clips=[p.name for p in clips],
  )
  return dict(files=clips, fps=fps, captions=captions, times=times, summary=item)


def aligned(run, events):
  """Match phases one-to-one, never use supervisor t as the episode clock.

  Carry can include untitled home, lift or retreat moves, so a goal caption
  isn't enough to identify a carry clock. Keep those events in the summary.
  """
  caps = run["captions"]
  times = run["times"]
  starts = [i for i, s in enumerate(caps) if "Reach (QP)" in s and (i == 0 or caps[i - 1] != s)]
  groups = []
  for e in events:
    if e.get("phase") != "reach":
      continue
    if e["event"] == "started":
      groups.append([])
    if groups:
      groups[-1].append(e)
  labels = {
    "predicted_stall": "Stall predicted",
    "stalled": "Stalled",
    "infeasible": "QP infeasible",
    "resumed": "Resumed",
    "request": "Recovery requested",
    "rejected": "Proposal rejected",
    "cancelled": "Cancelled",
    "response": "Reply received",
  }
  cues = []
  if len(groups) != len(starts):
    return cues
  for group, start in zip(groups, starts, strict=True):
    end = next((i for i in range(start, len(caps)) if caps[i] != caps[start]), len(caps))
    stop = times[end - 1] + 1 / float(run["fps"])
    if any(times[start] + e["t"] > stop + 0.05 for e in group):
      continue
    for e in group:
      label = labels.get(e["event"])
      if e["event"] == "accepted":
        source = {"agent": "Agent", "local": "Local"}.get(e.get("source"), "Recovery")
        label = f"{source} accepted • {e['proposal']['action']}"
      t = times[start] + e["t"]
      if label and times[start] <= t < stop:
        cues.append((t, min(stop, t + 1.25), label))
  return cues


def stamp(t):
  cs = round(t * 100)
  return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def subtitles(path, run, width, height, frames, pad):
  # One ASS track per tile. Titles and timing stay outside the source image.
  item = run["summary"]
  mode = item["mode"]
  n = len(run["times"])
  fps = float(run["fps"])
  scale = width / 960
  ass = [
    "[Script Info]",
    "ScriptType: v4.00+",
    f"PlayResX: {width}",
    f"PlayResY: {height}",
    "[V4+ Styles]",
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    "Style: Base,DejaVu Sans,24,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
    "[Events]",
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
  ]

  def text(a, b, x, y, s, size=28, color="FFFFFF", bold=False):
    if a >= b:
      return
    rgb = color[4:] + color[2:4] + color[:2]
    safe = re.sub(r"[{}\\\r\n]", " ", str(s))
    tags = (
      rf"{{\pos({int(x * scale)},{int(y * scale)})\fs{int(size * scale)}\b{int(bold)}\c&H{rgb}&}}"
    )
    ass.append(f"Dialogue: 0,{stamp(a / fps)},{stamp(b / fps)},Base,,0,0,0,,{tags}{safe}")

  text(
    0,
    frames,
    20,
    7,
    f"{item['task'].upper()}   /   {mode}    {MODES[mode]}",
    34,
    COLORS[mode],
    True,
  )
  if pad:
    text(0, pad, 20, 48, "Waiting for first recorded frame", 26)
  last = None
  a = 0
  for k in range(n + 1):
    clock = f"Sim   {run['times'][k]:.1f} s" if k < n else None
    if clock != last:
      if last:
        text(pad + a, pad + k, 754, 9, last, 30, "DAE4EF", True)
      a, last = k, clock
  a = 0
  last = None
  for k in range(n + 1):
    line = None
    if k < n:
      t = run["times"][k]
      line = run["captions"][k] or "Settling"
      if len(line) > 58:
        line = line[:56].rstrip() + "…"
      active = [label for lo, hi, label in run["cues"] if lo <= t < hi]
      if active:
        line = "Reach   /   " + next((s for s in reversed(active) if "accepted" in s), active[-1])
      # Retail judge uses the number of physics steps since grab() was installed.
      elapsed = t - run["times"][0] + 1 / fps
      terms = [
        name.replace("_", " ")
        for name, tick in (item["terms"] or {}).items()
        if tick <= elapsed + 1e-8
      ]
      if terms:
        line = "Judge   /   " + ", ".join(terms)
    if line != last:
      if last:
        text(pad + a, pad + k, 20, 47, last, 26, "FFD385" if "   /   " in last else "C8D5E8")
      a, last = k, line
  text(
    n + pad,
    frames,
    20,
    47,
    f"ENDED    /    {item['outcome']}    /    Sim {run['times'][-1]:.1f} s",
    26,
    "FFD385",
    True,
  )
  path.write_text("\n".join(ass) + "\n")


def render(runs, dest):
  fps = runs[0]["fps"]
  if any(r["fps"] != fps for r in runs):
    raise ValueError("Source frame rates differ")
  start = min(r["times"][0] for r in runs)
  offsets = [round((r["times"][0] - start) * float(fps)) for r in runs]
  total = max(len(r["times"]) + offset for r, offset in zip(runs, offsets, strict=True))
  count = len(runs)
  width = {1: 1280, 2: 960, 3: 640, 4: 960}[count]
  h = width * 9 // 16
  header = round(width / 960 * 42) * 2
  height = h + header
  with tempfile.TemporaryDirectory(prefix="qpvid-") as tmp:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-filter_complex_threads", "3"]
    filters = []
    for i, (run, pad) in enumerate(zip(runs, offsets, strict=True)):
      track = Path(tmp) / f"tile{i}.ass"
      subtitles(track, run, width, height, total, pad)
      listing = Path(tmp) / f"clips{i}.txt"
      listing.write_text("".join(f"file '{p}'\n" for p in run["files"]))
      cmd += ["-threads", "2", "-f", "concat", "-safe", "0", "-i", str(listing)]
      tail = total - pad - len(run["times"])
      filters.append(
        f"[{i}:v]scale={width}:{h},setsar=1,pad={width}:{height}:0:{header}:0x111D30,"
        f"tpad=start={pad}:stop={tail}:stop_mode=clone,setpts=N/({fps}*TB),ass={track}[v{i}]"
      )
    if count > 1:
      cols = 2 if count == 4 else count
      layout = "|".join(f"{i % cols * width}_{i // cols * height}" for i in range(count))
      filters.append(
        "".join(f"[v{i}]" for i in range(count)) + f"xstack=inputs={count}:layout={layout}[out]"
      )
    partial = dest.with_suffix(".part.mp4")
    cmd += [
      "-filter_complex",
      ";".join(filters),
      "-map",
      "[out]" if count > 1 else "[v0]",
      "-an",
      "-c:v",
      "libx264",
      "-threads",
      "4",
      "-preset",
      "veryfast",
      "-crf",
      "18",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
      str(partial),
    ]
    subprocess.run(cmd, check=True)
    rate, n, _, _ = probe(partial)
    if rate != fps or n != total:
      raise ValueError(f"Encoded {n} frames at {rate}, expected {total} at {fps}")
    partial.replace(dest)
    print(f"Wrote {dest} ({n} frames at {fps} fps)", flush=True)


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--tasks", nargs="+", choices=["r1", "r2", "r3"], default=["r1", "r2", "r3"])
  ap.add_argument("--modes", default="ABCD", help="Ordered subset, e.g. AB, CD or ACD")
  ap.add_argument("--summary", action="store_true", help="Only write the JSON summary")
  ap.add_argument(
    "--require-all", action="store_true", help="Fail if a selected recording is missing"
  )
  ap.add_argument("--camera")
  ap.add_argument("--replay", action="store_true", help="Use MuJoCo videos from qp_trace_render.py")
  ap.add_argument("--root", type=Path, default=DEFAULT)
  ap.add_argument("--out", type=Path, default=VIDEOS)
  args = ap.parse_args()
  if not args.modes or set(args.modes) - MODES.keys() or len(set(args.modes)) != len(args.modes):
    ap.error("Use a non-repeating sequence of ABCD")
  args.out.mkdir(parents=True, exist_ok=True)
  results = []
  for task in args.tasks:
    runs = []
    camera = args.camera or ("wide" if task == "r3" else "side")
    for mode in args.modes:
      folder = args.root / f"qpnight_{task}_{mode}"
      item, events = summarize(folder, task, mode)
      run = recorded(folder, item, camera, args.replay) if item["status"] == "complete" else None
      if run:
        run["cues"] = aligned(run, events)
        item["aligned_reach_events"] = len(run["cues"])
        runs.append(run)
      results.append(item)
      print(
        task, mode, item["outcome"], "accepted", item["accepted"], "video", bool(run), flush=True
      )
    if args.require_all and len(runs) != len(args.modes):
      ap.error(f"{task} has missing or incomplete recordings")
    if runs and not args.summary:
      tag = "".join(r["summary"]["mode"] for r in runs)
      suffix = "_replay" if args.replay else ""
      render(runs, args.out / f"{task}_{tag}_{camera}{suffix}.mp4")
  suffix = "_replay" if args.replay else ""
  dest = args.out / f"summary_{'_'.join(args.tasks)}_{args.modes}{suffix}.json"
  dest.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
  print(dest)


if __name__ == "__main__":
  main()
