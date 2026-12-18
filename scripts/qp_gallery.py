"""Static Korean gallery for the overnight QP comparison, read only from files already on disk.

uv run python scripts/qp_gallery.py

Writes outputs/overnight/index.html with relative links, no external assets. It launches nothing
(no benchmark, Isaac, agent or network) and only reads finished or in-progress outputs. Re-run it
after the experiments finish; every section is rebuilt from the current files. After writing, each
local href/src is checked and the script exits non-zero if one is missing.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote, unquote

import qp_comparison as qc

ROOT = Path(__file__).resolve().parents[1]
OV = ROOT / "outputs" / "overnight"
DEX = ROOT / "outputs" / "dexbench"
VIDEOS = OV / "videos"
MIN_VIDEO = 10_000  # bytes; smaller files are aborted encodes (e.g. the 48 B RTX-timeout clip)
CLIP = re.compile(r"^(r[123])_([ABCD]+)_([a-z]+)(_replay)?\.mp4$")

MODE_KO = {
  "A": "Legacy 기하 (기존 충돌 모델)",
  "B": "BVH 기하",
  "C": "BVH + 로컬 복구",
  "D": "BVH + 에이전트 복구",
}
SOURCE_KO = {"local": "로컬 rollout", "agent": "에이전트"}
STATUS_KO = {"complete": "완료", "incomplete": "미완료·진행 중", "missing": "없음", "dry run": "드라이런"}
EVENT_KO = {
  "started": "시작", "predicted_stall": "정체 예측", "request": "요청", "expired": "만료",
  "response": "응답", "accepted": "적용", "rejected": "거절", "resumed": "원래 목표 복귀",
  "goal_reached": "목표 도달", "progress": "진행", "motion_stalled": "정체", "plan_invalidated": "계획 무효화",
  "stalled": "정체", "infeasible": "QP 불가능", "cancelled": "취소",
}
REASON_KO = {
  "stale_or_duplicate": "늦거나 중복된 응답", "stale_rollout": "오래된 rollout",
  "failed_validation": "rollout 검증 실패", "new penetration": "새 관통",
}
# Recovery runs on the synthetic U-shaped obstacle (scripts/qp_async_demo.py), in display order.
RECOVERY = [
  ("standard", "1. 합성 장면 복구 비교 (50 Hz, A·B·C 로컬, D mock)",
   ["합성 U자 장애물", "MuJoCo 운동학 재생", "Isaac 아님", "QP 50 Hz", "실시간 1×"],
   "A·B는 복구 없음, C는 로컬 rollout만, D 계열은 mock 파일 에이전트(응답 지연 0.1 / 2 / 20 s / 응답 없음)와 "
   "로컬 rollout을 함께 씁니다. 영상은 A·B·C·D 네 칸만 보여 주고, 표에는 D2·D20·Dnone도 있습니다."),
  ("real2", "2. 합성 장면 + Astra 에이전트 단독 (1/140 실시간)",
   ["합성 U자 장애물", "MuJoCo 운동학", "Isaac 아님", "Astra 에이전트 단독 (로컬 채택 끔)", "1/140 실시간"],
   "로컬 후보 채택을 끄고(agent-only) 에이전트 제안만 rollout으로 검증해 적용합니다. 에이전트 응답 시간을 "
   "벌기 위해 시뮬레이션 1초를 벽시계 140초로 늦췄습니다."),
  ("real1", "3. Astra 에이전트 단독, 시도 1 (1/30 실시간)",
   ["합성 U자 장애물", "MuJoCo 운동학", "Isaac 아님", "Astra 에이전트 단독", "1/30 실시간"],
   "real2보다 먼저 1/30 속도로 돌린 시도입니다. 에이전트 응답이 늦거나 검증에 걸려 적용된 웨이포인트가 없었습니다."),
]
REPORTS = [
  ("종합 보고서", ["REPORT.md"]),
  ("정리된 벤치마크 요약", ["bench/clean/summary.md"]),
  ("QP 변경 전 리테일 실행 결과", ["bench/prior_outcomes.md"]),
  ("QP 박스 기하 vs 메시 대조", ["mesh/README.md"]),
]

CSS = """
:root{--bg:#0f1724;--panel:#172235;--line:#2a3a55;--text:#e8eef7;--dim:#9fb0c8;--ok:#3ccf91;--bad:#ff7a6b;
--warn:#ffc65c;--info:#7fb6ff;--A:#b8c5dc;--B:#54e0d2;--C:#f5c45d;--D:#caaaff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.6 "Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif}
main{max-width:1240px;margin:0 auto;padding:28px 22px 60px}h1{font-size:26px;margin:0 0 4px}
h2{font-size:21px;margin:40px 0 10px;padding-top:12px;border-top:1px solid var(--line)}h3{font-size:17px;margin:22px 0 8px}
a{color:var(--info)}.dim{color:var(--dim)}.small{font-size:13px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}
.badge{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:1px 10px;margin:2px 4px 2px 0;
font-size:12.5px;color:var(--dim)}.badge.src{border-color:var(--info);color:var(--info)}
.badge.replay{border-color:var(--warn);color:var(--warn)}.badge.fail{border-color:var(--bad);color:var(--bad)}
.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}.warn{color:var(--warn);font-weight:600}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13.5px}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{color:var(--dim);font-weight:600;white-space:nowrap}td.num{text-align:right;font-variant-numeric:tabular-nums}
video{width:100%;max-height:720px;background:#000;border-radius:8px;border:1px solid var(--line)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:14px}
.m{font-weight:700}.mA{color:var(--A)}.mB{color:var(--B)}.mC{color:var(--C)}.mD{color:var(--D)}
code{background:#0b1220;padding:1px 5px;border-radius:4px;font-size:13px}details summary{cursor:pointer;color:var(--dim)}
ul{margin:6px 0;padding-left:22px}nav a{margin-right:14px}
"""


def esc(x):
  return html.escape(str(x), quote=True)


def load(path):
  try:
    return json.loads(path.read_text())
  except (OSError, ValueError):
    return None


def jsonl(path):
  return list(qc.lines(path)) if path.exists() else []


class Page:
  def __init__(self, out):
    self.base = out.parent
    self.parts = []

  def add(self, *chunks):
    self.parts.extend(chunks)

  def url(self, path):
    return quote(os.path.relpath(path, self.base).replace(os.sep, "/"))

  def link(self, path, text=None):
    if not path.exists():
      return f'<span class="dim">{esc(text or path.name)} (없음)</span>'
    return f'<a href="{self.url(path)}">{esc(text or path.name)}</a>'

  def video(self, path, caption):
    return (f'<figure class="panel"><video controls muted preload="metadata" src="{self.url(path)}"></video>'
            f'<figcaption class="small">{caption} · {self.link(path, "파일 열기")} '
            f'<span class="dim">({path.stat().st_size / 1e6:.1f} MB)</span></figcaption></figure>')


def badges(items, cls=""):
  return "".join(f'<span class="badge {cls}">{esc(b)}</span>' for b in items)


def mode_tag(mode):
  return f'<span class="m m{esc(mode[0])}">{esc(mode)}</span>'


def valid_video(path):
  return path.is_file() and path.stat().st_size >= MIN_VIDEO


def table(head, rows, num=()):
  out = ["<table><tr>", *(f"<th>{esc(h)}</th>" for h in head), "</tr>"]
  for row in rows:
    out.append("<tr>")
    for i, cell in enumerate(row):
      out.append(f'<td class="num">{cell}</td>' if i in num else f"<td>{cell}</td>")
    out.append("</tr>")
  out.append("</table>")
  return "".join(out)


def fmt(x, nd=1):
  if x is None:
    return "—"
  try:
    return f"{float(x):.{nd}f}"
  except (TypeError, ValueError):
    return esc(x)


def sources_ko(sources):
  if not sources:
    return '<span class="dim">없음</span>'
  counts = Counter(sources)
  return ", ".join(f"{esc(SOURCE_KO.get(s, s))} {n}회" for s, n in counts.items())


# ---------------------------------------------------------------- header and reports

def header(page, now):
  page.add(
    "<h1>QP 야간 비교 갤러리</h1>",
    f'<p class="dim">생성 {esc(now)} · <code>uv run python scripts/qp_gallery.py</code> 로 다시 만듭니다. '
    "모든 링크는 이 파일 기준 상대 경로이며 외부 자산은 없습니다.</p>",
    '<nav class="small"><a href="#reports">보고서</a><a href="#recovery">합성 복구</a>'
    '<a href="#isaac">Isaac R1–R3</a><a href="#r3kin">R3 운동학</a><a href="#failed">실패한 실행</a></nav>',
    '<div class="panel"><b>모드 범례</b><ul>',
    *(f"<li>{mode_tag(m)} {esc(t)}</li>" for m, t in MODE_KO.items()),
    "</ul><p class=\"small\">D의 에이전트는 장면마다 다릅니다: 합성 장면 1번은 <b>mock</b> 파일 에이전트, "
    "합성 장면 2·3번과 Isaac R1–R3는 <b>Astra</b>. <b>적용 출처</b>는 실제로 제어기에 들어간 웨이포인트를 누가 냈는지 "
    "(<i>로컬 rollout</i> 또는 <i>에이전트</i>)를 뜻하며, 요청·응답 횟수와는 다릅니다. "
    "영상의 시간축은 시뮬레이션 시간입니다.</p>"
    '<p class="small dim">포함하지 않은 것: <code>outputs/overnight/trap</code> 및 <code>sv_trap_*</code> (오래된 결과), '
    "<code>recovery/trial1</code> (standard 이전 시험), 더 많은 모드를 담은 영상으로 대체된 이전 클립.</p></div>",
  )


def reports(page):
  items = []
  for label, candidates in REPORTS:
    path = next((OV / c for c in candidates if (OV / c).exists()), None)
    if path:
      items.append(f"<li>{esc(label)}: {page.link(path, candidates[0])}</li>")
    else:
      items.append(f'<li>{esc(label)}: <span class="dim">{esc(candidates[0])} 아직 없음 (생성 후 다시 실행)</span></li>')
  page.add('<h2 id="reports">보고서</h2><ul>', *items, "</ul>")


# ---------------------------------------------------------------- synthetic recovery

def live_events(folder):
  """Summary of an unfinished run from its supervisor log (no report.json yet)."""
  events = jsonl(folder / "supervisor.jsonl")
  kinds = Counter(e.get("event") for e in events if e.get("event") != "rollout")
  accepted = [e.get("source", "?") for e in events if e.get("event") == "accepted"]
  reasons = [e.get("reason") for e in events if e.get("event") == "rejected"]
  last_t = max((e.get("t", 0) or 0 for e in events), default=None)
  replies = len(list((folder / "agent_async").glob("resp_*.json")))
  return kinds, accepted, reasons, last_t, replies


def recovery_rows(page, folder, report, clearance):
  rows = []
  for mode, row in report.items():
    res = row.get("result") or {}
    label = row.get("label", "")
    if row.get("policy") == "mock":
      delay = row.get("mock_delay")
      label += " (mock 응답 없음)" if delay == "none" else f" (mock 지연 {float(delay):g} s)"
    ok = row.get("reached")
    outcome = '<span class="ok">도달</span>' if ok else (
      f'<span class="bad">{"정체" if res.get("stalled") else "실패"}</span>')
    cl = (clearance or {}).get(mode) or {}
    events = " → ".join(EVENT_KO.get(e, e) for e in row.get("events", [])) or '<span class="dim">없음</span>'
    reasons = ", ".join(REASON_KO.get(r, r) for r in row.get("rejections", [])) or "—"
    pace = row.get("pace", 1) or 1
    rows.append([
      mode_tag(mode), esc(label), esc(row.get("policy")), f"1/{pace:g}" if pace != 1 else "1×", outcome,
      fmt(row.get("error_mm")), fmt(row.get("sim_s"), 2), fmt(row.get("wall_s"), 1),
      fmt(cl.get("slack_mm"), 2), esc(res.get("closest", "—")), sources_ko(row.get("accepted_sources")),
      events, esc(reasons), page.link(folder / f"mode_{mode}" / "result.json", "result.json"),
    ])
  return table(["모드", "설명", "감독", "속도", "결과", "최종 오차 mm", "시뮬 s", "벽시계 s", "최소 slack mm",
                "가장 가까운 쌍", "적용 출처", "감독 이벤트", "거절 사유", "원본"], rows, num=(5, 6, 7, 8))


def predictions(clearance):
  rows = []
  for mode, item in (clearance or {}).items():
    for p in item.get("predictions", [])[:12]:
      prop = p.get("proposal") or {}
      xyz = prop.get("xyz")
      rows.append([
        mode_tag(mode), fmt(p.get("t"), 2), esc(prop.get("action", "—")),
        esc("—" if xyz is None else ", ".join(f"{v:.3f}" for v in xyz)),
        '<span class="ok">통과</span>' if p.get("accepted") else '<span class="bad">불합격</span>',
        esc(REASON_KO.get(p.get("reason"), p.get("reason") or "—")), fmt(p.get("slack_mm"), 2), esc(p.get("tightest", "—")),
      ])
  if not rows:
    return ""
  return ("<details><summary>rollout 검증 기록 (예측 단계의 통과 여부이며, 실제 적용은 위 표의 ‘적용 출처’)</summary>"
          + table(["모드", "t s", "제안", "xyz", "검증", "사유", "예측 slack mm", "가장 가까운 쌍"], rows, num=(1, 6))
          + "</details>")


def recovery(page):
  page.add('<h2 id="recovery">합성 장면 복구 (MuJoCo 운동학)</h2>',
           '<p class="small dim">캔을 들고 U자 장애물을 지나 목표(허용 오차 30 mm)까지 옮기는 합성 장면입니다. '
           "<code>scripts/qp_async_demo.py</code>가 기록한 명령 궤적을 MuJoCo로 다시 그린 운동학 영상이며 Isaac 물리·카메라가 아닙니다.</p>")
  for name, title, tags, note in RECOVERY:
    folder = OV / "recovery" / name
    report = load(folder / "report.json")
    clearance = load(folder / "clearance.json")
    failed = bool(report) and not any(r.get("reached") for r in report.values())
    status = ("" if not folder.exists() else
              ' <span class="badge fail">실패</span>' if failed else
              ' <span class="badge">완료</span>' if report else ' <span class="badge replay">진행 중</span>')
    page.add(f"<h3>{esc(title)}{status}</h3>", f"<div>{badges(tags)}</div>", f'<p class="small">{esc(note)}</p>')
    if not folder.exists():
      page.add('<p class="dim">폴더 없음.</p>')
      continue
    movie = folder / "recovery.mp4"
    if valid_video(movie):
      page.add(page.video(movie, f"{esc(title)} — 운동학 재생 (Isaac 아님)"))
    else:
      page.add('<p class="dim">영상 아직 없음 (실행이 끝나고 렌더된 뒤 이 페이지를 다시 생성하세요).</p>')
    if report:
      page.add(recovery_rows(page, folder, report, clearance), predictions(clearance))
      mock = [r for r in report.values() if r.get("policy") == "mock"]
      if mock and all(set(r.get("accepted_sources", [])) <= {"local"} for r in mock):
        page.add('<p class="small warn">D 계열(mock)에서 실제로 적용된 웨이포인트는 모두 로컬 rollout 출처입니다. '
                 "mock 응답은 요청이 만료된 뒤에 와서 무시되었거나(지연 0.1 / 2 / 20 s) 아예 오지 않았습니다(Dnone). "
                 "즉 이 표의 D 성공은 에이전트 덕이 아닙니다.</p>")
      if any(r.get("agent_only") for r in report.values()):
        applied = [s for r in report.values() for s in r.get("accepted_sources", [])]
        page.add(f'<p class="small">에이전트 단독 실행: 적용된 웨이포인트 {sources_ko(applied)}.</p>')
    else:
      kinds, accepted, reasons, last_t, replies = live_events(folder / "mode_D")
      if kinds:
        page.add('<div class="panel small"><b>진행 중 (report.json 없음)</b> — 감독 로그 기준 '
                 f"마지막 시뮬 t {fmt(last_t, 2)} s · 에이전트 응답 파일 {replies}개 · "
                 f"적용 출처: {sources_ko(accepted)} · 이벤트: "
                 + ", ".join(f"{esc(EVENT_KO.get(k, k))} {n}" for k, n in kinds.items())
                 + (f" · 거절 사유: {esc(', '.join(REASON_KO.get(r, r) for r in reasons))}" if reasons else "")
                 + "</div>")
    links = [page.link(folder / f) for f in ("report.json", "clearance.json", "run.log") if (folder / f).exists()]
    links += [page.link(folder / f) for f in ("detour.png", "final.png") if (folder / f).exists()]
    if (folder / "mode_D" / "supervisor.jsonl").exists():
      links.append(page.link(folder / "mode_D" / "supervisor.jsonl", "mode_D/supervisor.jsonl"))
    if links:
      page.add(f'<p class="small">원본: {" · ".join(links)}</p>')


# ---------------------------------------------------------------- Isaac R1-R3

def clip_index():
  clips = {}
  for path in sorted(VIDEOS.glob("*.mp4")):
    m = CLIP.match(path.name)
    if m and valid_video(path):
      task, modes, camera, replay = m.groups()
      clips.setdefault(task, []).append(dict(path=path, modes=modes, camera=camera, replay=bool(replay)))
  for items in clips.values():
    # Most modes first, then the real Isaac camera over a replay, then the newest file.
    items.sort(key=lambda c: (len(c["modes"]), not c["replay"], c["path"].stat().st_mtime), reverse=True)
  return clips


def video_issues():
  """Camera problems recorded by qp_comparison.py, newest summary wins."""
  issues = {}
  for path in sorted(VIDEOS.glob("summary_*.json"), key=lambda p: p.stat().st_mtime):
    for item in load(path) or []:
      key = (item.get("task"), item.get("mode"))
      if item.get("video_issue"):
        issues[key] = item["video_issue"]
      elif item.get("clips") and item.get("source") == "Isaac camera":
        issues.pop(key, None)  # a later MuJoCo replay does not fix the Isaac camera
  return issues


def outcome_ko(item):
  out = item["outcome"]
  if out == "Success":
    return '<span class="ok">성공</span>'
  if out == "Failed":
    return '<span class="bad">실패</span>'
  m = re.match(r"(\d+)/5 placed, (\d+) on target", out)
  if m:
    return f"{m[1]}/5 배치, 목표 위 {m[2]}"
  return f'<span class="dim">{esc(STATUS_KO.get(out, out))}</span>'


def attempts_ko(item):
  parts = []
  for a in item["attempts"]:
    bits = [f"#{a.get('attempt', '?')}", esc(a.get("object") or a.get("carton") or "")]
    if "pick" in a:
      bits.append(f"pick {esc(a['pick'])}")
    for key in ("rise_mm", "rise"):
      if key in a:
        bits.append(f"상승 {fmt(a[key])}{' mm' if key == 'rise_mm' else ''}")
    for key, ko in (("carried", "운반"), ("placed", "배치"), ("on_target", "목표 위")):
      if key in a:
        bits.append(f"{ko} {'예' if a[key] else '아니오'}")
    if "sim_s" in a:
      bits.append(f"시뮬 {fmt(a['sim_s'])} s")
    parts.append(" ".join(b for b in bits if b))
  return "<br>".join(parts) or "—"


def isaac(page):
  page.add('<h2 id="isaac">Isaac DexBench R1–R3</h2>',
           '<p class="small dim">작업마다 모드를 가장 많이 담은 영상 하나만 보여 줍니다. '
           "<b>Isaac 카메라</b> 영상은 Isaac Sim이 직접 렌더한 것이고, 파일 이름이 <code>_replay</code>로 끝나는 영상은 "
           "<b>기록된 Isaac 자세를 MuJoCo로 다시 그린 재생</b>이며 Isaac 카메라 영상이 아닙니다. "
           "표는 영상과 별개로 <code>outputs/dexbench/qpnight_*</code>의 원본 보고서를 지금 다시 읽은 결과입니다.</p>")
  clips, issues = clip_index(), video_issues()
  for task in ("r1", "r2", "r3"):
    items = []
    for mode in "ABCD":
      folder = DEX / f"qpnight_{task}_{mode}"
      item, _ = qc.summarize(folder, task, mode)
      items.append((mode, folder, item))
    page.add(f"<h3>{task.upper()}</h3>")
    best = (clips.get(task) or [None])[0]
    if best:
      kind = (badges(["MuJoCo 재생 · 기록된 Isaac 자세 · Isaac 카메라 아님"], "replay") if best["replay"]
              else badges(["Isaac 카메라"], "src"))
      modes = ", ".join(best["modes"])
      tags = badges(["모드 " + modes, "카메라 " + best["camera"]])
      page.add(f"<div>{kind}{tags}</div>",
               page.video(best["path"], f"{task.upper()} · 모드 {esc(modes)} · "
                          + ("MuJoCo 재생 (Isaac 카메라 아님)" if best["replay"] else "Isaac 카메라")))
      done = [m for m, _, it in items if it["status"] == "complete" and m not in best["modes"]]
      if done:
        page.add(f'<p class="small warn">영상에 없는 완료 모드: {", ".join(done)} — 영상을 다시 렌더한 뒤 이 페이지를 재생성하세요.</p>')
      older = [c["path"].name for c in clips[task][1:]]
      if older:
        page.add(f'<p class="small dim">대체되어 넣지 않은 클립: {esc(", ".join(older))}</p>')
    else:
      page.add('<p class="dim">유효한 비교 영상 아직 없음.</p>')
    rows = []
    for mode, folder, item in items:
      report = folder / ("multi_goals.json" if task == "r3" else "report.json")
      links = [page.link(report)] if report.exists() else []
      links += [page.link(folder / f) for f in ("supervisor.jsonl", "log.txt") if (folder / f).exists()]
      terms = item.get("terms") or {}
      acts = Counter(f"{SOURCE_KO.get(i['source'], i['source'])} {i['action']}" for i in item["interventions"])
      applied = ", ".join(f"{esc(k)} {n}회" for k, n in acts.items()) or '<span class="dim">없음</span>'
      issue = issues.get((task, mode))
      rows.append([
        mode_tag(mode) + f' <span class="small dim">{esc(MODE_KO[mode])}{" (Astra)" if mode == "D" else ""}</span>',
        esc(STATUS_KO.get(item["status"], item["status"])), outcome_ko(item), attempts_ko(item),
        esc(", ".join(f"{k} {v} s" for k, v in terms.items()) or "—"), applied,
        f'<span class="warn">{esc(issue)}</span>' if issue else "—", " · ".join(links) or "—",
      ])
    page.add(table(["모드", "상태", "결과", "시도", "판정 항목 (발생 시각)", "적용 출처 · 동작", "영상 문제", "원본"], rows))
    for mode, _, item in items:
      if mode in "CD" and item["status"] == "complete":
        applied = Counter(i["source"] for i in item["interventions"])
        page.add(f'<p class="small">{mode_tag(mode)} 적용된 웨이포인트: 로컬 rollout {applied.get("local", 0)}회, '
                 f'에이전트 {applied.get("agent", 0)}회.</p>')


# ---------------------------------------------------------------- R3 kinematic replay

def r3_kinematic(page):
  page.add('<h2 id="r3kin">R3 운동학 재생 (선택)</h2>',
           '<p class="small dim">같은 시작 상태에서 Legacy(A)와 BVH(B) QP 백엔드만 비교한 운동학 MuJoCo 재생입니다. '
           "Isaac 물리·카메라가 아니며 복구(C·D)는 들어 있지 않습니다.</p>")
  folders = sorted(p.parent for p in (OV / "r3").glob("*/compare.json"))
  if not folders:
    page.add('<p class="dim">결과 없음.</p>')
    return
  for folder in folders:
    data = load(folder / "compare.json") or {}
    page.add(f"<h3>{esc(folder.name)}</h3>",
             f"<div>{badges(['MuJoCo 운동학', 'Isaac 아님', 'A vs B'])}</div>")
    rows = []
    for attempt, item in data.items():
      pair = next(iter((item.get("pairs") or {}).values()), {})  # {"legacy vs bvh": {...}}
      for backend, b in (item.get("backends") or {}).items():
        rows.append([
          esc(attempt), mode_tag("A" if backend == "legacy" else "B") + f" {esc(backend)}",
          f"{b.get('reached')}/{b.get('goals')}", esc(" ".join(b.get("outcome", []))), fmt(b.get("final_error_mm")),
          f"{fmt(b.get('qp_ms_mean'), 2)} / {fmt(b.get('qp_ms_median'), 2)} / {fmt(b.get('qp_ms_p95'), 2)}",
          fmt(b.get("sim_s"), 2), fmt(b.get("wall_s"), 2),
          "예" if pair.get("same_outcomes") else ("아니오" if pair else "—"),
        ])
    page.add(table(["시도", "백엔드", "도달 목표", "목표별 결과", "최종 오차 mm", "QP ms 평균/중앙/p95", "시뮬 s",
                    "벽시계 s", "A·B 결과 동일"], rows, num=(4, 6, 7)))
    movies = [p for p in sorted(folder.glob("kin_a*.mp4")) if valid_video(p)]
    if movies:
      page.add('<div class="grid">', *(page.video(p, f"{esc(folder.name)} · {esc(p.stem)} · 운동학 재생 (Isaac 아님)")
                                         for p in movies), "</div>")
    links = [page.link(folder / f) for f in ("compare.md", "compare.json", "command.txt") if (folder / f).exists()]
    page.add(f'<p class="small">원본: {" · ".join(links)}</p>')


# ---------------------------------------------------------------- failures

def diagnose(log):
  if not log.exists():
    return "로그 없음"
  with log.open("rb") as f:
    f.seek(max(0, log.stat().st_size - 200_000))
    tail = f.read().decode(errors="replace")
  if "exit code 139" in tail or "[Fatal]" in tail:
    return "Isaac 시작 중 충돌 (exit code 139, segfault)"
  if "RTX streaming did not complete" in tail:
    return "RTX 스트리밍 대기 시간 초과 반복으로 중단"
  return "원인 불명 (로그 확인)"


def failures(page):
  page.add('<h2 id="failed">실패·중단된 실행</h2>',
           '<p class="small dim">결과에 섞지 않도록 따로 모았습니다. 같은 작업·모드를 다시 실행한 결과는 위 표에 있습니다.</p>')
  rows = []
  for folder in sorted(p for p in OV.iterdir() if p.is_dir() and re.match(r"^r[123]_[ABCD]_", p.name)):
    task, mode = folder.name.split("_")[:2]
    broken = [f"{p.name} ({p.stat().st_size} B, 손상)" for p in folder.glob("*.mp4") if not valid_video(p)]
    rows.append([esc(task.upper()), mode_tag(mode), esc("Isaac DexBench"), esc(diagnose(folder / "log.txt")),
                 esc(", ".join(broken) or "—"), page.link(folder / "log.txt", f"{folder.name}/log.txt")])
  for name, *_ in RECOVERY:
    folder = OV / "recovery" / name
    report = load(folder / "report.json")
    if report and not any(r.get("reached") for r in report.values()):
      why = sorted({REASON_KO.get(r, r) for row in report.values() for r in row.get("rejections", [])})
      rows.append([esc(f"합성 {name}"), mode_tag("D"), esc("MuJoCo 운동학 (Astra)"),
                   esc("목표 미도달, 적용된 웨이포인트 없음; 거절: " + ", ".join(why)), "—",
                   page.link(folder / "report.json", f"recovery/{name}/report.json")])
  bridge = sorted(p for p in OV.glob("bridge_*.log") if p.stat().st_size)
  page.add(table(["작업", "모드", "환경", "원인", "영상", "로그"], rows) if rows else '<p class="dim">없음.</p>')
  if bridge:
    page.add(f'<p class="small">에이전트 브리지 로그: {" · ".join(page.link(p) for p in bridge)}</p>')


# ---------------------------------------------------------------- output

def check_links(out):
  text = out.read_text()
  missing = []
  for ref in re.findall(r'(?:href|src)="([^"#]+)"', text):
    if "://" in ref or ref.startswith(("mailto:", "data:")):
      missing.append(f"external {ref}")
    elif not (out.parent / unquote(ref)).exists():
      missing.append(ref)
  return missing, len(re.findall(r'(?:href|src)="', text))


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--out", type=Path, default=OV / "index.html")
  args = ap.parse_args()
  out = args.out.resolve()
  page = Page(out)
  now = time.strftime("%Y-%m-%d %H:%M:%S %Z")
  page.add('<!doctype html><html lang="ko"><head><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width,initial-scale=1">'
           f"<title>QP 야간 비교 갤러리</title><style>{CSS}</style></head><body><main>")
  header(page, now)
  reports(page)
  recovery(page)
  isaac(page)
  r3_kinematic(page)
  failures(page)
  page.add('<p class="small dim" style="margin-top:40px">scripts/qp_gallery.py 가 생성. 외부 자산·네트워크 없음.</p>',
           "</main></body></html>")
  out.write_text("\n".join(page.parts), encoding="utf-8")
  missing, total = check_links(out)
  print(f"Wrote {out} ({total} local links)")
  if missing:
    print("Broken links:", *missing, sep="\n  ")
    sys.exit(1)


if __name__ == "__main__":
  main()
