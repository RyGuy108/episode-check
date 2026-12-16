"""Plain-text, Markdown and JSON output."""
from __future__ import annotations

import json
from collections import Counter
from typing import Optional

from .fleet import Comparison, GroupStats, Reason
from .quality import EpisodeReport

ICON = {"ok": "ok", "fix": "fix", "trim": "trim", "reject": "REJECT"}


def scan_summary(reports: list[EpisodeReport]) -> str:
    c = Counter(r.verdict for r in reports)
    total = sum(r.episode.duration for r in reports)
    usable = sum(r.keep_seconds if r.verdict == "trim" else r.episode.duration
                 for r in reports if r.verdict != "reject")
    parts = [f"{c[v]} {v}" for v in ("ok", "fix", "trim", "reject") if c[v]]
    return (f"{len(reports)} episodes: " + ", ".join(parts) +
            f". Usable time {usable / 60:.1f} of {total / 60:.1f} min ({usable / total:.0%})."
            if total else f"{len(reports)} episodes")


def scan_markdown(reports: list[EpisodeReport], details: bool = True) -> str:
    lines = ["# Episode check", "", scan_summary(reports), "",
             "| Episode | Robot | Task | Verdict | Keep | Problems |",
             "|---|---|---|---|---|---|"]
    for r in reports:
        ep = r.episode
        keep = f"{r.keep[0] - ep.t0:.1f}s to {r.keep[1] - ep.t0:.1f}s" if r.verdict == "trim" and r.keep else ""
        probs = "; ".join(i.message for i in r.issues if i.severity == "error") or \
            "; ".join(i.message for i in r.issues) or ""
        lines.append(f"| {ep.id} | {ep.robot} | {ep.task} | {ICON[r.verdict]} | {keep} | {probs} |")
    if details:
        sync_rows = [(r.episode.id, s) for r in reports for s in r.sync if s.status != "ok"]
        if sync_rows:
            lines += ["", "## Camera sync", "",
                      "| Episode | Camera | Offset at start | Drift | Worst | Left after fix | How measured | Status |",
                      "|---|---|---|---|---|---|---|---|"]
            for eid, s in sync_rows:
                lines.append(f"| {eid} | {s.stream} vs {s.reference} | {s.offset_ms:+.1f} ms | "
                             f"{s.drift_ms_per_min:+.2f} ms/min | {s.worst_ms:.0f} ms | {s.residual_ms:.1f} ms | "
                             f"{s.method} | {s.status} |")
    return "\n".join(lines) + "\n"


def scan_text(reports: list[EpisodeReport]) -> str:
    lines = [scan_summary(reports), ""]
    clean = 0
    for r in reports:
        ep = r.episode
        if r.verdict == "ok" and not r.issues:
            clean += 1
            continue
        head = f"{ICON[r.verdict]:<7}{ep.id}"
        if r.verdict == "trim" and r.keep:
            head += f"  keep {r.keep[0] - ep.t0:.1f}s to {r.keep[1] - ep.t0:.1f}s"
        lines.append(head)
        for i in r.issues:
            lines.append(f"         {i.severity:<5} {i.message}")
    if clean:
        lines += ["", f"{clean} clean episodes not shown."]
    return "\n".join(lines) + "\n"


def scan_json(reports: list[EpisodeReport]) -> str:
    out = []
    for r in reports:
        ep = r.episode
        out.append({
            "episode": ep.id, "robot": ep.robot, "task": ep.task, "policy": ep.policy,
            "verdict": r.verdict, "duration": round(ep.duration, 3),
            "keep": [round(r.keep[0], 3), round(r.keep[1], 3)] if r.keep else None,
            "fixes": r.fixes,
            "clock_fix": {k: {"offset_s": round(a, 5), "per_second": round(s, 7)}
                          for k, (a, s) in r.corrections.items()},
            "issues": [i.__dict__ for i in r.issues],
            "streams": [{"name": h.name, "frames": h.frames, "dropped": h.dropped,
                         "drop_rate": round(h.drop_rate, 5), "median_rate": round(h.median_rate, 3),
                         "nominal_rate": h.nominal_rate, "late_start": round(h.late_start, 3),
                         "early_end": round(h.early_end, 3)} for h in r.streams],
            "sync": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.__dict__.items()}
                     for s in r.sync],
        })
    return json.dumps({"summary": scan_summary(reports), "episodes": out}, indent=2)


def _fmt(x: Optional[float], spec: str, none: str = "-") -> str:
    return none if x is None else format(x, spec)


def fleet_text(stats: list[GroupStats], by: tuple[str, ...], why: list[Reason],
               cmp: Optional[Comparison], confidence: float) -> str:
    head = " / ".join(by)
    lines = [f"{head:<28}{'eps':>5}{'auto h':>8}{'takeovers':>11}{'per hour':>10}"
             f"{'  ' + format(confidence, '.0%') + ' range':>18}{'min apart':>11}{'success':>9}"
             f"{'human %':>9}{'human s/win':>13}"]
    for s in stats:
        rng = f"{s.rate_low:.1f} to {s.rate_high:.1f}"
        sr = _fmt(s.success_rate, ".0%")
        lines.append(f"{' / '.join(s.key):<28}{s.episodes:>5}{s.autonomous_hours:>8.2f}{s.takeovers:>11}"
                     f"{s.rate:>10.1f}{rng:>18}{_fmt(s.minutes_between, '.1f'):>11}{sr:>9}"
                     f"{s.human_share:>9.1%}{_fmt(s.human_seconds_per_success, '.1f'):>13}")
    if why:
        lines += ["", "Why people took over (by human time):"]
        for r in why[:8]:
            lines.append(f"  {r.reason:<24}{r.count:>4} times  {r.human_seconds:>7.1f}s  {r.share:>5.0%}")
    if cmp:
        ratio = "-" if cmp.ratio is None else f"{cmp.ratio:.2f}x"
        lines += ["", f"{cmp.field} {cmp.b} vs {cmp.a}: {cmp.rate_b:.1f} vs {cmp.rate_a:.1f} takeovers per hour "
                      f"({ratio}), p = {cmp.p_value:.3f}: {cmp.verdict}"]
    return "\n".join(lines) + "\n"


def fleet_json(stats: list[GroupStats], by: tuple[str, ...], why: list[Reason],
               cmp: Optional[Comparison]) -> str:
    return json.dumps({
        "by": list(by),
        "groups": [{**{k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.__dict__.items()},
                    "key": list(s.key), "minutes_between": s.minutes_between,
                    "success_rate": s.success_rate} for s in stats],
        "reasons": [r.__dict__ for r in why],
        "comparison": cmp.__dict__ if cmp else None,
    }, indent=2)
