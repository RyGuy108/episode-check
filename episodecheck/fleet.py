"""Fleet statistics: how often people take over, why, and which policy needs them less."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from .model import Episode
from .quality import EpisodeReport
from .stats import binom_two_sided_p, poisson_rate_interval, wilson_interval


@dataclass
class GroupStats:
    key: tuple[str, ...]
    episodes: int
    hours: float                 # robot running time
    autonomous_hours: float      # running time minus human control
    takeovers: int
    rate: float                  # takeovers per autonomous hour
    rate_low: float
    rate_high: float
    successes: int
    graded: int
    success_low: float
    success_high: float
    human_seconds: float
    human_share: float
    human_seconds_per_success: Optional[float]
    unusable: int                # episodes whose recording was rejected

    @property
    def minutes_between(self) -> Optional[float]:
        return 60 * self.autonomous_hours / self.takeovers if self.takeovers else None

    @property
    def success_rate(self) -> Optional[float]:
        return self.successes / self.graded if self.graded else None


@dataclass
class Reason:
    reason: str
    count: int
    human_seconds: float
    share: float


@dataclass
class Comparison:
    field: str
    a: str
    b: str
    rate_a: float
    rate_b: float
    ratio: Optional[float]       # b / a
    p_value: float
    verdict: str


def _key(ep: Episode, by: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(str(getattr(ep, f, "") or ep.meta.get(f, "") or "-") for f in by)


def group_stats(episodes: Iterable[Episode], by: tuple[str, ...] = ("task",),
                reports: Optional[dict[str, EpisodeReport]] = None,
                confidence: float = 0.95) -> list[GroupStats]:
    groups: dict[tuple[str, ...], list[Episode]] = {}
    for ep in episodes:
        groups.setdefault(_key(ep, by), []).append(ep)
    out = []
    for key, eps in sorted(groups.items()):
        secs = sum(e.duration for e in eps)
        human = sum(e.takeover_seconds() for e in eps)
        auto = max(0.0, secs - human) / 3600
        k = sum(len(e.takeovers()) for e in eps)
        lo, hi = poisson_rate_interval(k, auto, confidence)
        graded = [e for e in eps if e.outcome in ("success", "fail")]
        wins = sum(1 for e in graded if e.outcome == "success")
        slo, shi = wilson_interval(wins, len(graded), confidence)
        unusable = sum(1 for e in eps if reports and reports.get(e.id) and reports[e.id].verdict == "reject")
        out.append(GroupStats(
            key=key, episodes=len(eps), hours=secs / 3600, autonomous_hours=auto,
            takeovers=k, rate=k / auto if auto > 0 else 0.0, rate_low=lo, rate_high=hi,
            successes=wins, graded=len(graded), success_low=slo, success_high=shi,
            human_seconds=human, human_share=human / secs if secs else 0.0,
            human_seconds_per_success=human / wins if wins else None, unusable=unusable))
    return out


def reasons(episodes: Iterable[Episode]) -> list[Reason]:
    counts: dict[str, list[float]] = {}
    total = 0.0
    for ep in episodes:
        for e in ep.takeovers():
            end = e.end if e.end is not None else ep.t1
            secs = max(0.0, end - e.start)
            r = e.reason or "unlabeled"
            c = counts.setdefault(r, [0, 0.0])
            c[0] += 1
            c[1] += secs
            total += secs
    out = [Reason(r, int(c[0]), c[1], c[1] / total if total else 0.0) for r, c in counts.items()]
    return sorted(out, key=lambda r: (-r.human_seconds, -r.count, r.reason))


def compare(episodes: list[Episode], field: str, a: str, b: str,
            alpha: float = 0.05) -> Comparison:
    """Exact conditional test of two takeover rates (Poisson, per autonomous hour)."""
    def side(value: str) -> tuple[int, float]:
        eps = [e for e in episodes if str(getattr(e, field, "") or e.meta.get(field, "")) == value]
        k = sum(len(e.takeovers()) for e in eps)
        hours = sum(max(0.0, e.duration - e.takeover_seconds()) for e in eps) / 3600
        return k, hours

    ka, ta = side(a)
    kb, tb = side(b)
    if ta <= 0 or tb <= 0:
        raise ValueError(f"no running time for {field}={a if ta <= 0 else b}")
    ra, rb = ka / ta, kb / tb
    p = binom_two_sided_p(kb, ka + kb, tb / (ta + tb))
    ratio = rb / ra if ra > 0 else None
    if p >= alpha:
        verdict = "no clear difference yet"
    elif rb < ra:
        verdict = f"{b} needs people less often"
    else:
        verdict = f"{b} needs people more often"
    return Comparison(field, a, b, ra, rb, ratio, p, verdict)


def takeover_clips(episodes: Iterable[Episode], reports: dict[str, EpisodeReport],
                   pre: float = 3.0, post: float = 2.0, include_trim: bool = True) -> list[dict]:
    """Moments where a person took over, cut from usable recordings only.

    These are the corrections a policy most needs to learn from. Each clip is
    clamped to the episode's clean window so no clip carries broken video.
    """
    clips = []
    for ep in episodes:
        rep = reports.get(ep.id)
        if rep is None or rep.verdict == "reject" or (rep.verdict == "trim" and not include_trim):
            continue
        lo, hi = rep.keep if rep.keep else (ep.t0, ep.t1)
        for i, e in enumerate(ep.takeovers()):
            end = e.end if e.end is not None else ep.t1
            a, b = max(lo, e.start - pre), min(hi, end + post)
            if b - a <= 0 or e.start < lo or e.start > hi:
                continue
            clips.append({
                "episode": ep.id, "index": i, "robot": ep.robot, "task": ep.task,
                "policy": ep.policy, "reason": e.reason or "unlabeled",
                "start": round(a, 3), "end": round(b, 3),
                "takeover_start": round(e.start, 3), "takeover_end": round(end, 3),
                "clock_fix": {k: {"offset_s": round(a, 5), "per_second": round(s, 7)}
                              for k, (a, s) in rep.corrections.items()},
            })
    return clips
