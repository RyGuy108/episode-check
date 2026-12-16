"""Per-episode recording checks: dropped frames, rate, coverage and camera sync."""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Optional

from .model import Episode, Stream
from .stats import linear_slope, median


@dataclass
class Config:
    gap_factor: float = 1.5          # a step longer than this many periods is a gap
    cut_drop_run: int = 3            # a gap missing this many frames or more is cut out
    rate_tolerance: float = 0.05     # median rate this far off nominal is flagged
    sync_tolerance_ms: float = 20.0  # cameras further apart than this are out of sync
    edge_tolerance_s: float = 0.25   # late start or early end shorter than this is ignored
    min_keep_fraction: float = 0.6   # trim only if the clean window keeps this much
    min_keep_seconds: float = 3.0
    reference: Optional[str] = None  # stream used as the sync reference
    required: tuple[str, ...] = ()


@dataclass
class Issue:
    severity: str        # error | warn
    stream: str
    code: str
    message: str


@dataclass
class StreamHealth:
    name: str
    kind: str
    frames: int
    nominal_rate: Optional[float]
    median_rate: float
    gaps: list[tuple[float, float, int]]   # (from, to, frames missing)
    dropped: int
    drop_rate: float
    out_of_order: int
    duplicates: int
    late_start: float
    early_end: float


@dataclass
class SyncResult:
    stream: str
    reference: str
    offset_ms: float          # offset at the start of the episode
    drift_ms_per_min: float
    worst_ms: float           # largest offset before any correction
    residual_ms: float        # what is left after a straight-line correction
    method: str               # marks | nearest
    status: str               # ok | shift | drift | jump | unstable


@dataclass
class EpisodeReport:
    episode: Episode
    verdict: str                         # ok | fix | trim | reject
    streams: list[StreamHealth]
    sync: list[SyncResult]
    issues: list[Issue]
    bad: list[tuple[float, float]]
    keep: Optional[tuple[float, float]]
    # stream -> (seconds to subtract at episode start, seconds gained per second)
    corrections: dict[str, tuple[float, float]] = field(default_factory=dict)
    fixes: list[str] = field(default_factory=list)

    @property
    def keep_seconds(self) -> float:
        return self.keep[1] - self.keep[0] if self.keep else 0.0

    def correct(self, stream: str, t: float) -> float:
        """Map a raw timestamp of `stream` onto the reference clock."""
        if stream not in self.corrections:
            return t
        a, slope = self.corrections[stream]
        return t - (a + slope * (t - self.episode.t0))


def _period(stream: Stream) -> float:
    if stream.rate:
        return 1.0 / stream.rate
    steps = [b - a for a, b in zip(stream.t, stream.t[1:]) if b > a]
    return median(steps) if steps else 0.0


def stream_health(stream: Stream, t0: float, t1: float, cfg: Config) -> StreamHealth:
    raw = stream.t
    t = sorted(raw)
    n = len(t)
    period = _period(stream)
    steps = [b - a for a, b in zip(t, t[1:])]
    positive = [s for s in steps if s > 0]
    med = median(positive) if positive else 0.0
    gaps: list[tuple[float, float, int]] = []
    dropped = 0
    out_of_order = sum(1 for a, b in zip(raw, raw[1:]) if b < a)
    duplicates = sum(1 for s in steps if s == 0)
    if period > 0:
        for i, s in enumerate(steps):
            if s > cfg.gap_factor * period:
                missing = max(1, int(round(s / period)) - 1)
                gaps.append((t[i], t[i + 1], missing))
                dropped += missing
    return StreamHealth(
        name=stream.name,
        kind=stream.kind,
        frames=n,
        nominal_rate=stream.rate,
        median_rate=1.0 / med if med > 0 else 0.0,
        gaps=gaps,
        dropped=dropped,
        drop_rate=dropped / (n + dropped) if n + dropped else 0.0,
        out_of_order=out_of_order,
        duplicates=duplicates,
        late_start=max(0.0, t[0] - t0) if n else t1 - t0,
        early_end=max(0.0, t1 - t[-1]) if n else t1 - t0,
    )


def _unwrap(offsets: list[float], period: float) -> list[float]:
    if not offsets or period <= 0:
        return offsets
    out = [offsets[0]]
    shift = 0.0
    for prev, cur in zip(offsets, offsets[1:]):
        d = cur - prev
        if d > period / 2:
            shift -= period
        elif d < -period / 2:
            shift += period
        out.append(cur + shift)
    return out


def sync_offsets(other: Stream, ref: Stream) -> tuple[list[float], list[float]]:
    """Nearest-reference offset (seconds) for each frame of `other`, unwrapped.

    Only frames inside the time both streams cover are used. Two cameras at the
    same rate can only be told apart to within half a frame this way: a 45 ms
    lag at 30 fps reads as 11.7 ms. Changes over time (drift) are tracked
    fine. Sync marks give the true offset.
    """
    rt = sorted(ref.t)
    times, offs = [], []
    if len(rt) < 2:
        return times, offs
    for x in sorted(other.t):
        if x < rt[0] or x > rt[-1]:
            continue
        j = bisect.bisect_left(rt, x)
        cands = [rt[k] for k in (j - 1, j) if 0 <= k < len(rt)]
        nearest = min(cands, key=lambda r: abs(r - x))
        times.append(x)
        offs.append(x - nearest)
    return times, _unwrap(offs, _period(ref))


def _marks(ep: Episode) -> list[dict[str, float]]:
    """Times at which each stream saw the same sync signal (a flash, a beep, a trigger)."""
    out = []
    raw = ep.meta.get("sync_marks")
    if isinstance(raw, list):
        for m in raw:
            if isinstance(m, dict):
                out.append({k: float(v) for k, v in m.items()})
    return out


def _quantile(values: list[float], q: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))] if v else 0.0


def _runs(times: list[float], flags: list[bool], bridge: float) -> list[tuple[float, float]]:
    """Intervals covering flagged samples, joining runs closer than `bridge` seconds."""
    out: list[tuple[float, float]] = []
    for t, f in zip(times, flags):
        if not f:
            continue
        if out and t - out[-1][1] <= bridge:
            out[-1] = (out[-1][0], t)
        else:
            out.append((t, t))
    return out


def check_sync(ep: Episode, cfg: Config):
    """Compare every camera with a reference camera.

    Returns (results, bad intervals, corrections). A camera whose offset is a
    straight line in time (a constant lag, or a clock running slightly fast) can
    be corrected; one that jumps or wanders cannot, so the bad part is cut.
    """
    cams = sorted(n for n, s in ep.streams.items() if s.kind == "camera" and s.t)
    if len(cams) < 2:
        return [], [], {}
    ref_name = cfg.reference if cfg.reference in ep.streams else cams[0]
    ref = ep.streams[ref_name]
    marks = _marks(ep)
    tol = cfg.sync_tolerance_ms / 1000.0
    t0, t1 = ep.t0, ep.t1
    results, bad, corrections = [], [], {}
    for name in cams:
        if name == ref_name:
            continue
        times, offs = sync_offsets(ep.streams[name], ref)
        if len(offs) < 10:
            continue
        slope = linear_slope(times, offs)               # seconds per second
        mean_t = sum(times) / len(times)
        a = sum(offs) / len(offs) - slope * (mean_t - t0)   # offset at t0
        residual = _quantile([abs(o - (a + slope * (t - t0))) for t, o in zip(times, offs)], 0.99)
        a_nearest = a
        method, status = "nearest", ""
        paired = sorted((m[ref_name], m[name] - m[ref_name]) for m in marks
                        if name in m and ref_name in m)
        if paired:
            method = "marks"
            detrended = [(t, o - slope * (t - t0)) for t, o in paired]
            # longest run of consecutive marks that agree with each other
            best = (0, 0)
            i = 0
            for j in range(1, len(detrended) + 1):
                if j == len(detrended) or abs(detrended[j][1] - detrended[j - 1][1]) > tol:
                    if j - i > best[1] - best[0]:
                        best = (i, j)
                    i = j
            run = detrended[best[0]:best[1]]
            a = median([o for _, o in run])
            if best[1] - best[0] < len(detrended):
                status = "jump"
                if best[0] > 0:
                    bad.append((t0, run[0][0]))
                if best[1] < len(detrended):
                    bad.append((run[-1][0], t1))
        span = times[-1] - times[0]
        adj = a - a_nearest
        seen = _quantile([abs(o + adj) for o in offs], 0.99)
        worst = max(abs(a), abs(a + slope * (t1 - t0)), seen)
        if not status:
            if worst <= tol:
                status = "ok"
            elif residual <= tol:
                status = "shift" if abs(slope) * span <= tol / 2 else "drift"
                corrections[name] = (a, slope)
            else:
                status = "unstable"
                bad.extend(_runs(times, [abs(o + adj) > tol for o in offs], bridge=0.5))
        results.append(SyncResult(stream=name, reference=ref_name, offset_ms=a * 1000,
                                  drift_ms_per_min=slope * 60000, worst_ms=worst * 1000,
                                  residual_ms=residual * 1000, method=method, status=status))
    return results, bad, corrections


def _merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(i for i in intervals if i[1] > i[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def longest_clean(t0: float, t1: float, bad: list[tuple[float, float]]) -> Optional[tuple[float, float]]:
    cur = t0
    best: Optional[tuple[float, float]] = None
    for a, b in _merge(bad):
        a, b = max(a, t0), min(b, t1)
        if a > cur and (best is None or a - cur > best[1] - best[0]):
            best = (cur, a)
        cur = max(cur, b)
    if t1 > cur and (best is None or t1 - cur > best[1] - best[0]):
        best = (cur, t1)
    return best


def check_episode(ep: Episode, cfg: Optional[Config] = None) -> EpisodeReport:
    cfg = cfg or Config()
    t0, t1 = ep.t0, ep.t1
    issues: list[Issue] = []
    bad: list[tuple[float, float]] = []
    healths: list[StreamHealth] = []
    fixes: list[str] = []
    hard_fail = False

    for name in cfg.required:
        if name not in ep.streams or not ep.streams[name].t:
            issues.append(Issue("error", name, "missing", f"{name} has no data"))
            hard_fail = True

    for name in sorted(ep.streams):
        s = ep.streams[name]
        if not s.t:
            issues.append(Issue("error", name, "empty", f"{name} has no timestamps"))
            hard_fail = True
            continue
        h = stream_health(s, t0, t1, cfg)
        healths.append(h)
        for a, b, missing in h.gaps:
            if missing >= cfg.cut_drop_run:
                bad.append((a, b))
        if h.dropped:
            big = max(h.gaps, key=lambda g: g[2])
            sev = "error" if big[2] >= cfg.cut_drop_run else "warn"
            issues.append(Issue(sev, name, "dropped",
                                f"{name} dropped {h.dropped} frames ({h.drop_rate:.1%}) in "
                                f"{len(h.gaps)} gaps, longest {big[2]} frames at {big[0] - t0:.2f}s"))
        if h.out_of_order or h.duplicates:
            parts = []
            if h.out_of_order:
                parts.append(f"{h.out_of_order} timestamps going backwards")
            if h.duplicates:
                parts.append(f"{h.duplicates} repeated")
            issues.append(Issue("warn", name, "order",
                                f"{name} has {' and '.join(parts)}; sort by time and drop repeats"))
            fixes.append(f"sort {name}")
        if h.nominal_rate and h.median_rate and \
                abs(h.median_rate - h.nominal_rate) / h.nominal_rate > cfg.rate_tolerance:
            issues.append(Issue("warn", name, "rate",
                                f"{name} runs at {h.median_rate:.1f}/s, expected {h.nominal_rate:g}/s"))
        first, last = min(s.t), max(s.t)
        if h.late_start > cfg.edge_tolerance_s:
            issues.append(Issue("error", name, "late", f"{name} starts {h.late_start:.2f}s late"))
            bad.append((t0, first))
        if h.early_end > cfg.edge_tolerance_s:
            issues.append(Issue("error", name, "early", f"{name} stops {h.early_end:.2f}s early"))
            bad.append((last, t1))

    sync, sync_bad, corrections = check_sync(ep, cfg)
    bad.extend(sync_bad)
    for r in sync:
        if r.status == "shift":
            issues.append(Issue("warn", r.stream, "offset",
                                f"{r.stream} is {r.offset_ms:+.0f} ms from {r.reference} for the whole "
                                f"episode ({r.method}); shift it by {-r.offset_ms:+.0f} ms"))
        elif r.status == "drift":
            issues.append(Issue("warn", r.stream, "drift",
                                f"{r.stream} clock drifts {r.drift_ms_per_min:+.1f} ms/min against "
                                f"{r.reference} (reaching {r.worst_ms:.0f} ms); a straight-line "
                                f"correction leaves {r.residual_ms:.1f} ms"))
        elif r.status == "jump":
            issues.append(Issue("error", r.stream, "jump",
                                f"{r.stream} offset against {r.reference} jumps between sync marks"))
        elif r.status == "unstable":
            issues.append(Issue("error", r.stream, "unstable",
                                f"{r.stream} offset against {r.reference} wanders up to "
                                f"{r.worst_ms:.0f} ms and cannot be corrected with a straight line"))
    for name in corrections:
        fixes.append(f"retime {name}")

    merged = _merge(bad)
    keep = longest_clean(t0, t1, merged)
    duration = t1 - t0
    if hard_fail:
        verdict = "reject"
    elif not merged:
        verdict = "fix" if fixes else "ok"
    else:
        kept = keep[1] - keep[0] if keep else 0.0
        if kept >= cfg.min_keep_seconds and duration > 0 and kept / duration >= cfg.min_keep_fraction:
            verdict = "trim"
        else:
            verdict = "reject"
    return EpisodeReport(episode=ep, verdict=verdict, streams=healths, sync=sync,
                         issues=issues, bad=merged, keep=keep if verdict != "reject" else None,
                         corrections=corrections, fixes=fixes)
