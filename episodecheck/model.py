"""Episode data model and loaders (JSON, JSONL, long-format CSV)."""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional


@dataclass
class Stream:
    name: str
    t: list[float]                  # seconds
    rate: Optional[float] = None    # nominal frames or samples per second
    kind: str = "camera"            # camera | state | other


@dataclass
class Event:
    type: str                       # takeover | grasp | note ...
    start: float
    end: Optional[float] = None
    reason: str = ""
    ok: Optional[bool] = None


@dataclass
class Episode:
    id: str
    streams: dict[str, Stream]
    start: Optional[float] = None
    end: Optional[float] = None
    robot: str = ""
    task: str = ""
    policy: str = ""
    outcome: str = ""               # success | fail | ""
    failure_reason: str = ""
    events: list[Event] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def t0(self) -> float:
        if self.start is not None:
            return self.start
        firsts = [s.t[0] for s in self.streams.values() if s.t]
        return min(firsts) if firsts else 0.0

    @property
    def t1(self) -> float:
        if self.end is not None:
            return self.end
        lasts = [s.t[-1] for s in self.streams.values() if s.t]
        return max(lasts) if lasts else self.t0

    @property
    def duration(self) -> float:
        return max(0.0, self.t1 - self.t0)

    def takeovers(self) -> list[Event]:
        return [e for e in self.events if e.type == "takeover"]

    def takeover_seconds(self) -> float:
        total = 0.0
        for e in self.takeovers():
            end = e.end if e.end is not None else self.t1
            total += max(0.0, min(end, self.t1) - max(e.start, self.t0))
        return total


def _stream_from(name: str, raw: Any) -> Stream:
    if isinstance(raw, list):
        return Stream(name=name, t=[float(x) for x in raw], kind=_guess_kind(name))
    if "t_ms" in raw:
        t = [float(x) / 1000.0 for x in raw["t_ms"]]
    else:
        t = [float(x) for x in raw.get("t", [])]
    rate = raw.get("fps", raw.get("hz", raw.get("rate")))
    return Stream(name=name, t=t, rate=float(rate) if rate else None,
                  kind=raw.get("kind", _guess_kind(name)))


def _guess_kind(name: str) -> str:
    n = name.lower()
    if any(w in n for w in ("cam", "rgb", "depth", "image", "video")):
        return "camera"
    if any(w in n for w in ("joint", "state", "imu", "gripper", "action", "pose")):
        return "state"
    return "other"


def episode_from_dict(raw: dict[str, Any]) -> Episode:
    streams = {name: _stream_from(name, s) for name, s in raw.get("streams", {}).items()}
    events = []
    for e in raw.get("events", []):
        start = e.get("start", e.get("t"))
        if start is None:
            continue
        events.append(Event(type=str(e.get("type", "note")), start=float(start),
                            end=float(e["end"]) if e.get("end") is not None else None,
                            reason=str(e.get("reason", "")),
                            ok=e.get("ok")))
    known = {"id", "streams", "events", "start", "end", "robot", "task", "policy",
             "outcome", "failure_reason"}
    return Episode(
        id=str(raw.get("id", "episode")),
        streams=streams,
        start=float(raw["start"]) if raw.get("start") is not None else None,
        end=float(raw["end"]) if raw.get("end") is not None else None,
        robot=str(raw.get("robot", "")),
        task=str(raw.get("task", "")),
        policy=str(raw.get("policy", "")),
        outcome=str(raw.get("outcome", "")),
        failure_reason=str(raw.get("failure_reason", "")),
        events=events,
        meta={k: v for k, v in raw.items() if k not in known},
    )


def load_csv(path: str) -> list[Episode]:
    """Long-format timestamps: columns episode, stream, t (seconds) or t_ms."""
    by_ep: dict[str, dict[str, list[float]]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ep = row.get("episode") or row.get("episode_id") or "episode"
            st = row["stream"]
            t = float(row["t"]) if row.get("t") not in (None, "") else float(row["t_ms"]) / 1000
            by_ep.setdefault(ep, {}).setdefault(st, []).append(t)
    out = []
    for ep, streams in by_ep.items():
        out.append(Episode(id=ep, streams={n: Stream(n, sorted(ts), kind=_guess_kind(n))
                                           for n, ts in streams.items()}))
    return out


def load_path(path: str) -> list[Episode]:
    if os.path.isdir(path):
        out: list[Episode] = []
        for name in sorted(os.listdir(path)):
            if name.endswith((".json", ".jsonl", ".csv")):
                out.extend(load_path(os.path.join(path, name)))
        return out
    if path.endswith(".csv"):
        return load_csv(path)
    with open(path) as f:
        if path.endswith(".jsonl"):
            return [episode_from_dict(json.loads(line)) for line in f if line.strip()]
        data = json.load(f)
    if isinstance(data, list):
        return [episode_from_dict(d) for d in data]
    if "episodes" in data:
        return [episode_from_dict(d) for d in data["episodes"]]
    return [episode_from_dict(data)]


def load_all(paths: Iterable[str]) -> list[Episode]:
    out: list[Episode] = []
    for p in paths:
        out.extend(load_path(p))
    return out
