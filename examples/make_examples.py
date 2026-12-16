"""Make a seeded set of robot episodes with known recording problems.

Three cameras at 30 fps and joint states at 50 Hz, stored as integer
milliseconds the way most loggers write them. Run:

    python examples/make_examples.py examples/episodes.jsonl
"""
from __future__ import annotations

import json
import random
import math
import sys
from typing import List, Optional

CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
ROBOTS = (("origin-01", "kit-tray"), ("origin-02", "pack-box"), ("vibe-01", "towel-delivery"))
REASONS = ("missed grasp", "collision risk", "stuck", "wrong item", "dropped item")


def stream(rate: float, start: float, end: float, rng: random.Random, *, offset: float = 0.0,
           drift: float = 0.0, jitter_ms: float = 1.0, drops: tuple = (), late: float = 0.0,
           early: float = 0.0, swap_at: Optional[float] = None, jump: tuple = (),
           wobble: float = 0.0) -> List[int]:
    """Timestamps in ms. drift is seconds gained per second of recording."""
    out, k = [], 0
    period = 1.0 / rate
    while True:
        t = start + k * period
        if t > end - early:
            break
        k += 1
        if t < start + late:
            continue
        if any(a <= t - start < b for a, b in drops):
            continue
        extra = jump[1] if jump and t - start >= jump[0] else 0.0
        extra += wobble * math.sin(2 * math.pi * (t - start) / 20)
        real = t + offset + extra + drift * (t - start) + rng.gauss(0, jitter_ms / 1000)
        out.append(int(round(real * 1000)))
    if swap_at is not None:
        i = int(swap_at * rate)
        out[i], out[i + 1] = out[i + 1], out[i]
    return out


def make(n: int = 36, seconds: float = 60.0, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    eps = []
    clock = 1_700_000_000.0
    for i in range(n):
        robot, task = ROBOTS[i % 3]
        policy = "v11" if i < n // 2 else "v12"
        start, end = clock, clock + seconds
        clock += seconds + 5
        cams = {c: {} for c in CAMS}
        marks = None
        problem = ""
        if i == 2:          # one dropped frame here and there: fine
            cams["cam_left_wrist"] = {"drops": ((10.0, 10.04), (41.0, 41.04))}
            problem = "single dropped frames"
        elif i == 5:        # a USB hiccup: 0.4 s gone from one camera
            cams["cam_right_wrist"] = {"drops": ((50.0, 50.4),)}
            problem = "0.4 s gap near the end"
        elif i == 8:        # wrist camera 45 ms behind for the whole episode
            cams["cam_left_wrist"] = {"offset": 0.045}
            marks = [{"cam_head": start + 1.0, "cam_left_wrist": start + 1.045,
                      "cam_right_wrist": start + 1.0}]
            problem = "constant 45 ms offset (sync flash recorded)"
        elif i == 11:       # wrist camera clock runs fast: 1 ms per second
            cams["cam_right_wrist"] = {"drift": 0.001}
            problem = "clock drift 1 ms/s"
        elif i == 14:       # head camera came up 2 s late
            cams["cam_head"] = {"late": 2.0}
            problem = "head camera starts 2 s late"
        elif i == 17:       # logger wrote two frames out of order
            cams["cam_left_wrist"] = {"swap_at": 12.0}
            problem = "timestamps out of order"
        elif i == 20:       # camera died halfway
            cams["cam_head"] = {"early": 32.0}
            problem = "head camera stops 32 s early"
        elif i == 23:       # wrist camera re-buffered at 47 s and fell 100 ms behind
            cams["cam_left_wrist"] = {"jump": (47.0, 0.100)}
            marks = [{"cam_head": start + m, "cam_right_wrist": start + m,
                      "cam_left_wrist": start + m + (0.100 if m >= 47 else 0.0)}
                     for m in range(5, 60, 10)]
            problem = "offset jumps 100 ms at 47 s (flash every 10 s)"
        elif i == 26:       # offset wanders with the load on a shared USB hub
            cams["cam_right_wrist"] = {"wobble": 0.040}
            problem = "offset wanders +-40 ms"
        streams = {c: {"fps": 30, "kind": "camera",
                       "t_ms": stream(30, start, end, rng, **kw)} for c, kw in cams.items()}
        streams["joints"] = {"hz": 50, "kind": "state", "t_ms": stream(50, start, end, rng, jitter_ms=0.3)}

        # takeovers: the newer policy needs people about half as often
        rate_per_min = 1.0 if policy == "v11" else 0.45
        events, t = [], start + rng.expovariate(rate_per_min / 60)
        while t < end - 2:
            dur = rng.uniform(2.0, 6.0)
            events.append({"type": "takeover", "start": round(t, 3), "end": round(min(t + dur, end), 3),
                           "reason": rng.choices(REASONS, weights=(5, 2, 3, 1, 2))[0]})
            t += dur + rng.expovariate(rate_per_min / 60)
        fail = rng.random() < (0.3 if policy == "v11" else 0.15)
        ep = {"id": f"ep-{i:03d}", "robot": robot, "task": task, "policy": policy,
              "start": start, "end": end, "outcome": "fail" if fail else "success",
              "streams": streams, "events": events}
        if marks:
            ep["sync_marks"] = marks
        if problem:
            ep["note"] = problem
        eps.append(ep)
    return eps


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "examples/episodes.jsonl"
    with open(path, "w") as f:
        for ep in make():
            f.write(json.dumps(ep, separators=(",", ":")) + "\n")
    print(f"wrote {path}")
