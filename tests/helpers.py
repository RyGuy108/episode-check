import importlib.util
import os
import random

from episodecheck.model import Episode, Event, Stream

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_examples():
    spec = importlib.util.spec_from_file_location("make_examples", os.path.join(ROOT, "examples", "make_examples.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ticks(rate, seconds, *, start=0.0, offset=0.0, drift=0.0, jitter=0.0, skip=(), seed=1, early=0.0, late=0.0):
    rng = random.Random(seed)
    out = []
    k = 0
    while True:
        t = start + k / rate
        if t > start + seconds - early + 1e-9:
            break
        k += 1
        if t < start + late - 1e-9 or any(a <= t - start < b for a, b in skip):
            continue
        out.append(t + offset + drift * (t - start) + (rng.gauss(0, jitter) if jitter else 0.0))
    return out


def episode(cams=None, seconds=20.0, events=(), **kw):
    cams = cams or {}
    streams = {}
    for name in ("cam_a", "cam_b", "cam_c"):
        streams[name] = Stream(name, ticks(30, seconds, **cams.get(name, {})), rate=30, kind="camera")
    streams["joints"] = Stream("joints", ticks(50, seconds), rate=50, kind="state")
    return Episode(id=kw.pop("id", "e"), streams=streams, start=0.0, end=seconds,
                   events=list(events), **kw)


def takeover(start, end, reason="missed grasp"):
    return Event("takeover", start, end, reason)
