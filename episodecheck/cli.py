"""Command line: episode-check scan | fleet | clips."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from . import __version__
from .fleet import compare, group_stats, reasons, takeover_clips
from .model import load_all
from .quality import Config, check_episode
from .report import fleet_json, fleet_text, scan_json, scan_markdown, scan_text


def _config(a: argparse.Namespace) -> Config:
    return Config(gap_factor=a.gap_factor, cut_drop_run=a.cut_drop_run,
                  sync_tolerance_ms=a.sync_tol_ms, reference=a.reference,
                  required=tuple(x for x in (a.require or "").split(",") if x))


def _write(text: str, out: Optional[str]) -> None:
    if out:
        with open(out, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="episode-check", description=__doc__)
    p.add_argument("--version", action="version", version=f"episode-check {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("paths", nargs="+", help="episode files or folders (.json, .jsonl, .csv)")
        sp.add_argument("--gap-factor", type=float, default=1.5)
        sp.add_argument("--cut-drop-run", type=int, default=3,
                        help="cut out gaps missing this many frames or more")
        sp.add_argument("--sync-tol-ms", type=float, default=20.0)
        sp.add_argument("--reference", help="camera to measure sync against")
        sp.add_argument("--require", help="comma-separated streams every episode must have")
        sp.add_argument("--out")

    s = sub.add_parser("scan", help="check recordings and say which episodes are usable")
    common(s)
    s.add_argument("--format", choices=["text", "md", "json"], default="text")
    s.add_argument("--strict", action="store_true", help="exit 2 if any episode is rejected")

    f = sub.add_parser("fleet", help="takeover rates, reasons and policy comparison")
    common(f)
    f.add_argument("--by", default="task", help="comma-separated fields, e.g. task,policy")
    f.add_argument("--compare", help="FIELD=A,B, e.g. policy=v11,v12")
    f.add_argument("--confidence", type=float, default=0.95)
    f.add_argument("--format", choices=["text", "json"], default="text")

    c = sub.add_parser("clips", help="takeover moments from usable recordings, as JSONL")
    common(c)
    c.add_argument("--pre", type=float, default=3.0)
    c.add_argument("--post", type=float, default=2.0)
    c.add_argument("--no-trim", action="store_true", help="skip episodes that need trimming")

    a = p.parse_args(argv)
    episodes = load_all(a.paths)
    if not episodes:
        print("no episodes found", file=sys.stderr)
        return 1
    cfg = _config(a)
    reports = [check_episode(ep, cfg) for ep in episodes]

    if a.cmd == "scan":
        text = {"text": scan_text, "md": scan_markdown, "json": scan_json}[a.format](reports)
        _write(text, a.out)
        return 2 if a.strict and any(r.verdict == "reject" for r in reports) else 0

    by_id = {r.episode.id: r for r in reports}
    if a.cmd == "fleet":
        by = tuple(x for x in a.by.split(",") if x)
        stats = group_stats(episodes, by, by_id, a.confidence)
        why = reasons(episodes)
        cmp = None
        if a.compare:
            field, _, pair = a.compare.partition("=")
            va, _, vb = pair.partition(",")
            if not (field and va and vb):
                p.error("--compare looks like policy=v11,v12")
            cmp = compare(episodes, field, va, vb)
        text = fleet_json(stats, by, why, cmp) if a.format == "json" else \
            fleet_text(stats, by, why, cmp, a.confidence)
        _write(text, a.out)
        return 0

    clips = takeover_clips(episodes, by_id, a.pre, a.post, include_trim=not a.no_trim)
    _write("".join(json.dumps(c) + "\n" for c in clips), a.out)
    print(f"{len(clips)} clips from {len({c['episode'] for c in clips})} usable episodes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
