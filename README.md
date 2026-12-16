# episode-check

Checks robot episode recordings before they go into training, and measures how often people had to take over.

Teams that train robot policies from teleoperation and on-robot runs collect hours of multi-camera video per day. A small share of that data is quietly broken: a wrist camera drops half a second of frames, a USB camera's clock runs a little fast, one camera starts late, a logger writes timestamps out of order. Broken episodes still load, so they get trained on, and the policy learns from frames that don't match the joint states. episode-check reads only the timestamps, so it runs on a laptop over a whole day of logs in seconds, and it says for each episode whether to keep it, fix it, trim it or drop it.

It also answers the question every robot fleet with human fallback has to answer each week: how often do people still step in, why, and is the new policy actually better or did we just get lucky.

## Install

```
pip install .
episode-check --version
```

Python 3.9 or newer, no dependencies.

## Try it

```
python examples/make_examples.py examples/episodes.jsonl
episode-check scan examples/episodes.jsonl
episode-check fleet examples/episodes.jsonl --by task,policy --compare policy=v11,v12
episode-check clips examples/episodes.jsonl --out clips.jsonl
```

The example set is 36 one-minute episodes from two packing arms and a delivery robot, with three cameras at 30 fps and joint states at 50 Hz. Nine episodes have a problem planted in them.

### scan

```
36 episodes: 28 ok, 3 fix, 3 trim, 2 reject. Usable time 33.5 of 36.0 min (93%).

ok     ep-002
         warn  cam_left_wrist dropped 4 frames (0.2%) in 2 gaps, longest 2 frames at 9.97s
trim   ep-005  keep 0.0s to 50.0s
         error cam_right_wrist dropped 12 frames (0.7%) in 1 gaps, longest 12 frames at 49.97s
fix    ep-008
         warn  cam_left_wrist is +45 ms from cam_head for the whole episode (marks); shift it by -45 ms
fix    ep-011
         warn  cam_right_wrist clock drifts +60.0 ms/min against cam_head (reaching 60 ms); a straight-line correction leaves 3.9 ms
trim   ep-014  keep 2.0s to 60.0s
         error cam_head starts 2.00s late
fix    ep-017
         warn  cam_left_wrist has 1 timestamps going backwards; sort by time and drop repeats
REJECT ep-020
         error cam_head stops 32.00s early
trim   ep-023  keep 0.0s to 45.0s
         error cam_left_wrist dropped 3 frames (0.2%) in 1 gaps, longest 3 frames at 46.97s
         error cam_left_wrist offset against cam_head jumps between sync marks
REJECT ep-026
         error cam_right_wrist offset against cam_head wanders up to 42 ms and cannot be corrected with a straight line

27 clean episodes not shown.
```

Verdicts:

- **ok**: use as is.
- **fix**: usable after a mechanical correction that the report spells out (shift a camera, retime a drifting clock, sort timestamps). The JSON output gives each correction as numbers.
- **trim**: usable after cutting to the longest clean window, given as `keep`.
- **reject**: the clean part is too short (under 60% of the episode or 3 seconds by default), or a required stream is missing.

Camera sync, from `--format md`:

| Episode | Camera | Offset at start | Drift | Worst | Left after fix | How measured | Status |
|---|---|---|---|---|---|---|---|
| ep-008 | cam_left_wrist vs cam_head | +45.0 ms | -0.00 ms/min | 48 ms | 3.6 ms | marks | shift |
| ep-011 | cam_right_wrist vs cam_head | -0.1 ms | +60.00 ms/min | 60 ms | 3.9 ms | nearest | drift |
| ep-023 | cam_left_wrist vs cam_head | +0.0 ms | -0.04 ms/min | 4 ms | 3.9 ms | marks | jump |
| ep-026 | cam_right_wrist vs cam_head | +12.6 ms | -25.31 ms/min | 42 ms | 47.4 ms | nearest | unstable |

### fleet

```
task / policy                 eps  auto h  takeovers  per hour         95% range  min apart  success  human %  human s/win
kit-tray / v11                  6    0.10          4      41.9     11.4 to 107.2        1.4      67%     4.5%          4.0
kit-tray / v12                  6    0.10          0       0.0       0.0 to 36.9          -     100%     0.0%          0.0
pack-box / v11                  6    0.09          6      63.6     23.3 to 138.5        0.9      67%     5.7%          5.1
pack-box / v12                  6    0.10          3      31.1       6.4 to 90.9        1.9      67%     3.5%          3.2
towel-delivery / v11            6    0.09         12     135.6     70.1 to 236.8        0.4      67%    11.5%         10.3
towel-delivery / v12            6    0.10          4      41.7     11.4 to 106.8        1.4     100%     4.1%          2.4

Why people took over (by human time):
  missed grasp              13 times     41.8s    40%
  dropped item               6 times     23.7s    22%
  wrong item                 5 times     20.0s    19%
  stuck                      3 times     13.5s    13%
  collision risk             2 times      6.4s     6%

policy v12 vs v11: 23.9 vs 79.0 takeovers per hour (0.30x), p = 0.005: v12 needs people less often
```

The rate is takeovers per hour of autonomous running (time under human control is taken out), with an exact Poisson range. Success uses a Wilson range. "human s/win" is seconds of human control per successful episode, which is the number that decides how many robots one operator can watch. The policy comparison is an exact conditional test on the two Poisson counts, so it says "not sure yet" when the sample is too small rather than declaring a winner.

### clips

Every takeover moment from a usable recording, with 3 seconds before and 2 after, clamped to the clean window, as JSON lines. These are the corrections a policy most needs to learn from.

```
{"episode": "ep-000", "index": 0, "robot": "origin-01", "task": "kit-tray", "policy": "v11", "reason": "collision risk", "start": 1700000019.577, "end": 1700000027.993, "takeover_start": 1700000022.577, "takeover_end": 1700000025.993, "clock_fix": {}}
```

## Input

JSON, JSONL or a folder of them, one object per episode:

```json
{
  "id": "ep-008", "robot": "origin-01", "task": "kit-tray", "policy": "v11",
  "start": 1700000000.0, "end": 1700000060.0, "outcome": "success",
  "streams": {
    "cam_head": {"fps": 30, "t_ms": [1700000000000, 1700000000033, ...]},
    "joints":   {"hz": 50, "kind": "state", "t": [1700000000.0, 1700000000.02, ...]}
  },
  "events": [{"type": "takeover", "start": 1700000012.4, "end": 1700000016.0, "reason": "missed grasp"}],
  "sync_marks": [{"cam_head": 1700000001.0, "cam_left_wrist": 1700000001.045}]
}
```

Timestamps can be seconds (`t`) or milliseconds (`t_ms`). Streams whose name contains cam, rgb, depth or image count as cameras unless `kind` says otherwise. A long-format CSV with columns `episode, stream, t` (or `t_ms`) also works for the recording checks.

`sync_marks` are optional: the time each stream saw the same flash, beep or trigger. With more than one mark the tool also catches a camera whose offset jumps partway through.

## How the sync check works, and its limit

For each camera, every frame is matched to the nearest frame of the reference camera (the first camera by name, or `--reference`), only where both cameras are recording. The offsets are unwrapped so a slow drift is followed across frame boundaries, then fitted with a straight line.

- If the whole line stays within tolerance (20 ms by default), the camera is fine.
- If it doesn't, but the frames sit close to the line, the camera has a constant lag or a clock running at a slightly wrong speed. Both can be corrected exactly, so the episode is a **fix**, and the report gives the offset and the rate.
- If the frames wander away from any straight line, the parts beyond tolerance are cut.

The limit: two cameras at the same frame rate can only be compared to within half a frame by timestamps alone. A camera that is 45 ms behind at 30 fps looks 11.7 ms behind, because its frames line up with the next frame of the reference. Drift is measured correctly either way. To know the true offset, record a sync mark at the start of each episode (an LED flash in view of every camera works); the tool uses marks whenever they are present and says which method it used.

## Options

```
--sync-tol-ms 20      how far apart cameras may be
--gap-factor 1.5      a step longer than this many frame periods is a gap
--cut-drop-run 3      gaps missing this many frames or more are cut out
--reference NAME      camera to compare the others against
--require a,b         streams every episode must have
--strict              (scan) exit 2 if any episode is rejected, for CI
--by task,policy      (fleet) how to group
--compare policy=a,b  (fleet) test whether b needs people less often than a
--pre 3 --post 2      (clips) seconds around each takeover
```

## Tests

```
python -m unittest discover -s tests -t . -v
```

## License

MIT
