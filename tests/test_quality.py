import unittest

from episodecheck.quality import Config, check_episode, longest_clean, sync_offsets
from tests.helpers import episode


def verdict(**cams):
    return check_episode(episode(cams))


class QualityTest(unittest.TestCase):
    def test_clean_episode_is_ok(self):
        r = check_episode(episode({"cam_b": {"jitter": 0.001}}))
        self.assertEqual(r.verdict, "ok")
        self.assertEqual(r.issues, [])

    def test_single_dropped_frame_is_a_warning(self):
        r = verdict(cam_b={"skip": ((5.0, 5.03),)})
        self.assertEqual(r.verdict, "ok")
        h = [s for s in r.streams if s.name == "cam_b"][0]
        self.assertEqual(h.dropped, 1)
        self.assertEqual(r.issues[0].severity, "warn")

    def test_long_gap_is_cut(self):
        r = verdict(cam_b={"skip": ((15.0, 15.5),)})
        self.assertEqual(r.verdict, "trim")
        self.assertAlmostEqual(r.keep[0], 0.0)
        self.assertAlmostEqual(r.keep[1], 14.97, places=2)

    def test_gap_in_the_middle_rejects(self):
        r = verdict(cam_b={"skip": ((10.0, 10.5),)})
        self.assertEqual(r.verdict, "reject")
        self.assertIsNone(r.keep)

    def test_constant_offset_without_marks_is_aliased(self):
        # 45 ms at 30 fps is more than half a frame, so nearest matching sees 11.7 ms
        r = verdict(cam_b={"offset": 0.045})
        s = [x for x in r.sync if x.stream == "cam_b"][0]
        self.assertAlmostEqual(s.offset_ms, 45 - 1000 / 30, delta=0.5)
        self.assertEqual(s.status, "ok")

    def test_constant_offset_with_marks_is_a_fix(self):
        ep = episode({"cam_b": {"offset": 0.045}})
        ep.meta["sync_marks"] = [{"cam_a": 1.0, "cam_b": 1.045, "cam_c": 1.0}]
        r = check_episode(ep)
        self.assertEqual(r.verdict, "fix")
        s = [x for x in r.sync if x.stream == "cam_b"][0]
        self.assertEqual((s.method, s.status), ("marks", "shift"))
        self.assertAlmostEqual(r.correct("cam_b", 5.045), 5.0, places=6)

    def test_small_offset_is_seen_without_marks(self):
        r = verdict(cam_c={"offset": -0.012}, cam_b={"offset": 0.0})
        s = [x for x in r.sync if x.stream == "cam_c"][0]
        self.assertAlmostEqual(s.offset_ms, -12, delta=0.2)
        cfg = Config(sync_tolerance_ms=10)
        r = check_episode(episode({"cam_c": {"offset": -0.012}}), cfg)
        self.assertEqual(r.verdict, "fix")

    def test_linear_drift_is_corrected(self):
        r = verdict(cam_c={"drift": 0.002})       # 2 ms per second, 40 ms by the end
        s = [x for x in r.sync if x.stream == "cam_c"][0]
        self.assertEqual(s.status, "drift")
        self.assertAlmostEqual(s.drift_ms_per_min, 120, delta=1)
        self.assertLess(s.residual_ms, 1)
        self.assertEqual(r.verdict, "fix")
        self.assertAlmostEqual(r.correct("cam_c", 10.02), 10.0, places=4)

    def test_jump_between_marks_is_cut(self):
        ep = episode({"cam_b": {}}, seconds=30)
        ep.streams["cam_b"].t = [t + (0.1 if t >= 25 else 0.0) for t in ep.streams["cam_b"].t]
        ep.meta["sync_marks"] = [{"cam_a": m, "cam_b": m + (0.1 if m >= 25 else 0.0)}
                                 for m in (2, 8, 14, 20, 26)]
        r = check_episode(ep)
        s = [x for x in r.sync if x.stream == "cam_b"][0]
        self.assertEqual(s.status, "jump")
        self.assertEqual(r.verdict, "trim")
        self.assertAlmostEqual(r.keep[1], 20.0, places=6)

    def test_late_start_does_not_fake_an_offset(self):
        r = verdict(cam_a={"late": 2.0})
        self.assertEqual(r.verdict, "trim")
        self.assertTrue(all(s.status == "ok" for s in r.sync))
        self.assertAlmostEqual(r.keep[0], 2.0, places=6)

    def test_early_end_rejects(self):
        self.assertEqual(verdict(cam_c={"early": 12.0}).verdict, "reject")

    def test_out_of_order_is_a_fix_not_a_drop(self):
        ep = episode()
        t = ep.streams["cam_b"].t
        t[100], t[101] = t[101], t[100]
        r = check_episode(ep)
        h = [s for s in r.streams if s.name == "cam_b"][0]
        self.assertEqual((h.out_of_order, h.dropped), (1, 0))
        self.assertEqual(r.verdict, "fix")
        self.assertIn("sort cam_b", r.fixes)

    def test_missing_required_stream_rejects(self):
        r = check_episode(episode(), Config(required=("cam_a", "depth")))
        self.assertEqual(r.verdict, "reject")

    def test_wrong_rate_is_flagged(self):
        ep = episode()
        ep.streams["cam_b"].rate = 25
        r = check_episode(ep)
        self.assertIn("rate", [i.code for i in r.issues])

    def test_longest_clean(self):
        self.assertEqual(longest_clean(0, 10, [(2, 3), (7, 9)]), (3, 7))
        self.assertEqual(longest_clean(0, 10, []), (0, 10))
        self.assertIsNone(longest_clean(0, 10, [(0, 10)]))

    def test_sync_offsets_only_uses_overlap(self):
        ep = episode({"cam_a": {"late": 3.0}})
        times, _ = sync_offsets(ep.streams["cam_b"], ep.streams["cam_a"])
        self.assertGreaterEqual(min(times), 3.0 - 1e-9)


if __name__ == "__main__":
    unittest.main()
