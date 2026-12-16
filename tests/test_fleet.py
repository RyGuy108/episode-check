import unittest

from episodecheck.fleet import compare, group_stats, reasons, takeover_clips
from episodecheck.quality import check_episode
from tests.helpers import episode, takeover


def fleet():
    eps = []
    for i in range(6):
        eps.append(episode(id=f"a{i}", seconds=60, task="kit", policy="v1", outcome="success" if i % 2 else "fail",
                           events=[takeover(10, 14), takeover(30, 33, "stuck"), takeover(50, 52)]))
        eps.append(episode(id=f"b{i}", seconds=60, task="kit", policy="v2", outcome="success",
                           events=[takeover(20, 22)] if i < 2 else []))
    return eps


class FleetTest(unittest.TestCase):
    def test_group_stats(self):
        eps = fleet()
        reports = {e.id: check_episode(e) for e in eps}
        stats = {s.key: s for s in group_stats(eps, ("policy",), reports)}
        v1 = stats[("v1",)]
        self.assertEqual(v1.takeovers, 18)
        self.assertAlmostEqual(v1.human_seconds, 6 * 9)
        self.assertAlmostEqual(v1.autonomous_hours, (360 - 54) / 3600)
        self.assertAlmostEqual(v1.rate, 18 / ((360 - 54) / 3600))
        self.assertLess(v1.rate_low, v1.rate)
        self.assertGreater(v1.rate_high, v1.rate)
        self.assertEqual((v1.successes, v1.graded), (3, 6))
        self.assertAlmostEqual(v1.human_seconds_per_success, 54 / 3)
        self.assertEqual(v1.unusable, 0)

    def test_reasons_ranked_by_human_time(self):
        r = reasons(fleet())
        self.assertEqual(r[0].reason, "missed grasp")
        self.assertAlmostEqual(sum(x.share for x in r), 1.0)

    def test_compare_finds_the_better_policy(self):
        c = compare(fleet(), "policy", "v1", "v2")
        self.assertLess(c.p_value, 0.01)
        self.assertLess(c.ratio, 1)
        self.assertIn("less often", c.verdict)

    def test_compare_small_samples_is_not_sure(self):
        eps = fleet()[:2]
        c = compare(eps, "policy", "v1", "v2")
        self.assertGreater(c.p_value, 0.05)

    def test_clips_skip_bad_recordings_and_stay_inside_keep(self):
        good = episode(id="good", seconds=30, events=[takeover(10, 12)])
        trimmed = episode({"cam_b": {"skip": ((20.0, 20.5),)}}, id="trim", seconds=30,
                          events=[takeover(5, 7), takeover(22, 24)])
        bad = episode({"cam_b": {"early": 20}}, id="bad", seconds=30, events=[takeover(3, 4)])
        eps = [good, trimmed, bad]
        reports = {e.id: check_episode(e) for e in eps}
        self.assertEqual(reports["trim"].verdict, "trim")
        clips = takeover_clips(eps, reports, pre=3, post=2)
        self.assertEqual([(c["episode"], c["index"]) for c in clips], [("good", 0), ("trim", 0)])
        self.assertEqual((clips[0]["start"], clips[0]["end"]), (7.0, 14.0))
        self.assertEqual(clips[1]["start"], 2.0)
        self.assertEqual(takeover_clips(eps, reports, include_trim=False)[0]["episode"], "good")


if __name__ == "__main__":
    unittest.main()
