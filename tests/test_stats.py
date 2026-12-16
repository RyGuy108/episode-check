import math
import unittest

from episodecheck import stats


class StatsTest(unittest.TestCase):
    def test_chi2_matches_known_values(self):
        self.assertAlmostEqual(stats.chi2_ppf(0.95, 1), 3.8415, places=3)
        self.assertAlmostEqual(stats.chi2_ppf(0.975, 10), 20.483, places=2)
        self.assertAlmostEqual(stats.chi2_cdf(2.0, 2), 1 - math.exp(-1), places=6)

    def test_poisson_interval(self):
        lo, hi = stats.poisson_rate_interval(0, 1.0)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 3.689, places=2)
        lo, hi = stats.poisson_rate_interval(10, 2.0)
        self.assertAlmostEqual(lo, 4.795 / 2, places=2)
        self.assertAlmostEqual(hi, 18.39 / 2, places=1)

    def test_wilson(self):
        lo, hi = stats.wilson_interval(8, 10)
        self.assertAlmostEqual(lo, 0.490, places=2)
        self.assertAlmostEqual(hi, 0.943, places=2)
        self.assertEqual(stats.wilson_interval(0, 0), (0.0, 1.0))

    def test_normal_ppf(self):
        self.assertAlmostEqual(stats.normal_ppf(0.975), 1.959964, places=5)
        self.assertAlmostEqual(stats.normal_ppf(0.5), 0.0, places=8)

    def test_binomial_p(self):
        self.assertAlmostEqual(stats.binom_two_sided_p(5, 10, 0.5), 1.0, places=9)
        self.assertAlmostEqual(stats.binom_two_sided_p(0, 10, 0.5), 2 / 1024, places=9)

    def test_slope_and_median(self):
        self.assertAlmostEqual(stats.linear_slope([0, 1, 2, 3], [1, 3, 5, 7]), 2.0)
        self.assertEqual(stats.median([3, 1, 2]), 2)
        self.assertEqual(stats.median([4, 1, 2, 3]), 2.5)


if __name__ == "__main__":
    unittest.main()
