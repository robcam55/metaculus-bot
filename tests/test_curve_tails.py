"""The number curve past the outermost stated levels and at closed bounds (forecast_guards._cdf_at)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from forecasting_tools import NumericDistribution, Percentile

import forecast_guards as guards

guards.install()
LEVELS = (0.1, 0.2, 0.4, 0.6, 0.8, 0.9)


def bins(values, lo, hi, open_lower, open_upper, size=200, levels=LEVELS, zero=None):
    dist = NumericDistribution(
        declared_percentiles=[Percentile(percentile=p, value=v) for p, v in zip(levels, values)],
        open_lower_bound=open_lower, open_upper_bound=open_upper, lower_bound=lo, upper_bound=hi,
        zero_point=zero, cdf_size=size + 1,
    )
    return np.diff([p.percentile for p in dist.get_cdf()], prepend=0, append=1)


class CurveTails(unittest.TestCase):
    def legal(self, p, open_lower, open_upper):
        size = len(p) - 2
        self.assertAlmostEqual(p.sum(), 1)
        self.assertGreaterEqual(p[1:-1].min(), 0.01 / size - 1e-9)
        self.assertLessEqual(p[1:-1].max(), 0.2 * 200 / size)
        for mass, is_open in ((p[0], open_lower), (p[-1], open_upper)):
            self.assertGreaterEqual(mass, 0.001) if is_open else self.assertAlmostEqual(mass, 0)

    def test_no_cliff_at_the_outermost_levels(self):
        p = bins([80, 90, 97, 103, 110, 120], 0, 200, True, True)
        self.legal(p, True, True)
        # bins 80 and 81 are either side of the stated 10th percentile
        self.assertLess(p[81] / p[80], 2.2)
        self.assertTrue(0.025 < p[0] < 0.05 and 0.025 < p[-1] < 0.05)
        self.assertAlmostEqual(p[:81].sum(), 0.1, delta=0.005)

    def test_value_at_a_closed_bound_stays_in_its_bucket(self):
        p = bins([0, 0.2, 1.4, 3.8, 9, 14], 0, 40, False, True)
        self.legal(p, False, True)
        self.assertGreater(p[1], 0.15)
        q = bins([95, 98, 100, 100, 100, 100], 0, 100, False, False)
        self.legal(q, False, False)
        self.assertEqual(int(q.argmax()), 200)

    def test_awkward_answers_stay_legal(self):
        for args in (
            ([5, 5, 5, 5, 5, 5], 0, 10, True, True),
            ([0, 0, 0, 0, 0, 0], 0, 10, False, True),
            ([-5, -4, -3, -2, -1, -0.5], 0, 10, True, True),
            ([11, 12, 13, 14, 15, 16], 0, 10, True, True),
            ([0, 0, 1, 1, 2, 3], -0.5, 20.5, False, True, 21),
            ([2, 5, 20, 90, 400, 900], 1, 1000, False, False, 200, LEVELS, 0),
            ([3, 4, 5, 6], 0, 10, True, True, 200, (0.2, 0.4, 0.6, 0.8)),
        ):
            with self.subTest(args=args):
                self.legal(bins(*args), args[3], args[4])


if __name__ == "__main__":
    unittest.main()
