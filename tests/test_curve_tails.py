"""The number curve past the outermost stated levels and at closed bounds (forecast_guards._cdf_at),
and the two rules that read it: the mixture's and the check of the smallest step."""

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from forecasting_tools import NumericDistribution, NumericQuestion, Percentile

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


def pooled(answers, lo, hi, size=200, levels=LEVELS, zero=None):
    """Several forecasts of one open-ended question through the mixture: the posted bins, and
    how many forecasts it left out."""
    q = NumericQuestion(
        question_text="How many?", page_url="https://example.invalid/q/1", lower_bound=lo, upper_bound=hi,
        open_lower_bound=True, open_upper_bound=True, zero_point=zero, cdf_size=size + 1,
    )  # fmt: skip
    members = [
        NumericDistribution.from_question([Percentile(percentile=p, value=v) for p, v in zip(levels, a)], q)
        for a in answers
    ]
    mean = np.mean([[p.percentile for p in m.get_cdf()] for m in members], axis=0)
    mixed = guards.mixture(members, q)
    everyone = np.allclose([p.percentile for p in mixed.declared_percentiles], mean, atol=1e-6)
    return np.diff([p.percentile for p in mixed.get_cdf()], prepend=0, append=1), everyone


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

    def test_tail_toward_a_near_closed_bound(self):
        # 10% beyond 85 on 0 to 100: both halves of the tail must come down to the bound, so
        # neither can fall faster than a straight line to it would
        p = bins([10, 20, 35, 50, 70, 85], 0, 100, False, False)
        self.legal(p, False, False)
        self.assertAlmostEqual(p[171], 0.0034, delta=0.0003)

    def test_tied_levels_do_not_make_a_wall(self):
        for answer in ([10, 20, 30, 40, 50, 50], [10, 10, 30, 40, 50, 60]):
            with self.subTest(answer=answer):
                p = bins(answer, 0, 100, True, True)
                self.legal(p, True, True)
                self.assertLess(p[1:-1].max(), 0.12)

    def test_levels_repeated_past_an_open_upper_bound(self):
        # the package marks a repeat with a hair that rounding loses on dates and on large
        # numbers; the curve then missed most of the probability beyond the bound
        day = lambda *d: datetime(*d, tzinfo=timezone.utc).timestamp()  # noqa: E731
        late = [day(2027, 1, 20), day(2027, 3, 1)] + [day(2027, 6, 30)] * 4
        for name, args, beyond in (
            ("dates", (late, day(2026, 12, 18), day(2027, 4, 1), False, True), 0.594),
            ("millions", ([2e6, 4e6, 6e6, 6e6, 6e6, 6e6], 0, 5e6, True, True), 0.594),
            ("small numbers", ([2, 4, 6, 6, 6, 6], 0, 5, True, True), 0.594),
        ):
            with self.subTest(name=name):
                p = bins(*args)
                self.legal(p, args[3], args[4])
                self.assertAlmostEqual(p[-1], beyond, delta=0.002)
        # on a log scale the upper bound's own place comes out a hair under 1, which cost a
        # pooled curve a quarter of what it holds beyond the bound
        one = bins([10, 16, 32, 50, 126, 250], 1, 100, True, True, 200, LEVELS, 0)
        three, _ = pooled([[10, 16, 32, 50, 126, 250]] * 3, 1, 100, zero=0)
        self.assertAlmostEqual(one[-1], 0.248, delta=0.002)
        self.assertAlmostEqual(three[-1], one[-1], delta=0.004)

    def test_more_than_200_bins(self):
        # Metaculus's smallest step shrinks as the bins grow; the package's doesn't, and it
        # lost the whole question
        nine = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
        for size, levels, answer in (
            (301, nine, [1, 2, 3, 5, 8, 12, 16, 20, 30]),
            (1000, LEVELS, [3, 5, 9, 14, 22, 30]),
            (1000, LEVELS, [10, 20, 40, 60, 80, 95]),
        ):
            with self.subTest(size=size, answer=answer):
                p, everyone = pooled([answer] * 3, -0.5, size - 0.5, size, levels)
                self.legal(p, True, True)
                self.assertTrue(everyone)
        with self.assertRaisesRegex(ValueError, "too close"):
            NumericDistribution(
                declared_percentiles=[Percentile(percentile=p, value=v) for p, v in ((0.1, 1), (0.100001, 2), (0.9, 3))],
                open_lower_bound=True, open_upper_bound=True, lower_bound=0, upper_bound=10, zero_point=None,
            )  # fmt: skip

    def test_mixture_keeps_two_camps_and_drops_a_misread_unit(self):
        # three forecasts at 139 to 153 and two at 155 to 167: ranges that part by a little
        near = [[140, 142, 145, 147, 150, 152], [141, 143, 146, 148, 151, 153], [139, 141, 144, 147, 150, 152]]
        p, everyone = pooled(near + [[155, 157, 159, 161, 164, 166], [156, 157, 160, 162, 164, 167]], 100, 200)
        self.legal(p, True, True)
        self.assertTrue(everyone)
        self.assertGreater(p[111:135].sum(), 0.25)
        # one well clear of the rest, and one in the wrong unit on a log scale
        p, everyone = pooled(near + [[170, 171, 173, 175, 177, 179]], 100, 200)
        self.assertFalse(everyone)
        self.assertLess(p[141:].sum(), 0.05)
        right = np.array([1e6, 1.5e6, 2.5e6, 4e6, 7e6, 1e7])
        p, everyone = pooled([right, right * 1.2, right * 0.9, right / 1e6], 1, 1e9, zero=0)
        self.assertFalse(everyone)
        self.assertLess(p[:100].sum(), 0.1)

    def test_mixture_keeps_two_camps_at_an_open_bound(self):
        # three just past the top and two just inside it: the curves stop at the bound, so the
        # middle one's range has almost no width there
        past = [[101, 102, 104, 106, 109, 112], [101.5, 102.5, 104, 106, 108, 111], [101, 102.5, 104.5, 107, 110, 113]]
        inside = [[90, 92, 94, 96, 98, 99], [89, 91, 93, 95, 97, 98.5]]
        for flip in (False, True):
            answers = [[100 - v for v in reversed(a)] for a in past + inside] if flip else past + inside
            p, everyone = pooled(answers, 0, 100)
            self.legal(p, True, True)
            self.assertTrue(everyone)
            self.assertLess(p[0 if flip else -1], 0.7)
        # one far inside is still left out
        p, everyone = pooled(past + [[40, 41, 42, 43, 44, 45]], 0, 100)
        self.assertFalse(everyone)


if __name__ == "__main__":
    unittest.main()
