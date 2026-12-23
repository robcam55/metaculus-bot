"""Offline examples for scoring exact, timestamp-matched submissions."""

import math
import unittest

import submission_scores as scoring


def pair(qid=1, kind="binary", resolution="no"):
    q = {
        "post_id": 100 + qid, "question_id": qid, "question_type": kind, "project_id": 33121,
        "status": "resolved", "resolution": resolution,
        "forecast_time": "2026-12-01T00:00:03Z", "spot_scoring_time": "2026-12-01T00:30:00Z",
        "scores": {"spot_peer_score": 5.0}, "forecast": {"probability_yes": .2},
    }
    r = {
        "version": 1, "post_id": q["post_id"], "question_id": qid, "strategy": "control",
        "started_at": "2026-12-01T00:00:01Z", "posted_at": "2026-12-01T00:00:04Z",
        "payload": {"probability_yes": .2}, "without": {"A": {"probability_yes": .6}},
    }
    if kind == "multiple_choice":
        q["forecast"] = {"probabilities": {"a": .3, "b": .7}}
        r["payload"] = {"probability_yes_per_category": {"a": .3, "b": .7}}
        r["without"] = {"A": {"probability_yes_per_category": {"b": .4, "a": .6}}}
    elif kind in ("numeric", "discrete", "date"):
        q["forecast"] = {"median": 0.2}
        r["scale"] = {
            "range_min": -.5, "range_max": 2.5, "zero_point": None,
            "open_lower_bound": False, "open_upper_bound": False,
        }
        r["payload"] = {"continuous_cdf": [0, .7, .9, 1]}
        r["without"] = {"A": {"continuous_cdf": [0, .35, .85, 1]}}
    return q, r


class ScoreTests(unittest.TestCase):
    def test_split_is_unpaired_and_excludes_other_runs(self):
        questions, records = [], []
        for qid, score in enumerate([1, 3, 5, 7, 101], 1):
            q, r = pair(qid)
            q["scores"]["spot_peer_score"] = score
            r.update(experiment="split" if qid < 5 else "targeted",
                     strategy="control" if qid < 3 else "targeted")
            questions.append(q)
            records.append(r)
        lines = scoring.report(questions, records)
        self.assertIn("| Fall 2026 | binary | 2 | 2 | +4.00 ± 1.41 |", lines)

        # Questions the second forecaster was averaged into don't count for the split, and the
        # page says how many. One it worked on without a forecast went out as the panel's, and
        # one outside the trial isn't counted
        for qid, score, own, trial in ((6, -40, .6, "split"), (7, 5, None, "split"), (8, 0, .6, "targeted")):
            q, r = pair(qid)
            q["scores"]["spot_peer_score"] = score
            r.update(experiment=trial, strategy="targeted", panel={"probability_yes": .2},
                     agent={"payload": own and {"probability_yes": own}})
            questions.append(q)
            records.append(r)
        self.assertNotIn("Left out", "\n".join(lines))
        lines = scoring.report(questions, records)
        self.assertIn("| Fall 2026 | binary | 3 | 2 | +3.67 ± 1.20 |", lines)
        self.assertIn("Left out: 1 with the second forecaster averaged in", "\n".join(lines))
        self.assertIn("| Fall 2026 | split / targeted | all | 4 | -5.75 ± 11.43 | 0 |", lines)

    def test_a_later_season_counts(self):
        named = {"project_name": "Spring 2027 FutureEval Bot Tournament"}, {"project_slug": "spring-futureeval-2027"}
        for names in named:
            q, r = pair()
            q.update(project_id=33400, **names)
            self.assertIn("| Spring 2027 | control | all | 1 | +5.00 | 0 |", scoring.report([q], [r]))
        for other in ({"project_name": "Market Pulse 27Q1"}, {"project_slug": "metaculus-cup-spring-2027"}):
            q, r = pair()
            q.update(project_id=33401, **other)
            self.assertIn("outside tournament scope (1)", "\n".join(scoring.report([q], [r])))

    def test_paired_points_and_coverage(self):
        binary, br = pair()
        mc, mr = pair(2, "multiple_choice", "a")
        count, cr = pair(3, "discrete", "0")
        count["scores"]["spot_baseline_score"] = 50 * math.log(.7 * 3)
        lines = scoring.report([binary, mc, count], [mr, cr, br])
        self.assertIn("| Fall 2026 | control | binary | A | 1 | +69.31 |", lines)
        self.assertIn("| Fall 2026 | control | multiple_choice | A | 1 | -69.31 |", lines)
        self.assertIn("| Fall 2026 | control | discrete | A | 1 | +34.66 |", lines)
        self.assertIn("| Fall 2026 | control | all | A | 3 | +11.55 ± 41.65 |", lines)
        # A 70% mass on outcome zero spans the 10th percentile. Exactly 6/7 of
        # PIT draws from its interval fall inside the nominal 80% band.
        self.assertIn(
            "| Fall 2026 | control | discrete | 1 | 14.3% | 85.7% | 0.0% | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 |",
            lines,
        )

    def test_open_tails_and_bounds(self):
        q, r = pair(1, "numeric", "below_lower_bound")
        r["scale"].update(open_lower_bound=True, open_upper_bound=True)
        r["payload"] = {"continuous_cdf": [.2, .3, .5, .95]}
        r["without"] = {"A": {"continuous_cdf": [.1, .25, .5, .9]}}
        q["scores"]["spot_baseline_score"] = 50 * math.log(4)
        for resolution in ("-1", "below_lower_bound"):
            lines = scoring.report([{**q, "resolution": resolution}], [r])
            self.assertIn("| Fall 2026 | control | numeric | A | 1 | +34.66 |", lines)
            self.assertIn(
                "| Fall 2026 | control | numeric | 1 | 50.0% | 50.0% | 0.0% | 1 / 0.25 | 1 / 0.20 | 0 / 0.05 |",
                lines,
            )
        q["scores"]["spot_baseline_score"] = 0
        for resolution in ("3.1", "above_upper_bound"):
            lines = scoring.report([{**q, "resolution": resolution}], [r])
            self.assertIn("| Fall 2026 | control | numeric | A | 1 | -34.66 |", lines)
            self.assertIn(
                "| Fall 2026 | control | numeric | 1 | 0.0% | 0.0% | 100.0% | 1 / 0.25 | 0 / 0.20 | 1 / 0.05 |",
                lines,
            )
        for value, idx in [("-.5", 1), (".5", 1), (".50001", 2), ("2.5", 3)]:
            self.assertEqual(scoring._bucket("numeric", value, r["scale"], 3), idx)

    def test_one_grid_per_question_even_with_no_or_many_alternatives(self):
        q1, r1 = pair(1, "discrete", "1")
        q2, r2 = pair(2, "discrete", "2")
        r1["without"]["B"] = r1["without"]["A"]
        r2["without"] = {}
        lines = scoring.report([q1, q2], [r1, r2])
        self.assertIn("Excluded model comparisons — question without alternatives (1).", lines)
        self.assertIn(
            "| Fall 2026 | control | discrete | 2 | 0.0% | 50.0% ± 50.0% | 50.0% | "
            "0 / 0.00 | 0 / 0.00 | 0 / 0.00 |", lines,
        )
        self.assertIn("| Fall 2026 | control | discrete | B | 1 | -45.81 |", lines)

    def test_log_grid_and_utc_dates(self):
        q, r = pair(1, "numeric", "10")
        r["scale"].update(range_min=1, range_max=1000, zero_point=0)
        self.assertEqual(scoring._bucket("numeric", "10", r["scale"], 3), 1)
        self.assertEqual(scoring._bucket("numeric", "99", r["scale"], 3), 2)
        q, r = pair(1, "date", "1970-01-02")
        r["scale"].update(range_min=0, range_max=3 * 86400)
        for stamp in ("1970-01-02", "1970-01-01T19:00:00-05:00"):
            lines = scoring.report([{**q, "resolution": stamp}], [r])
            self.assertIn("| Fall 2026 | control | date | A | 1 | +34.66 |", lines)

    def test_separate_experiment_and_tournament(self):
        q1, r1 = pair()
        q2, r2 = pair(2)
        q3, r3 = pair(3)
        q3.update(project_id=333, project_slug="minibench-2026-11-16")
        r1.update(experiment="split", strategy="targeted", independent=True)
        r2.update(strategy="targeted")
        r3.update(experiment="split")
        lines = scoring.report([q1, q2, q3], [r1, r2, r3])
        self.assertIn("| Fall 2026 | split / targeted | all | 1 | +5.00 | 1, +5.00 |", lines)
        self.assertIn("| Fall 2026 | targeted | all | A | 1 | +69.31 |", lines)
        self.assertIn("| MiniBench | split / control | all | A | 1 | +69.31 |", lines)

    def test_removals_require_a_known_panel_and_actual_participant(self):
        q, r = pair()
        r["models"] = ["A", "A", "C"]
        r["without"]["B"] = {"probability_yes": .7}
        lines = scoring.report([q], [r])
        self.assertIn("| Fall 2026 | control | all | A | 1 | +69.31 |", lines)
        self.assertNotIn("| B |", "\n".join(lines))
        self.assertIn("missing alternative (1), model absent from panel (1)", "\n".join(lines))
        for models in (["A", ""], ["A", "A"], []):
            lines = scoring.report([q], [{**r, "models": models}])
            self.assertIn("Matched 1 of 1", "\n".join(lines))
            self.assertNotIn("**Marginal contribution by model**", lines)

    def test_a_models_worth_is_kept_apart_for_each_opus_beside_it(self):
        gemini, questions, records = "openrouter/google/gemini-4-argon", [], []
        for qid, opus in enumerate(("anthropic/claude-opus-5-5", "anthropic/claude-opus-5-6", "anthropic/claude-opus-5-6"), 1):
            q, r = pair(qid)
            r["models"], r["without"] = [opus, opus, gemini], {opus: r["without"]["A"], gemini: r["without"]["A"]}
            questions.append(q)
            records.append(r)
        text = "\n".join(scoring.report(questions, records))
        self.assertIn(f"| control | all | {gemini}, beside anthropic/claude-opus-5-5 | 1 |", text)
        self.assertIn(f"| control | all | {gemini}, beside anthropic/claude-opus-5-6 | 2 |", text)
        self.assertIn("| control | all | anthropic/claude-opus-5-6 | 2 |", text)

    def test_no_guessing_which_submission_was_scored(self):
        q, r = pair()
        for edit in [
            {"project_id": 1}, {"status": "open"}, {"scores": {}}, {"forecast_time": None},
            {"forecasted": False}, {"project_id": 1, "project_name": "MiniBench - example"},
            {"forecast_time": "2026-12-01T00:00:12Z"}, {"forecast_time": "2026-11-30T23:59:53Z"},
            {"spot_scoring_time": "2026-12-01T00:00:03Z"}, {"forecast": {"probability_yes": .21}},
            {"forecast_time": "2026-12-01T00:00:03"}, {"post_id": 13},
        ]:
            with self.subTest(edit=edit):
                self.assertIn("Matched 0 of 1", "\n".join(scoring.report([{**q, **edit}], [r])))
        for qs, records in [
            ([q], []), ([q], [r, r]), ([q, q], [r]), ([q], [{**r, "version": 2}]),
            ([q], [{**r, "strategy": "unknown"}]),
        ]:
            self.assertIn("Matched 0 of", "\n".join(scoring.report(qs, records)))
        q["forecast_time"] = "2026-11-30T19:00:06-05:00"  # 2s skew
        self.assertIn("Matched 1 of 1", "\n".join(scoring.report([q], [r])))

    def test_invalid_payloads_and_baseline_mismatch(self):
        q, r = pair(1, "numeric", "0")
        for cdf in [[0, .6, .5, 1], [.05, .7, .8, 1], [0, math.nan, 1], []]:
            bad = {**r, "payload": {"continuous_cdf": cdf}}
            self.assertIn("Matched 0 of 1", "\n".join(scoring.report([q], [bad])))
        q["scores"]["spot_baseline_score"] = -1
        self.assertIn("review mismatch", "\n".join(scoring.report([q], [r])))
        q, r = pair(1, "multiple_choice", "a")
        r["without"]["B"] = {"probability_yes_per_category": {"a": .3, "c": .7}}
        lines = scoring.report([q], [r])
        self.assertIn("| Fall 2026 | control | multiple_choice | A | 1 | -69.31 |", lines)
        self.assertIn("Excluded model comparisons — invalid alternative (1).", lines)
        self.assertNotIn("| B |", "\n".join(lines))

    def test_second_forecaster_is_paired_with_the_panel(self):
        def ran(r, posted, panel, own):
            """The record of a question it worked on: what was posted, and the two parts of it."""
            return {**r, "payload": {"probability_yes": posted}, "panel": {"probability_yes": panel},
                    "agent": {"requests": 3, "payload": None if own is None else {"probability_yes": own}}}

        # Resolved no. The panel gave that .8, the second forecaster .4, so .6 was posted
        (q1, r1), (q2, r2) = pair(1), pair(2)
        before = scoring.report([q1, q2], [r1, r2])
        self.assertNotIn("Second forecaster", "\n".join(before))
        q1["forecast"]["probability_yes"] = .4
        both = [ran(r1, .4, .2, .6), ran(r2, .2, .2, None)]  # it gave the second no forecast
        lines = scoring.report([q1, q2], both)
        alone, even = 100 * math.log(.5), 100 * math.log(.75)
        row = f"| 2 | 1 | {alone / 2:+.2f} ± {-alone / 2:.2f} | {even / 2:+.2f} ± {-even / 2:.2f} |"
        for key in ("Both | all", "Fall 2026 | all", "Fall 2026 | binary"):
            self.assertIn(f"| {key} {row}", lines)
        # The comparison of models stays about the panel
        self.assertIn("| Fall 2026 | control | all | A | 2 | +69.31 ± 0.00 |", lines)
        # A try that came to nothing is no submission
        failed = {"version": 1, "agent_for": 1, "post_id": r1["post_id"], "agent": {"status": "cancelled", "cost": .7}}
        self.assertEqual(scoring.report([q1, q2], [failed, *both, failed]), lines)
        # A bad one is left out, and says so
        for own in (1.0, "x"):
            lines = scoring.report([q1], [ran(r1, .4, .2, own)])
            self.assertIn("Excluded model comparisons — invalid second forecast (1).", lines)
            self.assertIn("| Fall 2026 | control | all | A | 1 | +69.31 |", lines)
        # Without a panel forecast that can be read there is nothing to pair it with
        for panel in ({"probability_yes": 1.0}, {"x": 1}):
            lines = "\n".join(scoring.report([q1], [{**both[0], "panel": panel}]))
            self.assertIn("invalid panel forecast (1)", lines)
            self.assertNotIn("Second forecaster", lines)
            self.assertNotIn("| all | A |", lines)

        # Numbers are scored at half the rate, on the realized bin
        q, r = pair(3, "discrete", "0")
        own = {"requests": 3, "payload": {"continuous_cdf": [0, .35, .85, 1]}}
        lines = scoring.report([q], [{**r, "panel": r["payload"], "agent": own}])
        self.assertIn(f"| Fall 2026 | discrete | 1 | 0 | {50 * math.log(.5):+.2f} | {50 * math.log(.75):+.2f} |", lines)


if __name__ == "__main__":
    unittest.main()
