"""Whole questions through the bot with the second forecaster off, silent and blended: what is
posted, what the private log keeps, and that nothing it does can cost the bot a forecast.
The panel's models, the research, Metaculus and Anthropic are all stand-ins on this machine."""

import asyncio
import json
import os
import re
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import litellm
import numpy as np
import requests

with mock.patch.dict(os.environ):
    for name in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "EXTRA_FORECASTERS", "AGENT_MODE"):
        os.environ.pop(name, None)
    import main
import agent_forecaster as af
import budget
import spend
import submission_log
from fake_anthropic import FakeAnthropic, error, fetch, reply, search, text
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.ai_models import general_llm

ADDRESS = "https://www.metaculus.com/questions/77/"
RISING = (20, 24, 30, 34, 38, 41, 44, 48, 53, 60, 66)
OWN_NUMBERS = "\n".join(
    ["Chance below range: 1%", "Chance above range: 2%"]
    + [f"Percentile {level}: {value}" for level, value in zip(af.LEVELS, RISING)]
)


def question(kind="binary", number=1, closes_in=timedelta(hours=3), **more):
    fields = dict(
        question_text=f"Question {number}?", page_url=ADDRESS, id_of_question=number, id_of_post=77,
        resolution_criteria="As the table says.", already_forecasted=False,
        close_time=datetime.now(timezone.utc) + closes_in, **more,
    )
    if kind == "multiple_choice":
        return MultipleChoiceQuestion(options=["Red", "Blue"], **fields)
    if kind == "numeric":
        return NumericQuestion(lower_bound=0, upper_bound=100, open_lower_bound=True, open_upper_bound=True, zero_point=None, **fields)
    return BinaryQuestion(**fields)


PANEL = {
    "binary": ["Probability: 30%", "Probability: 40%", "Probability: 55%"],
    "multiple_choice": ["Red: 70%\nBlue: 30%", "Red: 60%\nBlue: 40%", "Red: 80%\nBlue: 20%"],
    "numeric": [
        "\n".join(f"Percentile {p}: {v + shift}" for p, v in zip((10, 20, 40, 60, 80, 90), (30, 35, 45, 55, 65, 70)))
        for shift in (0, 2, 5)
    ],
}


class Posted:
    status_code, text, reason, url = 200, "", "OK", ""

    def raise_for_status(self):
        pass


class WholeQuestions(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(af, "RETRY_WAIT_S", 0.01))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def ask(self, questions, *script, mode="silent", limit=20.0, panel_fails=False, room=None, comments_fail=False):
        """Runs the questions and returns (results, posts, runs, the private log's records)."""
        questions = questions if isinstance(questions, list) else [questions]
        posts, runs, calls, headlines = [], [], {}, "**Headline** The table moved (2026-12-16)."
        fake = FakeAnthropic(*script) if script else None
        agent = None
        if fake:
            self.addCleanup(fake.close)
            agent = af.Agent(mode, runs=runs, room=room, client=fake.client)
            agent.time_limit = limit
        self.fake = fake

        async def model(**kwargs):
            prompt = str(kwargs["messages"])
            if "summarize the following research" in prompt:
                words = "A summary."
            elif "convert text into structured data" in prompt:  # the parser, for the panel's numbers
                found = re.findall(r"Percentile (\d+): (\d+)", prompt)
                words = json.dumps([{"percentile": int(p) / 100, "value": int(v)} for p, v in found])
            elif panel_fails:
                raise litellm.APIConnectionError(message="down", llm_provider="anthropic", model="x")
            else:
                number = re.search(r"Question (\d+)\?", prompt)[1]
                kind = next(q.question_type for q in questions if q.question_text == f"Question {number}?")
                asked = calls[number] = calls.get(number, 0) + 1
                words = "The base rate is low.\n\n" + PANEL[kind][(asked - 1) % 3]
            return litellm.ModelResponse(
                usage=litellm.Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
                choices=[{"message": {"role": "assistant", "content": words}, "finish_reason": "stop", "index": 0}],
            )

        async def research(bot, source, prompt, asked):
            await asyncio.sleep(0.01)
            return headlines if source == main.ASKNEWS_RESEARCHER else "The web says 41.2."

        def post(url, **kwargs):
            if comments_fail and url.endswith("/comments/create/"):
                raise requests.exceptions.ConnectionError("down")
            posts.append((url.rsplit("/api/", 1)[1], kwargs.get("json") or kwargs.get("data")))
            return Posted()

        log = self.folder / f"log-{time.monotonic_ns()}"
        client = main.CommentWatchClient(
            base_url="https://www.metaculus.com/api", token="metaculus-fake",
            sleep_seconds_between_requests=0, sleep_jitter_seconds=0,
        )  # fmt: skip
        settings = dict(
            ANTHROPIC_API_KEY="sk-fake", ASKNEWS_API_KEY="fake", METACULUS_TOKEN="metaculus-fake",
            SUBMISSION_LOG=str(log), SUBMISSION_LOG_KEY="a secret", RESEARCH_STRATEGY="control",
        )
        with (
            mock.patch.dict(os.environ, settings),
            mock.patch.object(general_llm, "acompletion", spend.metered(model)),
            mock.patch.object(main.RcForecastBot, "_run_one_research_source", research),
            mock.patch.object(requests, "post", post),
            mock.patch.object(time, "sleep", lambda s: None),
            spend.collecting() as self.ledger,
        ):
            bot = main.make_bot("anthropic", budget.TIERS["opus-3"], publish=True, metaculus_client=client, agent=agent)
            results = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
            records, unreadable = submission_log.load()
        self.assertEqual(unreadable, 0)
        self.assertEqual(bot._agent_runs, {})  # nothing is left behind, whatever happened
        self.assertTrue(all(run.task.done() for run in runs))
        return results, posts, runs, records

    @staticmethod
    def forecasts(posts):
        return [body for path, body in posts if path == "questions/forecast/"]

    @staticmethod
    def comments(posts):
        """The comments without the two lines that time and cost change."""
        bodies = [json.dumps(body) for path, body in posts if path == "comments/create/"]
        return [re.sub(r"\*(Time Spent|Total Cost)\*: [^\\]*", "", body) for body in bodies]

    def test_silent_changes_nothing_that_is_posted(self):
        good = {
            "binary": "Probability: 90%", "multiple_choice": "Red: 10%\nBlue: 90%", "numeric": OWN_NUMBERS,
        }
        for kind in PANEL:
            results, posts, _, records = self.ask(question(kind))
            self.assertFalse(isinstance(results[0], BaseException), results)
            self.assertEqual((len(self.forecasts(posts)), len(self.comments(posts)), len(records)), (1, 1, 1))
            cases = {
                "answers": ([reply(*fetch(1), text(good[kind]))], "answered", True),
                "can't be read": ([reply(*fetch(1), text("?")), reply(text("?"))], "unreadable answer", False),
                "is refused": ([error(401, "authentication_error", "x")], "AuthenticationError (authentication_error)", False),
                "stalls": ([reply(*fetch(1), text("x"), stall=(2, 30))], "time limit", False),
            }
            for case, (script, status, answered) in cases.items():
                with self.subTest(kind=kind, case=case):
                    with_it = self.ask(question(kind), *script, limit=0.6 if case == "stalls" else 20)
                    self.assertFalse(isinstance(with_it[0][0], BaseException), with_it[0])
                    self.assertEqual(self.forecasts(with_it[1]), self.forecasts(posts))
                    self.assertEqual(self.comments(with_it[1]), self.comments(posts))
                    (run,), (main_line, own_line) = with_it[2], with_it[3]
                    self.assertEqual((run.status, run.answered), (status, answered))
                    self.assertIsNotNone(run.panel)
                    changing = ("started_at", "posted_at")
                    self.assertEqual(
                        {k: v for k, v in main_line.items() if k not in changing},
                        {k: v for k, v in records[0].items() if k not in changing},
                    )
                    self.assertNotIn("question_id", own_line)
                    self.assertEqual((own_line["agent_for"], own_line["post_id"]), (1, 77))
                    self.assertEqual([own_line[k] for k in changing], [main_line[k] for k in changing])
                    self.assertEqual((own_line["agent"]["mode"], own_line["agent"]["status"]), ("silent", status))
                    self.assertEqual(own_line["agent"]["payload"] is not None, answered)
                    self.assertEqual(own_line["agent"]["label"], "anthropic/claude-opus-5-5-agent")
                    own = own_line["agent"]
                    self.assertEqual(
                        (own["cost"], own["seconds"], own["searches"], own["pages"], own["requests"]),
                        (round(run.cost, 4), round(run.seconds, 1), [run.searches, run.searches_failed],
                         [run.pages, len(run.pages_failed)], run.requests),
                    )
                    self.assertEqual(len(af.silent_runs(with_it[3])), 1)
        self.assertEqual(set(own_line["agent"]) & {"text", "report"}, set())

    def test_the_log_keeps_what_failed(self):
        script = reply(*search(1, error="too_many_requests"), *fetch(1, error="url_not_accessible"), *fetch(2), text("Probability: 90%"))
        _, _, (run,), (_, line) = self.ask(question(), script)
        self.assertEqual((line["agent"]["searches"], line["agent"]["pages"]), ([0, 1], [1, 1]))
        self.assertGreater(line["agent"]["cost"], 0)

    def test_one_that_never_got_its_turn(self):
        """Logged without a forecast, so the table and the 20 count it."""
        with mock.patch.object(af, "STARTED", time.monotonic() - af.LAST_START_S - 1):
            _, posts, (run,), records = self.ask(question(), reply(text("x")))
        self.assertEqual((len(self.forecasts(posts)), run.status), (1, "not started: too late in the run"))
        self.assertEqual((records[1]["agent"]["payload"], records[1]["agent"]["status"]), (None, run.status))
        self.assertEqual(len(af.silent_runs(records)), 1)

    def test_what_it_is_told(self):
        self.ask(question(), reply(*fetch(1), text("Probability: 90%")))
        told = self.fake.requests[0]["messages"][0]["content"]
        self.assertIn("Question 1?", told)
        self.assertIn("The table moved (2026-12-16)", told)  # AskNews's items
        self.assertNotIn("The web says", told)  # never the panel's web research
        self.assertNotIn("metaculus.com", told)

    def test_blend_posts_the_average(self):
        results, posts, (run,), records = self.ask(
            question(), reply(*fetch(1), text("The table opened.\n\nProbability: 90%")), mode="blend"
        )
        self.assertAlmostEqual(self.forecasts(posts)[0][0]["probability_yes"], (0.4 + 0.9) / 2)
        self.assertAlmostEqual(results[0].prediction, 0.65)
        (comment,) = self.comments(posts)
        self.assertIn("*Forecaster 4*: 90.0%\\nModel: anthropic/claude-opus-5-5-agent", comment)
        self.assertIn("The table opened.", comment)
        (record,) = records
        self.assertEqual(record["panel"], {"probability_yes": 0.4})
        self.assertEqual((record["agent"]["mode"], record["agent"]["payload"]), ("blend", {"probability_yes": 0.9}))
        self.assertAlmostEqual(record["payload"]["probability_yes"], 0.65)
        self.assertEqual(record["models"], ["anthropic/claude-opus-5.5"] * 3)  # the panel's
        self.assertIn("*Forecaster 4*", results[0].explanation)
        # Its cost is in the comment's total
        costs = []
        for mode in ("silent", "blend"):
            script = reply(*fetch(1), text("Probability: 90%"), usage={"output_tokens": 100_000})
            _, posts, (run,), _ = self.ask(question(), script, mode=mode)
            (body,) = [json.dumps(body) for path, body in posts if path == "comments/create/"]
            costs.append(float(re.search(r"\*Total Cost\*: \$([\d.]+)", body)[1]))
        self.assertGreater(run.cost, 2)
        self.assertAlmostEqual(costs[1] - costs[0], run.cost, delta=0.01)

        _, posts, _, (record,) = self.ask(
            question("multiple_choice"), reply(*fetch(1), text("Red: 10%\nBlue: 90%")), mode="blend"
        )
        posted = self.forecasts(posts)[0][0]["probability_yes_per_category"]
        self.assertAlmostEqual(posted["Red"], (0.7 + 0.1) / 2)

        _, posts, _, (record,) = self.ask(question("numeric"), reply(*fetch(1), text(OWN_NUMBERS)), mode="blend")
        posted = np.array(self.forecasts(posts)[0][0]["continuous_cdf"])
        both = [np.array(record[k]["continuous_cdf"]) for k in ("panel",)] + [np.array(record["agent"]["payload"]["continuous_cdf"])]
        np.testing.assert_allclose(posted, sum(both) / 2, atol=2e-6)
        self.assertGreater(abs(both[0] - both[1]).max(), 0.05)
        self.assertGreaterEqual(np.diff(posted).min(), 5e-5 - 1e-12)

    def test_blend_falls_back_to_the_panel(self):
        _, alone, _, _ = self.ask(question())
        for script, limit in (
            ([error(401, "authentication_error", "x")], 20),
            ([reply(*fetch(1), text("?")), reply(text("?"))], 20),
            ([reply(*fetch(1), text("x"), stall=(2, 30))], 0.6),
        ):
            results, posts, (run,), (record,) = self.ask(question(), *script, mode="blend", limit=limit)
            self.assertEqual(self.forecasts(posts), self.forecasts(alone))
            self.assertEqual(self.comments(posts), self.comments(alone))
            self.assertFalse(run.blended)
            self.assertEqual((record["agent"]["payload"], record["panel"]), (None, record["payload"]))
        # One that fails to average is left out too
        with mock.patch.object(af, "even_blend", side_effect=ValueError("no")):
            _, posts, _, _ = self.ask(question(), reply(*fetch(1), text("Probability: 90%")), mode="blend")
        self.assertEqual(self.forecasts(posts), self.forecasts(alone))
        self.assertEqual(self.comments(posts), self.comments(alone))

    def test_blend_never_waits_past_the_close(self):
        slow = reply(*fetch(1), text("x"), stall=(2, 30))
        started = time.monotonic()
        _, posts, (run,), _ = self.ask(question(closes_in=timedelta(minutes=9)), slow, mode="blend")
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(self.forecasts(posts)[0][0]["probability_yes"], 0.4)
        self.assertEqual(run.status, "cancelled")

    def test_a_question_that_fails_stops_it(self):
        started = time.monotonic()
        results, posts, (run,), records = self.ask(
            question(), reply(*fetch(1), text("x"), stall=(2, 90)), panel_fails=True, limit=90.0
        )
        self.assertLess(time.monotonic() - started, 45)  # the panel's own tries take about 10
        self.assertIsInstance(results[0], BaseException)
        self.assertEqual((posts, run.answered), ([], False))
        for record in records:  # nothing that could be read as a submission
            self.assertNotIn("question_id", record)
            self.assertIsNone(record["posted_at"])

    def test_a_lost_comment_keeps_it(self):
        results, posts, (run,), records = self.ask(
            question(), reply(*fetch(1), text("Probability: 90%"), stall=(2, 0.5)), comments_fail=True
        )
        self.assertIsInstance(results[0], BaseException)  # as before: the package's error stands
        self.assertEqual((len(self.forecasts(posts)), run.value), (1, 0.9))
        self.assertEqual([("question_id" in r, "agent" in r) for r in records], [(True, False), (False, True)])

    def test_parts_of_a_group_question(self):
        """They share one address. Each gets its own run, and its own answer."""

        def by_question(body):
            number = int(re.search(r"Question (\d)\?", body["messages"][0]["content"])[1])
            return reply(*fetch(1), text(f"Probability: {number * 20}%"))

        parts = [question(number=n) for n in (1, 2, 3)]
        _, _, runs, records = self.ask(parts, by_question)
        own = {r["agent_for"]: r["agent"]["payload"]["probability_yes"] for r in records if "agent_for" in r}
        self.assertEqual(own, {1: 0.2, 2: 0.4, 3: 0.6})
        _, posts, _, _ = self.ask(parts, by_question, mode="blend")
        posted = {body[0]["question"]: body[0]["probability_yes"] for body in self.forecasts(posts)}
        self.assertEqual({k: round(v, 6) for k, v in posted.items()}, {1: 0.3, 2: 0.4, 3: 0.5})

    def test_room(self):
        parts = [question(number=n) for n in (1, 2, 3)]
        results, posts, runs, records = self.ask(parts, lambda body: reply(*fetch(1), text("Probability: 50%")), room=2)
        self.assertEqual((len(self.forecasts(posts)), len(runs), len(af.silent_runs(records))), (3, 2, 2))

    def test_a_line_cut_off_in_the_log(self):
        """A run killed while it wrote leaves half a line. The next one starts on a line of its own."""
        path = self.folder / "cut off"
        with mock.patch.dict(os.environ, SUBMISSION_LOG=str(path), SUBMISSION_LOG_KEY="a secret"):
            submission_log._append({"version": 1, "n": 1})
            path.write_bytes(path.read_bytes() + path.read_bytes()[:50])
            submission_log._append({"version": 1, "n": 2})
            submission_log._append({"version": 1, "n": 3})
            records, unreadable = submission_log.load()
        self.assertEqual(([r["n"] for r in records], unreadable), ([1, 2, 3], 1))
        self.assertEqual(path.read_bytes().count(b"\n"), 4)

    def test_its_cost_is_counted(self):
        self.ask(question(), reply(*fetch(1), text("Probability: 90%")))
        own = [c for c in self.ledger.calls if c.part == af.PART]
        self.assertEqual([(c.question, c.model) for c in own], [(ADDRESS, "anthropic/claude-opus-5-5")])
        page = "\n".join(spend.breakdown("FutureEval", self.ledger))
        self.assertIn("| Second forecaster |", page)

    def test_trouble_before_it_starts(self):
        _, alone, _, _ = self.ask(question())
        for name in ("brief", "asks"):
            with mock.patch.object(af, name, side_effect=RuntimeError("no")):
                for mode in ("silent", "blend"):
                    results, posts, runs, _ = self.ask(question(), reply(text("x")), mode=mode)
                    self.assertEqual((self.forecasts(posts), runs), (self.forecasts(alone), []))


if __name__ == "__main__":
    unittest.main()
