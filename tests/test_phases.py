"""Exercise the real bot and report serializers with offline model and HTTP boundaries."""

import asyncio
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
import main
import submission_log
import submission_scores
from forecasting_tools.data_models.questions import DiscreteQuestion


def question(kind="binary", qid=1):
    fields = dict(
        question_text=f"Question {qid}?", page_url=f"https://example.invalid/q/{qid}",
        id_of_question=qid, id_of_post=100 + qid,
        resolution_criteria="See https://example.invalid/bulletin",
        close_time=datetime.now(timezone.utc) + timedelta(days=3),
    )
    if kind == "binary":
        return main.BinaryQuestion(**fields)
    if kind == "multiple_choice":
        return main.MultipleChoiceQuestion(options=["a", "b"], **fields)
    fields.update(open_lower_bound=False, open_upper_bound=True)
    if kind == "date":
        return main.DateQuestion(lower_bound=datetime(2026, 11, 1, tzinfo=timezone.utc),
                                 upper_bound=datetime(2026, 12, 1, tzinfo=timezone.utc), **fields)
    if kind == "discrete":
        return DiscreteQuestion(lower_bound=-.5, upper_bound=10.5, cdf_size=12, **fields)
    return main.NumericQuestion(lower_bound=0, upper_bound=10, **fields)


def model(name, answer):
    return SimpleNamespace(model=name, invoke=AsyncMock(return_value=answer))


class BotTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "submissions.fernet"
        self.enterContext(patch.dict(os.environ, {
            "METACULUS_TOKEN": "fake-token", "SUBMISSION_LOG_KEY": "",
            "ANTHROPIC_API_KEY": "fake", "ASKNEWS_API_KEY": "fake",
            "RESEARCH_STRATEGY": "control", "SUBMISSION_LOG": str(self.path),
            "RESEARCH_TOOLS": "direct:5", "RESEARCH_TOOL_NOTE": "true",
            "RESEARCHER": "", "PERPLEXITY_API_KEY": "", "EXTRA_FORECASTERS": "",
            "RESEARCH_WATCH_FILE": "", "OPENROUTER_API_KEY": "",
        }))
        # No model calls or HTTP, even if a mock above the boundary is accidentally bypassed.
        self.enterContext(patch.object(main.general_llm, "acompletion", side_effect=AssertionError))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError))
        self.submit = self.enterContext(patch.object(main.MetaculusClient, "_post_question_prediction"))
        self.comment = self.enterContext(patch.object(main.MetaculusClient, "post_question_comment"))
        self.primary = model("anthropic/claude-opus-5-5", "Probability: 40%")
        self.extra = model("openrouter/example/other", "Probability: 70%")

    def bot(self, *, research=False, primaries=2, publish=True):
        bot = main.RcForecastBot(
            research_reports_per_question=1, predictions_per_research_report=primaries + 1,
            extra_forecasters=[self.extra], skip_previously_forecasted_questions=False,
            publish_reports_to_metaculus=publish, metaculus_client=main.CommentWatchClient(),
            folder_to_save_reports_to=None, llms=main.build_llms("anthropic"),
        )
        if not research:
            bot.run_research = AsyncMock(return_value="Research")
        bot.summarize_research = AsyncMock(return_value="Summary")
        bot.get_llm = lambda *args: self.primary
        return bot

    async def test_comment_failure_still_records_exact_submission(self):
        self.comment.side_effect = RuntimeError("comment")
        result, = await self.bot().forecast_questions([question()], return_exceptions=True)
        self.assertIsInstance(result, BaseException)
        self.submit.assert_called_once()
        self.comment.assert_called_once()
        self.assertTrue(Path(f"{self.path}.updated").is_file())
        self.assertNotIn(b"probability_yes", self.path.read_bytes())
        (row,), skipped = submission_log.load()
        self.assertEqual(skipped, 0)
        self.assertEqual(row["payload"], self.submit.call_args.args[1])
        self.assertEqual(row["without"]["anthropic/claude-opus-5.5"], {"probability_yes": .7})
        self.assertEqual(row["without"]["example/other"], {"probability_yes": .4})
        with patch.dict(os.environ, SUBMISSION_LOG_KEY="a different key"):
            self.assertEqual(submission_log.load(), ([], 1))
        with self.path.open("ab") as out:
            out.write(b"broken\n")
        self.assertEqual(submission_log.load(), ([row], 1))
        self.assertIsNone(submission_log.current.get())

    async def test_dry_run_rejection_and_log_failure(self):
        result, = await self.bot(publish=False).forecast_questions([question()], return_exceptions=True)
        self.assertNotIsInstance(result, BaseException)
        self.submit.assert_not_called()
        self.submit.side_effect = RuntimeError("reject")
        await self.bot().forecast_questions([question()], return_exceptions=True)
        self.comment.assert_not_called()
        self.assertFalse(self.path.exists())
        self.submit.side_effect = None
        with patch.object(submission_log, "_append", side_effect=OSError("write error")):
            result, = await self.bot().forecast_questions([question()], return_exceptions=True)
        self.assertNotIsInstance(result, BaseException)
        self.comment.assert_called_once()

    async def test_serialize_real_categorical_and_grid_reports(self):
        async def parser(text, kind, **kwargs):
            return [kind.__args__[0](percentile=int(line.split(":")[0].split()[1])/100,
                                     value=line.split(": ")[1])
                    for line in text.splitlines()]

        self.enterContext(patch.object(main, "parse", parser))
        reviews = []
        for i, kind in enumerate(["multiple_choice", "numeric", "discrete", "date"], 2):
            q = question(kind, i)
            for offset, forecaster in enumerate([self.primary, self.extra]):
                if kind == "multiple_choice":
                    text = ["a: 70%\nb: 30%", "a: 20%\nb: 80%"][offset]
                else:
                    text = "\n".join(f"Percentile {level}: " + (
                        f"2026-11-{day+offset:02d}" if kind == "date" else str(day+offset)
                    ) for level, day in zip([10, 20, 40, 60, 80, 90], [2, 3, 4, 5, 6, 8]))
                forecaster.invoke.return_value = text
            result, = await self.bot().forecast_questions([q], return_exceptions=True)
            self.assertNotIsInstance(result, BaseException, repr(result))
            row = submission_log.load()[0][-1]
            payload = self.submit.call_args.args[1]
            self.assertEqual(row["payload"], payload)
            self.assertEqual(len(row["without"]), 2)
            if kind == "multiple_choice":
                forecast = {"probabilities": payload["probability_yes_per_category"]}
                resolution = "b"
            else:
                cdf = payload["continuous_cdf"]
                self.assertEqual(len(cdf), q.cdf_size)
                self.assertEqual(cdf, [p.percentile for p in result.prediction.get_cdf()])
                self.assertEqual(len(row["without"]["example/other"]["continuous_cdf"]), len(cdf))
                forecast = {"median": 5}
                resolution = "2026-11-05" if kind == "date" else "5"
            reviews.append(dict(
                question_id=i, post_id=q.id_of_post, question_type=kind, project_id=33121,
                status="resolved", scores={"spot_peer_score": 0}, forecast=forecast,
                forecast_time=row["posted_at"], spot_scoring_time=q.close_time.isoformat(),
                resolution=resolution,
            ))
        lines = submission_scores.report(reviews, submission_log.load()[0])
        self.assertIn("Matched 4 of 4", "\n".join(lines))
        self.assertEqual(self.submit.call_count, 4)
        self.assertEqual(self.comment.call_count, 4)

    async def test_one_bad_model_and_concurrent_questions(self):
        self.extra.invoke.return_value = "I think around 30% but"

        async def answer(prompt):
            await asyncio.sleep(0)
            return "Probability: 20%" if "Question 1?" in prompt else "Probability: 65%"

        self.primary.invoke.side_effect = answer
        await self.bot().forecast_questions([question(), question(qid=2)], return_exceptions=True)
        rows, _ = submission_log.load()
        self.assertEqual({r["question_id"]: r["payload"]["probability_yes"] for r in rows}, {1: .2, 2: .65})
        self.assertTrue(all(r["without"] == {} for r in rows))

    async def test_research_arms_and_fallback(self):
        article = ("**Update**\nProject delayed.\nPublish date: 2026-10-12\n"
                   "Source:[news](https://example.invalid/news)\n")
        self.news = self.enterContext(patch.object(
            main.ConfiguredAskNewsSearcher, "get_formatted_news_async", return_value=article))
        tools = [{"name": "web_search", "max_uses": 5}]
        notes = []

        async def web(prompt):
            notes.append((prompt, main.tool_rules(tools)))
            main.AnthropicSearchLlm._extract_citations(None, [SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(provider_specific_fields={"citations": [[
                    {"type": "web_search_result_location", "url": "https://example.invalid/bulletin"}
                ]]}),
            )])
            return "AUTHORITY | direct | 2026-10-13 | https://example.invalid/bulletin | revised date"

        search = self.enterContext(patch.object(main.AnthropicSearchLlm, "invoke", side_effect=web))
        for qid, (arm, primaries, independent) in enumerate([
            ("targeted", 2, True), ("control", 2, False), ("targeted", 1, False),
            ("targeted", 2, False),
        ], 1):
            os.environ["RESEARCH_STRATEGY"] = arm
            if qid == 4:
                self.news.return_value = article.replace("Project", "Polymarket")
            self.primary.invoke.reset_mock()
            result, = await self.bot(research=True, primaries=primaries).forecast_questions(
                [question(qid=qid)], return_exceptions=True)
            self.assertNotIsInstance(result, BaseException, repr(result))
            prompts = [call.args[0] for call in self.primary.invoke.call_args_list]
            self.assertEqual(sum("Independent AskNews view" in p for p in prompts), int(independent))
            self.assertIn("revised date", self.extra.invoke.call_args.args[0])
            self.assertEqual(sum("revised date" in p for p in prompts), primaries - int(independent))
            self.assertEqual("MARKET |" in notes[-1][0], arm == "targeted")
            self.assertEqual("relevant observations" in notes[-1][1], arm == "targeted")
            self.assertEqual("recent developments" in self.news.call_args.args[0], arm == "targeted")
            if arm == "targeted":
                self.assertIn("authority linked and cited", prompts[0])
                self.assertNotIn("a close match from a liquid market", prompts[0])
            row = submission_log.load()[0][-1]
            self.assertEqual((row["strategy"], row["independent"]), (arm, independent))
        self.assertEqual((search.call_count, self.news.call_count), (4, 4))
        self.assertNotIn("relevant observations", main.tool_rules(tools))

    async def test_provider_annotations_and_other_routes(self):
        url = "https://example.invalid/bulletin"
        annotation = {"type": "url_citation", "url_citation": {"url": url}}
        choices = [SimpleNamespace(message=SimpleNamespace(annotations=[annotation]))]
        for extra in ({"citations": [url]}, {}):
            with main.rs.capture() as receipts:
                self.assertEqual(main.CitedSearchLlm._extract_citations(
                    SimpleNamespace(model_extra=extra), choices), [url])
                self.assertEqual(receipts.cited, {url})
                self.assertEqual(receipts.documents, set())

    async def test_split_determinism_and_config(self):
        with patch.dict(os.environ, RESEARCH_STRATEGY=""):
            self.assertEqual(main.assigned_strategy(question()), "control")
        with patch.dict(os.environ, RESEARCH_STRATEGY="split"):
            arms = {i: main.assigned_strategy(question(qid=i)) for i in range(1, 51)}
            self.assertEqual(set(arms.values()), {"targeted", "control"})
            for i, arm in arms.items():
                self.assertEqual(main.assigned_strategy(question("numeric", i)), arm)
        with patch.dict(os.environ, RESEARCH_STRATEGY="typo"):
            with self.assertRaises(ValueError):
                main.research_strategy()
