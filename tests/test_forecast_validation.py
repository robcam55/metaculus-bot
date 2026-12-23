"""Offline forecast and parser checks. All model responses are local fixtures."""

import asyncio
import contextlib
import io
import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import litellm
from forecasting_tools import DatePercentile, GeneralLlm, Percentile
from forecasting_tools.ai_models import general_llm

import forecast_guards as guards
import forecast_validation as fv
import spend


class CompletionTests(unittest.TestCase):
    def test_cutoff_drops_only_its_member_and_still_counts_cost(self):
        async def reply(**kwargs):
            await asyncio.sleep(0)
            stop = "length" if "cutoff" in str(kwargs["messages"]) else "stop"
            return litellm.ModelResponse(
                id="gen-fake",
                usage=litellm.Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110, cost=0.002),
                choices=[{
                    "message": {"role": "assistant", "content": "Probability: 40%"},
                    "finish_reason": stop, "index": 0,
                }],
            )

        async def run():
            model = GeneralLlm(model="openrouter/openai/gpt-4o-mini", api_key="fake", allowed_tries=1)
            return await asyncio.gather(
                fv.invoke(model, "cutoff"), fv.invoke(model, "whole"), return_exceptions=True
            )

        with patch.object(general_llm, "acompletion", spend.metered(reply)), spend.collecting() as ledger:
            cut, whole = asyncio.run(run())
        self.assertIsInstance(cut, fv.NoReply)  # the extra forecasters' alert reads this name
        self.assertIn("length", str(cut))
        self.assertEqual(whole, "Probability: 40%")
        self.assertCountEqual([c.stop for c in ledger.calls], ["length", "stop"])
        self.assertAlmostEqual(ledger.total(), 0.004)

    def test_parser_rejects_incomplete_sample_even_without_a_ledger(self):
        @spend.metered
        async def reply(stop):
            return {"choices": [{"finish_reason": stop}]}

        for stop in ("length", "max_tokens", "content_filter", "refusal"):
            with self.subTest(stop=stop):
                with self.assertRaisesRegex(ValueError, "parser") as caught, fv.completed_reply("parser"):
                    asyncio.run(reply(stop))
                    asyncio.run(reply("stop"))
                # a parser that was cut off says nothing about the forecaster
                self.assertNotIsInstance(caught.exception, fv.NoReply)
        with fv.completed_reply("parser"):
            asyncio.run(reply("stop"))

    def test_a_refused_forecast_goes_to_the_older_opus_and_says_so(self):
        new, old = "anthropic/claude-opus-5-6", "anthropic/claude-opus-5-5"
        said = "Probability: 40%"
        note = "(claude-opus-5-6 refused this question, so claude-opus-5-5 wrote this forecast.)\n\n"

        page = io.StringIO()  # GitHub would show this test's warnings on the pull request

        def ask(model, replies, tries=1):
            """`replies`: what each model does on each call, a (text, stop reason) or an error."""
            asked, left = [], {name: list(found) for name, found in replies.items()}

            async def reply(**kwargs):
                asked.append(kwargs)
                found = left[kwargs["model"]].pop(0)
                if isinstance(found, Exception):
                    raise found
                return litellm.ModelResponse(choices=[{
                    "message": {"role": "assistant", "content": found[0]}, "finish_reason": found[1], "index": 0,
                }])  # fmt: skip

            llm = GeneralLlm(model=model, api_key="fake", allowed_tries=tries, max_tokens=32000, reasoning_effort="high")
            fakes = patch.object(general_llm, "acompletion", spend.metered(reply)), patch("asyncio.sleep", AsyncMock())
            with fakes[0], fakes[1], contextlib.redirect_stdout(page):
                try:
                    return asyncio.run(fv.invoke(llm, "prompt")), asked
                except Exception as e:
                    return e, asked

        with self.assertLogs("forecast_validation", "WARNING") as logged:
            answer, asked = ask(new, {new: [("I can't help", "refusal")], old: [(said, "stop")]})
        self.assertEqual(answer, note + said)
        self.assertEqual(fv.binary_probability(answer), 0.4)  # the note is never read as an answer
        self.assertIn(f"{new} refused this forecast; {old} answers in its place", logged.output[0])
        self.assertIn("::warning title=Forecast refused::claude-opus-5-6 refused a forecast", page.getvalue())
        self.assertEqual([a["model"] for a in asked], [new, old])
        same = [{k: v for k, v in a.items() if k != "model"} for a in asked]
        self.assertEqual(same[0], same[1])  # the key, the effort and the room for an answer go along
        self.assertEqual(same[1]["reasoning_effort"], "high")
        for names, rows in ((["Yes, by May", "No"], "Yes, by May: 30%\nNo: 70%"), (None, "Percentile 10: 5\nPercentile 90: 9")):
            text = note + rows
            self.assertEqual(fv.options(text, names).to_dict()["No"] if names else fv.percentile_block(text), 0.7 if names else rows)
        # a blank refusal is asked again by the library, and whatever comes last counts
        answer, asked = ask(new, {new: [("", "refusal"), (said, "stop")]}, tries=2)
        self.assertEqual((answer, len(asked)), (said, 2))
        # it can come as an error too, or under OpenRouter's name for it
        blocked = litellm.ContentPolicyViolationError("Output blocked", new, "anthropic")
        router = [f"openrouter/anthropic/claude-opus-5.{n}" for n in (6, 5)]
        for replies, tries, models in (
            ({new: [("", "refusal")] * 2, old: [(said, "stop")]}, 2, [new, new, old]),
            ({new: [blocked], old: [(said, "stop")]}, 1, [new, old]),
            ({router[0]: [("no", "content_filter")], router[1]: [(said, "stop")]}, 1, router),
        ):
            with self.subTest(models=models), self.assertLogs("forecast_validation", "WARNING"):
                answer, asked = ask(models[0], replies, tries)
                self.assertTrue(str(answer).endswith("wrote this forecast.)\n\n" + said), answer)
                self.assertEqual([a["model"] for a in asked], models)
        # both refuse: the forecast is lost
        with self.assertLogs("forecast_validation", "WARNING"):
            answer, asked = ask(new, {new: [("no", "refusal")], old: [("no", "refusal")]})
        self.assertIsInstance(answer, fv.NoReply)
        self.assertEqual([a["model"] for a in asked], [new, old])
        # a cutoff isn't a refusal, and no other model has a stand-in
        for model, stop in ((new, "length"), (old, "refusal"), ("openrouter/openai/gpt-6.1-sol", "refusal")):
            with self.subTest(model=model, stop=stop):
                answer, asked = ask(model, {model: [("no", stop)]})
                self.assertIsInstance(answer, fv.NoReply)
                self.assertEqual([a["model"] for a in asked], [model])

    def test_a_model_that_said_nothing_is_told_from_one_that_was_misread(self):
        async def ask(reply):
            return await fv.invoke(SimpleNamespace(invoke=AsyncMock(return_value=reply)), "prompt")

        for blank in ("", " \n", None):
            with self.subTest(blank=blank), self.assertRaises(fv.NoReply):
                asyncio.run(ask(blank))
        unread = asyncio.run(ask("Somewhere around a third."))
        with self.assertRaises(ValueError) as caught:
            fv.binary_probability(unread)
        self.assertNotIsInstance(caught.exception, fv.NoReply)


class AnswerTests(unittest.TestCase):
    def test_binary_reads_only_final_answer_and_keeps_clamp(self):
        for line, value in [
            ("**Probability:** **12.5%**", 0.125), ("P(Yes) = .31", 0.31),
            ("Probability: 0%", 0.01), ('"Probability: 100%"', 0.99),
        ]:
            with self.subTest(line=line):
                self.assertEqual(fv.binary_probability("Base rate 20%.\n" + line), value)
        variant = "Outside view 20%.\nFinal answer: 70%"
        self.assertIsNone(fv.binary_probability(variant))
        self.assertEqual(fv.binary_block(variant), "Final answer: 70%")
        self.assertEqual(fv.checked_binary(variant, 0.7), 0.7)
        for invalid in [0.2, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                fv.checked_binary(variant, invalid)

    def test_incomplete_or_contradictory_binary_never_goes_to_parser(self):
        for text in [
            "", "The base rate was 20%", "Probability: 15%\nBut", "Probability:",
            "Probability: 103%", "Final answer: 105%", "Probability: -10%",
            "Probability: 15%\nFinal answer: 30%", "Probability: NaN", "Probability: 1",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                fv.binary_probability(text)

    def test_binary_answer_stated_twice(self):
        # the same number each time is one answer: the reply that failed on 2026-12-15
        for text, value in [
            ("Probability: 12%\n\nProbability: 12%", 0.12),
            ("(h) **Probability: 12%**\nChecked both ways.\nProbability: 12.0%", 0.12),
            ("Probability: 0.4\nMore.\nP(Yes) = 40%", 0.4),
            ("My final forecast is 7%\nProbability: 7%\nProbability: 7%", 0.07),
            ("Probability: 0.5%\nProbability: 0.5%", 0.01),
        ]:
            with self.subTest(text=text):
                self.assertEqual(fv.binary_probability(text), value)
        variant = "Probability: 70%\nFinal answer: 70%"
        self.assertIsNone(fv.binary_probability(variant))
        self.assertEqual(fv.binary_block(variant), "Final answer: 70%")
        self.assertEqual(fv.checked_binary(variant, 0.7), 0.7)
        # two numbers are still no answer, however close, and so are an unclear repeat and a
        # reply that goes on after its answer
        for text in [
            "Probability: 12%\nProbability: 13%", "Probability: 0.2%\nProbability: 0.4%",
            "Probability: 12%\nProbability: 15%\nProbability: 12%", "Probability: 1\nProbability: 1",
            "Probability: 1\nProbability: 1%", "Probability: 120%\nProbability: 12%",
            "Probability: 12%\nProbability: 12%\nThat is my answer.", "Probability: 12%\nProbability:",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                fv.binary_probability(text)
        with self.assertRaisesRegex(ValueError, "isn't the last line"):
            fv.binary_probability("Probability: 12%\nThat is my answer.")

    def test_named_options_order_labels_markdown_and_floor(self):
        names = ["Red", "> 5", "Other"]
        for text in [
            "Rationale mentions 10%.\n- **> 5:** **30%**\n- Red: 70%\n- Other: 0%",
            "Base rate: 10%\n\nOption_A: 0.7\nOption_B: 0.3\nOption_C: 0",
            "1. Red: 70\n2. > 5: 30\n3. Other: 0",
        ]:
            with self.subTest(text=text):
                result = fv.options(text, names).to_dict()
                self.assertEqual(list(result), names)
                self.assertAlmostEqual(result["Red"], 0.7 * 0.99)
                self.assertAlmostEqual(result["Other"], 0.01)
        marked = fv.options("A: 99.8%\nB: 0.2%", ["A", "B"])
        self.assertAlmostEqual(marked.to_dict()["B"], 0.01)
        literal = fv.options("Option_A: 40%\nRed: 60%", ["Red", "Option_A"])
        self.assertAlmostEqual(literal.to_dict()["Option_A"], 0.4)

    def test_invalid_option_output_never_goes_to_parser(self):
        for text in [
            "A: 100%", "A: 20%\nB:", "A: 10%\nA: 50%\nB: 50%",
            "A: 20%\nB: 80%\nUnknown: 1%", "A: 80%\nB: 0.2",
            "A: .2\nB: 99", "A: 30%\nB: 30%", "A: -20%\nB: 100%",
            "A: 10%\nB: NaN", "A: 0.5\nB: 0.5\nunfinished",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                fv.options(text, ["A", "B"])

    def test_table_parser_must_agree_and_return_valid_options(self):
        names = ["A", "B"]
        table = "| A | 40% |\n| B | 60% |"
        text = "Earlier guess 70%.\n\n" + table
        self.assertIsNone(fv.options(text, names))
        self.assertEqual(fv.option_block(text, names), table)

        def check(*items):
            parsed = [guards.OptionGuess(option_name=name, probability=p) for name, p in items]
            return fv.checked_options(text, names, parsed)

        self.assertEqual(check(("B", .6), ("A", .4)).to_dict(), {"A": .4, "B": .6})
        for parsed in [
            [("A", .6), ("B", .4)], [("A", .4), ("B", .6), ("a", .4)],
            [("A", .4), ("B", .6), ("Unknown", 0)], [("A", -.4), ("B", 1)],
            [("A", float("nan")), ("B", 1)], [("A", float("inf")), ("B", 1)],
        ]:
            with self.subTest(parsed=parsed), self.assertRaises(ValueError):
                check(*parsed)

    def test_numeric_rejects_broken_rows_and_misread_thousands(self):
        with self.assertRaises(ValueError):
            fv.percentile_block("P10: 50\nP20 - 60\nP40: 70\nP60: 80")
        with self.assertRaises(ValueError):
            fv.check_percentiles("P10: 1,000\nP90: 2,000", [
                Percentile(percentile=.1, value=1), Percentile(percentile=.9, value=2)
            ])

    def test_numeric_allows_completed_short_curves_ties_and_unit_conversion(self):
        text = "Reference value 100.\n- **P10:** -1\n- P40: -1\n- P80: $2,000,000"
        self.assertEqual(fv.percentile_block(text), "Percentile 10: -1\nPercentile 40: -1\nPercentile 80: $2,000,000")
        parsed = [Percentile(percentile=p, value=x) for p, x in [(.1, -1), (.4, -1), (.8, 2)]]
        fv.check_percentiles(text, parsed)
        for bad in (parsed[:-1], parsed[::-1], parsed + [parsed[-1]]):
            with self.assertRaises(ValueError):
                fv.check_percentiles(text, bad)
        for bad in (float("inf"), float("nan"), -2):
            with self.assertRaises(ValueError):
                fv.check_percentiles(text, parsed[:-1] + [Percentile(percentile=.8, value=bad)])
        with self.assertRaisesRegex(ValueError, "changed a stated value"):
            fv.check_percentiles(text, [Percentile(percentile=.1, value=-3)] + parsed[1:])

    def test_partial_or_invalid_percentile_line_rejected(self):
        for suffix in ("P80:", "P90: 2027-", "P90: 1e-", "P90: NaN", "P40: 2", "P20: 3", "P90"):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                fv.percentile_block("P10: 1\nP40: 2\n" + suffix)

    def test_dates_must_match_the_answer_and_naive_dates_mean_utc(self):
        text = "Percentile 10: 2027-01-15 (oldest date)\nPercentile 90: 2027-02-01T00:00:00Z"
        low = DatePercentile(percentile=.1, value=datetime(2027, 1, 15))
        high = DatePercentile(percentile=.9, value="2027-01-31T19:00:00-05:00")
        fv.check_percentiles(text, [low, high])
        self.assertEqual(low.value.tzinfo, timezone.utc)
        with self.assertRaisesRegex(ValueError, "changed a stated date"):
            fv.check_percentiles(text.replace("01-15", "01-14"), [low, high])
        with self.assertRaises(ValueError):
            fv.check_percentiles(text.replace("01-15", "02-30"), [low, high])


if __name__ == "__main__":
    unittest.main()
