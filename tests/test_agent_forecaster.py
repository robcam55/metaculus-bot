"""The second forecaster (agent_forecaster.py): its conversation with a stand-in for Anthropic's
API, how it reads an answer, the even blend, and the choice of mode."""

import asyncio
import json
import math
import os
import random
import sys
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from forecasting_tools import BinaryQuestion, DateQuestion, MultipleChoiceQuestion, NumericQuestion, Percentile
from forecasting_tools.data_models.questions import DiscreteQuestion

import agent_forecaster as af
import forecast_guards as guards
import setups
import spend
from fake_anthropic import USAGE, FakeAnthropic, code, error, fetch, link, reply, search, text, thinking

guards.install()
OPUS = "anthropic/claude-opus-5-5"


def binary(**more):
    return BinaryQuestion(
        question_text="Will it exceed 40?", page_url="https://www.metaculus.com/questions/77/",
        resolution_criteria="Per https://source.example/table.", **more,
    )


def numeric(low=0.0, high=100.0, open_low=True, open_high=True, steps=None, **more):
    kind = DiscreteQuestion if steps else NumericQuestion
    return kind(
        question_text="How many?", lower_bound=low, upper_bound=high, open_lower_bound=open_low,
        open_upper_bound=open_high, **{"zero_point": None, **more}, **({"cdf_size": steps + 1} if steps else {}),
    )


def answer(values, below=None, above=None, levels=af.LEVELS):
    lines = ["The table shows 41.2 on December 16.", ""]
    if below is not None:
        lines.append(f"Chance below range: {below}%")
    if above is not None:
        lines.append(f"Chance above range: {above}%")
    return "\n".join(lines + [f"Percentile {level}: {value}" for level, value in zip(levels, values)])


def heights(distribution):
    return np.array([p.percentile for p in distribution.get_cdf()])


class Conversation(unittest.TestCase):
    """Whole runs through the real library, streaming from a server on this machine."""

    def setUp(self):
        self.enterContext(mock.patch.object(af, "RETRY_WAIT_S", 0.01))
        # The prices the cost checks are worked out with, whatever list litellm has
        self.enterContext(mock.patch.object(spend, "_anthropic_tokens", lambda *a: 0.0))

    def go(self, *script, question=None, limit=20.0, cancel_after=None, **agent):
        fake = FakeAnthropic(*script)
        self.addCleanup(fake.close)
        question = question or binary()
        forecaster = af.Agent(client=fake.client, **agent)
        forecaster.time_limit = limit

        async def main():
            run = forecaster.start(question, af.brief(question, "Today is 2026-12-17."))
            await run.over(cancel_after)
            return run

        with spend.collecting() as ledger, spend.tagged(question=question.page_url):
            run = asyncio.run(main())
        return run, fake, ledger

    def test_a_whole_conversation(self):
        first = [thinking(), *search(1), *fetch(1), thinking("SIG2==")]
        second = [*code(1), thinking("SIG3=="), link(1)]
        third = [*fetch(2, "https://source.example/data?from=2020"), text("The table says 41.2.\n\n"), text("Probability: 63%")]
        with self.assertLogs(level="INFO") as logs:
            run, fake, ledger = self.go(
                reply(*first, stop="pause_turn", container="container_1"),
                reply(*second, stop="tool_use", container="container_1"),
                reply(*third),
            )
        self.assertEqual((run.status, run.value, run.text), ("answered", 0.63, "The table says 41.2.\n\nProbability: 63%"))
        self.assertEqual((run.requests, run.resumes, run.searches, run.pages, run.links, run.code_runs), (3, 1, 1, 2, 1, 1))
        one, two, three = fake.requests
        for body in fake.requests:  # what must not change between requests, for the cache and the thinking checks
            self.assertEqual({k: v for k, v in body.items() if k not in ("messages", "container")},
                             {k: v for k, v in one.items() if k != "messages"})
        self.assertEqual((one["system"], one["tools"]), (af.instructions(False), af.tools(False)))
        self.assertEqual(one["model"], "claude-opus-5-5")
        self.assertEqual(one["output_config"], {"effort": "high"})
        self.assertNotIn("thinking", one)
        self.assertNotIn("tool_choice", one)
        self.assertNotIn("container", one)
        self.assertEqual([two["container"], three["container"]], ["container_1"] * 2)
        # A pause gets its own reply back and nothing else; a tool call gets only its results
        self.assertEqual(two["messages"], [*one["messages"], {"role": "assistant", "content": first}])
        results = [{
            "type": "tool_result", "tool_use_id": "toolu_open_link_1",
            "content": "web_fetch can open this address now: https://source.example/data?from=2020",
        }]
        self.assertEqual(three["messages"][2:], [{"role": "assistant", "content": second}, {"role": "user", "content": results}])
        self.assertEqual(three["messages"][:2], two["messages"])
        # 3 requests: 100 plain, 2,000 written, 10,000 read and 500 out each, and a search each
        cost = 3 * (100 * 4e-6 + 2000 * 5e-6 + 10000 * 0.2e-6 + 500 * 20e-6 + 0.01)
        self.assertAlmostEqual(run.cost, cost)
        self.assertAlmostEqual(ledger.total(), cost)
        self.assertEqual({(c.part, c.question, c.model) for c in ledger.calls}, {("agent", binary().page_url, OPUS)})
        self.assertEqual(ledger.calls[0].prompt_tokens, 12100)
        self.assertIn("Second forecaster", "\n".join(spend.breakdown("X", ledger)))
        # The log is public: what it looked up, never what it read
        logged = "\n".join(logs.output)
        for expected in ("search 'latest figure': 1 results", "open https://source.example/table:", "exit 0", "Probability: 63%"):
            self.assertIn(expected, logged)
        for secret in ("SECRET", "SIG", "test-key"):
            self.assertNotIn(secret, logged)

    def test_what_it_may_open(self):
        listed = {tool["name"]: tool for tool in af.tools(False)}
        for name in ("web_search", "web_fetch"):
            self.assertEqual(listed[name]["blocked_domains"], ["metaculus.com", "hugo0.com", "forecast.agenticlearning.ai"])
            self.assertEqual(listed[name]["allowed_callers"], ["direct"])
        self.assertIs(listed["web_fetch"]["use_cache"], False)
        self.assertEqual({t["name"]: t for t in af.tools(True)}["web_fetch"]["allowed_callers"], ["direct", "code_execution_20260120"])
        for address in (
            "https://www.metaculus.com/questions/1/", "http://metaculus.com", "https://METACULUS.com./x", "ftp://a.example/x",
            "javascript:alert(1)", "https://user:pass@a.example/", "https://a.example/a b", "https://localhost/x", "a.example/x",
            "https://a.example/" + "x" * 250, "", None, {"a": 1}, "https://hugo0.com/oracle", "https://www.hugo0.com/",
            "https://forecast.agenticlearning.ai/metaculus",
            # an archive's or a mirror's copy
            "https://web.archive.org/web/2026/https://www.metaculus.com/questions/1/", "https://r.example/https://hugo0.com/oracle",
            "https://a.example/get?u=https%3A%2F%2Fmetaculus.com%2Fquestions%2F1",
        ):
            with self.assertRaises(ValueError, msg=str(address)):
                af.openable(address)
        self.assertEqual(af.openable(" https://notmetaculus.com/a?b=1&c=%20#d "), "https://notmetaculus.com/a?b=1&c=%20#d")

    def test_link_tool_replies(self):
        calls = [link(n, f"https://a.example/{n}") for n in range(af.MAX_LINKS + 1)]
        run, fake, _ = self.go(
            reply(*fetch(1), link(90, "https://metaculus.com/x"), link(91, name="no_such_tool"), *calls, stop="tool_use"),
            reply(text("Probability: 20%")),
        )
        sent = fake.requests[1]["messages"][-1]["content"]
        self.assertEqual([r["type"] for r in sent], ["tool_result"] * (af.MAX_LINKS + 3))
        self.assertEqual([bool(r.get("is_error")) for r in sent], [True, True] + [False] * af.MAX_LINKS + [True])
        self.assertIn("off limits", sent[0]["content"])
        self.assertEqual((run.value, run.links), (0.2, af.MAX_LINKS))

    def test_reminders(self):
        page = fetch(1)
        # Unreadable once: told what's wrong, then read
        run, fake, _ = self.go(reply(*page, text("About 60%, I think.")), reply(text("Probability: 60%")))
        self.assertEqual((run.value, run.reminders), (0.6, ["unreadable"]))
        self.assertIn("can't be read", fake.requests[1]["messages"][-1]["content"])
        # Unreadable twice: no forecast, and the log and the run keep what it wrote
        with self.assertLogs(level="WARNING") as logs:
            run, fake, _ = self.go(reply(*page, text("No idea.")), reply(text("Still none.")))
        self.assertEqual((run.value, run.status, len(fake.requests)), (None, "unreadable answer", 2))
        self.assertEqual(run.text, "No idea.\n\nAfter a reminder:\n\nStill none.")
        self.assertIn("It wrote:\nNo idea.", "\n".join(logs.output))
        # No page opened: asked once to open one, and the later answer counts
        run, fake, _ = self.go(reply(*search(1), text("Probability: 60%")), reply(*page, text("Probability: 70%")))
        self.assertEqual((run.value, run.reminders), (0.7, ["no page"]))
        # A short second answer doesn't cost the report before it
        self.assertEqual(run.text, "Probability: 60%\n\nAfter a reminder:\n\nProbability: 70%")
        self.assertNotIn("Please continue", str(fake.requests))
        # ... once only, and if what comes then can't be read the first answer stands
        run, fake, _ = self.go(reply(*fetch(1, error="url_not_accessible"), text("Probability: 60%")), reply(text("Nothing opens.")))
        self.assertEqual((run.value, run.status, len(fake.requests), run.pages_failed), (0.6, "answered", 2, ["url_not_accessible"]))
        # ... or if the reminder's request fails
        run, _, _ = self.go(reply(text("Probability: 60%")), error(400, "invalid_request_error", "no"))
        self.assertEqual((run.value, run.status), (0.6, "answered, then BadRequestError (invalid_request_error)"))

    def test_a_changed_mind(self):
        """The answer after the page was opened counts. Written so that it can't be read, it is
        asked for again: the one before the page may be the opposite."""
        first, page = reply(*search(1), text("Probability: 8%")), fetch(1)
        for changed in ("Probability: ~97%", "Final probability: 97%", "Probability: 97%\nThis replaces my 8%."):
            run, fake, _ = self.go(first, reply(*page, text(changed)), reply(text("Probability: 97%")))
            self.assertEqual((run.value, run.reminders, run.status), (0.97, ["no page", "unreadable"], "answered"), changed)
        # However it goes on, the first one isn't posted under a report that says something else
        changed, dear = reply(*page, text("Probability: ~97%")), {"output_tokens": 160_000}
        run, fake, _ = self.go(first, changed, reply(text("Around 97%.")))
        self.assertEqual((run.value, run.status, len(fake.requests)), (None, "unreadable answer", 3))
        run, fake, _ = self.go(reply(*search(1), text("?")), first, changed)
        self.assertEqual((run.value, run.status, run.reminders), (None, "unreadable answer", ["unreadable", "no page"]))
        run, fake, _ = self.go(first, changed, reply(stop="refusal"))
        self.assertEqual((run.value, run.status), (None, "reply ended early (refusal)"))
        run, fake, _ = self.go(first, reply(*page, text("Probability: ~97%"), usage=dear), reply(text("Probability: 97%")))
        self.assertEqual((run.value, run.status), (0.97, "answered"))  # in its one last request
        # Words without a number take nothing back
        run, fake, _ = self.go(first, reply(*page, text("The page adds nothing.")))
        self.assertEqual((run.value, run.status, len(fake.requests)), (0.08, "answered", 2))

    def test_text_around_a_thought(self):
        """Two paragraphs with a thought between them don't run into one line."""
        run, fake, _ = self.go(reply(*fetch(1), text("The table opened."), thinking(), text("Probability: 35%")))
        self.assertEqual((run.value, run.text, len(fake.requests)), (0.35, "The table opened.\n\nProbability: 35%", 1))

    def test_blank_text(self):
        """It isn't sent back, and a reply with nothing else is an empty one."""
        run, fake, _ = self.go(
            reply(text("\n\n"), *fetch(1), text(" "), link(1), stop="tool_use"), reply(text("\n")), reply(text("Probability: 35%"))
        )
        self.assertEqual((run.value, run.reminders), (0.35, ["empty"]))
        sent = fake.requests[-1]["messages"]
        self.assertEqual([m["role"] for m in sent], ["user", "assistant", "user", "user"])
        self.assertEqual([b["type"] for b in sent[1]["content"]], ["server_tool_use", "web_fetch_tool_result", "tool_use"])

    def test_a_reply_that_ends_in_a_thought(self):
        """Anthropic can refuse one that is sent back. What it found goes back without the thought."""
        run, fake, _ = self.go(reply(*fetch(1), thinking()), reply(text("Probability: 35%")))
        self.assertEqual((run.value, run.reminders), (0.35, ["unreadable"]))
        self.assertEqual(
            [b["type"] for b in fake.requests[1]["messages"][1]["content"]], ["server_tool_use", "web_fetch_tool_result"]
        )
        # With nothing but a thought, it is an empty one
        run, fake, _ = self.go(reply(thinking()), reply(*fetch(1), text("Probability: 35%")))
        self.assertEqual((run.value, run.reminders), (0.35, ["empty"]))
        self.assertEqual([m["role"] for m in fake.requests[1]["messages"]], ["user", "user"])
        # A pause goes back as it came
        run, fake, _ = self.go(reply(*fetch(1), thinking(), stop="pause_turn"), reply(text("Probability: 35%")))
        self.assertEqual((run.value, fake.requests[1]["messages"][1]["content"][-1]["type"]), (0.35, "thinking"))

    def test_an_answer_in_pieces(self):
        """Cited text comes in pieces, and a blank one can be all that parts two lines."""
        pieces = [text("The table says "), text("41.2 on December 16."), text("\n\n"), text("Probability: 63%")]
        run, fake, _ = self.go(reply(*fetch(1), thinking(), *pieces))
        self.assertEqual((run.value, len(fake.requests)), (0.63, 1))
        self.assertEqual(run.text, "The table says 41.2 on December 16.\n\nProbability: 63%")

    def test_replies_that_end_early(self):
        for stop in ("max_tokens", "refusal", "model_context_window_exceeded", "stop_sequence", "something_new"):
            run, fake, _ = self.go(reply(*fetch(1), text("Probability: 60%"), stop=stop))
            self.assertEqual((run.value, run.status, len(fake.requests)), (None, f"reply ended early ({stop})", 1))
        # An empty reply can follow a tool's results. It is asked to go on, once
        run, fake, _ = self.go(reply(), reply(*fetch(1), text("Probability: 60%")))
        self.assertEqual((run.value, run.reminders), (0.6, ["empty"]))
        self.assertEqual(fake.requests[1]["messages"][-1], {"role": "user", "content": "Please continue."})
        run, fake, _ = self.go(reply(), reply(), reply(text("Probability: 60%")))
        self.assertEqual((run.status, len(fake.requests)), ("empty reply", 2))
        run, fake, _ = self.go(*[reply(*fetch(n), stop="pause_turn") for n in range(9)])
        self.assertEqual((run.status, len(fake.requests)), ("too many pauses", af.MAX_RESUMES + 1))
        run, fake, _ = self.go(*[reply(*fetch(n), link(n), stop="tool_use") for n in range(30)])
        self.assertEqual((run.status, len(fake.requests)), (f"all {af.MAX_REQUESTS} requests used", af.MAX_REQUESTS))

    def test_the_cost_limit(self):
        dear = {"output_tokens": 160_000}
        asking = reply(*fetch(1), link(1), stop="tool_use", usage=dear)
        # What it found is paid for: one last request to write the answer in, and only one
        run, fake, _ = self.go(asking, reply(text("Probability: 60%")))
        self.assertEqual((run.status, run.value, len(fake.requests)), ("answered", 0.6, 2))
        (told,) = fake.requests[1]["messages"][-1]["content"]
        self.assertIn("Write your final answer now", told["content"])
        run, fake, _ = self.go(asking, asking, reply(text("Probability: 60%")))
        self.assertEqual((run.status, run.value, len(fake.requests)), ("cost limit", None, 2))
        run, fake, _ = self.go(reply(*fetch(1), text("~60%"), usage=dear), reply(text("Probability: 60%")))
        self.assertEqual((run.status, run.value, run.reminders), ("answered", 0.6, ["unreadable"]))
        # An answer it has needs no more, and a request that fails past the limit isn't paid for twice
        run, fake, _ = self.go(reply(text("Probability: 60%"), usage=dear))
        self.assertEqual((run.status, run.value, len(fake.requests)), ("answered, then cost limit", 0.6, 1))
        run, fake, _ = self.go(reply(text("x"), text("y"), fail=1, usage={"cache_creation_input_tokens": 700_000}))
        self.assertEqual((run.status, len(fake.requests)), ("cost limit", 1))

    def test_a_failure_is_tried_once_more(self):
        good = reply(*fetch(1), text("Probability: 60%"))
        for bad in (
            reply(*search(1), text("x"), fail=2), reply(fail=-1), error(529, "overloaded_error", "Overloaded"), error(500, "api_error", "x"),
            reply(*search(1), text("x"), close=2), reply(text("x"), close=0), reply(close=-1),
            reply(*search(1), text("x"), fail=2, kind="rate_limit_error"),
        ):
            run, fake, ledger = self.go(bad, good)
            self.assertEqual((run.value, len(fake.requests)), (0.6, 2), bad)
            self.assertEqual(fake.requests[0], fake.requests[1])
            self.assertEqual((run.searches, run.pages), (0, 1))  # a lost reply's finds are lost
            run, fake, _ = self.go(bad, bad, good)
            self.assertEqual((run.value, len(fake.requests)), (None, 2), bad)
            run, fake, _ = self.go(bad, reply(*fetch(2), link(1), stop="tool_use"), bad, good)  # once a request
            self.assertEqual((run.value, len(fake.requests)), (0.6, 4), bad)
        for final in (error(400, "invalid_request_error", "bad"), error(401, "authentication_error", "x"), error(429, "rate_limit_error", "x")):
            run, fake, ledger = self.go(final, good)
            self.assertEqual((run.value, len(fake.requests)), (None, 1), final)
            self.assertEqual(sum(ledger.raised.values()), 1)
            self.assertEqual((run.cost, run.cost_is_rough), (0, False))  # a refusal is free
        # Why a request was refused is in the log, but only for a 400, which can't name the account
        with self.assertLogs(level="WARNING") as logs:
            self.go(error(400, "invalid_request_error", "web fetch is not enabled"))
            self.go(error(401, "authentication_error", "key of Some Organization"))
        self.assertRegex("\n".join(logs.output), "refused: .*web fetch is not enabled")
        self.assertNotIn("Some Organization", "\n".join(logs.output))

    def test_what_a_cut_off_reply_cost(self):
        good = reply(*fetch(1), text("Probability: 60%"))
        for how in ("fail", "close"):
            run, _, ledger = self.go(reply(*search(1), text("x" * 4000), text("y"), **{how: 3}), good)
            self.assertTrue(run.cost_is_rough)
            self.assertEqual(len(ledger.calls), 2)
            self.assertIn("cut off by", ledger.calls[0].stop)
            # What its first event counted, the search and its fee, and the rest by its size
            counted = 100 * 4e-6 + 2000 * 5e-6 + 10000 * 0.2e-6 + 1 * 20e-6
            self.assertAlmostEqual(ledger.calls[0].cost, counted + 0.01 + (af.SEARCH_TOKENS + 1000) * 5e-6, delta=0.001)
        # What its code opened isn't billed, only what that code printed
        costs = []
        for by_code in (True, False):
            pages = [block for n in range(40) for block in fetch(n, "https://source.example/" + "x" * 200, by_code=by_code)]
            _, _, ledger = self.go(reply(*pages, text("y"), fail=len(pages)), good)
            costs.append(ledger.calls[0].cost)
        self.assertAlmostEqual(costs[0], counted, delta=0.001)
        self.assertGreater(costs[1], costs[0] + 0.02)
        # Nothing had arrived: what it cost isn't known, and the run page says about
        run, _, _ = self.go(reply(close=-1), good)
        self.assertTrue(run.cost_is_rough)

    def test_an_expired_sandbox(self):
        run, fake, _ = self.go(
            reply(*fetch(1), *code(1), link(1), stop="tool_use", container="container_1"),
            error(400, "invalid_request_error", "Container container_1 has expired."),
            reply(text("Probability: 60%")),
        )
        self.assertEqual(run.value, 0.6)
        self.assertEqual([r.get("container") for r in fake.requests], [None, "container_1", None])

    def test_the_time_limit(self):
        started = time.monotonic()
        run, fake, ledger = self.go(reply(*search(1), *fetch(1), text("Probability: 60%"), stall=(4, 30)), limit=0.6)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual((run.value, run.status), (None, "time limit"))
        self.assertTrue(run.cost_is_rough)
        self.assertGreater(run.cost, 0)
        self.assertAlmostEqual(ledger.total(), run.cost)
        for _ in range(40):  # the connection is closed, not left running
            if fake.dropped:
                break
            time.sleep(0.05)
        self.assertEqual(fake.dropped, 1)
        # An answer it already had is kept
        run, _, _ = self.go(reply(text("Probability: 60%")), reply(text("x"), stall=(0, 30)), limit=0.8)
        self.assertEqual((run.value, run.status), (0.6, "answered, then time limit"))

    def test_cancelled_with_its_question(self):
        started = time.monotonic()
        with self.assertLogs(level="INFO") as logs:
            run, fake, ledger = self.go(reply(*search(1), text("x"), stall=(2, 30)), cancel_after=0.6)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual((run.value, run.status, run.requests), (None, "cancelled", 1))
        self.assertGreater(ledger.total(), 0)

    def test_a_lost_cancel(self):
        """While a connection is being opened, the network library turns a cancel into a connection
        error, which is then tried again. The run still ends."""
        lost = [0]

        async def stubborn(*args):
            while True:
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    lost[0] += 1
                    if lost[0] == 3:
                        raise

        for how, status in ((dict(limit=0.2), "time limit"), (dict(cancel_after=0.2), "cancelled")):
            lost[0], started = 0, time.monotonic()
            with mock.patch.object(af.Agent, "_converse", stubborn), mock.patch.object(af, "CANCEL_AGAIN_S", 0.05):
                run, _, _ = self.go(reply(), **how)
            self.assertEqual((run.status, lost[0]), (status, 3))
            self.assertLess(time.monotonic() - started, 5)

    def test_the_run_limits(self):
        question = binary()
        self.enterContext(mock.patch.object(af, "AT_ONCE", 3))
        fake = FakeAnthropic(lambda body: reply(*fetch(1), text("Probability: 60%"), stall=(2, 0.3)))
        self.addCleanup(fake.close)
        busy, most = [0], [0]
        agent = af.Agent(client=fake.client)
        real = agent._converse

        async def counted(*args):
            busy[0] += 1
            most[0] = max(most[0], busy[0])
            await real(*args)
            busy[0] -= 1

        agent._converse = counted

        async def main():
            started = [agent.start(question, "told") for _ in range(8)]
            for run in started:
                await run.over()
            return started

        self.assertEqual([run.value for run in asyncio.run(main())], [0.6] * 8)
        self.assertEqual(most[0], 3)
        with mock.patch.object(af, "STARTED", time.monotonic() - af.LAST_START_S - 1):
            run, fake, _ = self.go(reply(text("Probability: 60%")))
        self.assertEqual((run.status, run.requests, fake.requests), ("not started: too late in the run", 0, []))

    def test_a_question_that_keeps_failing(self):
        """Paid for twice at most. The page still shows it."""
        question = binary(id_of_question=5)
        for before, status, asked in ((1, "answered", 1), (2, "not started: the question has failed 2 times after its work", 0)):
            runs = []
            run, fake, _ = self.go(
                reply(*fetch(1), text("Probability: 60%")), question=question, tried=Counter({5: before, 6: 9}), runs=runs
            )
            self.assertEqual((run.status, len(fake.requests), runs), (status, asked, [run]))

    def test_a_dead_connection_leaves_time_for_another(self):
        with mock.patch.dict(os.environ, ANTHROPIC_API_KEY="k"):
            client = af.Agent()._make_client()
        self.assertEqual((client.max_retries, client.timeout.read), (af.MAX_RETRIES, af.TIME_LIMIT_S / 2))

    def test_no_library_or_key(self):
        agent = af.Agent()

        async def main():
            run = agent.start(binary(), "told")
            await run.over()
            return run

        with mock.patch.dict(os.environ):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            run = asyncio.run(main())
        self.assertEqual((run.value, run.status), (None, "KeyError"))
        with mock.patch.dict(sys.modules, {"anthropic": None}), mock.patch.dict(os.environ, ANTHROPIC_API_KEY="k"):
            run = asyncio.run(main())
        self.assertEqual((run.value, run.status), (None, "ModuleNotFoundError"))

    def test_the_trace_is_for_the_test_bot(self):
        with mock.patch.dict(os.environ, {spend.TRACE_VARIABLE: "true"}), self.assertLogs(level="INFO") as logs:
            self.go(reply(*fetch(1), *code(1), text("Probability: 60%")))
        traced = next(line for line in logs.output if "Agent trace: " in line)
        shape = json.loads(traced.split("Agent trace: ", 1)[1])
        self.assertEqual([b["type"] for b in shape["blocks"]], [
            "server_tool_use", "web_fetch_tool_result", "server_tool_use", "bash_code_execution_tool_result", "text"])
        self.assertNotIn("SECRET-PAGE-TEXT", traced)


class Brief(unittest.TestCase):
    def test_what_it_is_told(self):
        question = binary(background_info="Since 2020.", fine_print="Rounded down.")
        told = af.brief(question, "Today is 2026-12-17 (14:00 UTC).", "**Headline** one")
        for expected in ("Today is 2026-12-17", "Will it exceed 40?", "https://source.example/table", "Since 2020.",
                         "Rounded down.", "unchecked leads", "**Headline** one", "\nProbability: ZZ%"):
            self.assertIn(expected, told)
        self.assertNotIn("metaculus.com/questions", told)
        self.assertNotIn("News items", af.brief(question, "Today."))

    def test_a_number_question(self):
        told = af.brief(numeric(open_low=False, unit_of_measure="$B"), "Today.")
        self.assertIn("runs from 0 to 100. The answer cannot land below 0. The answer can land above 100.", told)
        self.assertNotIn("Chance below range", told)
        self.assertIn("Chance above range: Y%\nPercentile 5: XX", told)
        self.assertIn("plain numbers in $B:", told)
        self.assertIn("every outcome, including those outside the range", told)
        self.assertNotIn("outside the range", af.brief(numeric(open_low=False, open_high=False), "Today."))
        self.assertIn("runs from 0.1 to 2.55.", af.brief(numeric(0.1, 2.5500000000000003), "Today."))
        told = af.brief(numeric(-0.5, 9.5, False, True, steps=10), "Today.")
        self.assertIn("Only whole steps count: 0 to 9 in steps of 1.", told)

    def test_options(self):
        told = af.brief(MultipleChoiceQuestion(question_text="Which?", options=["A: one", "B"]), "Today.")
        self.assertIn("- A: one\n- B", told)

    def test_the_instructions_match_the_tools(self):
        alone, both = (af.Agent(pages).instructions for pages in (False, True))
        self.assertIn("a Python sandbox without internet access, and a tool", alone)
        self.assertIn("- The sandbox can't reach the internet.", alone)
        self.assertIn("a Python sandbox whose code can open pages too, and a tool", both)
        self.assertIn("- Code in the sandbox can open pages itself with web_fetch", both)
        self.assertNotIn("can't reach the internet", both)
        for told in (alone, both):
            self.assertNotRegex(told, r"<the \w+>")
            self.assertIn(f"at most {af.MAX_SEARCHES} searches and {af.MAX_PAGES} pages", told)
            self.assertIn("made on Metaculus or by another forecasting bot", told)
            self.assertIn("except Wikipedia's: those are copies", told)

    def test_which_questions(self):
        self.assertTrue(af.asks(binary()))
        self.assertTrue(af.asks(numeric(steps=10)))
        self.assertFalse(af.asks(binary(conditional_type="yes")))
        from datetime import datetime

        self.assertFalse(af.asks(DateQuestion(
            question_text="When?", lower_bound=datetime(2026, 1, 1), upper_bound=datetime(2027, 1, 1),
            open_lower_bound=True, open_upper_bound=True,
        )))


RISING = (20, 24, 30, 34, 38, 41, 44, 48, 53, 60, 66)


class Prices(unittest.TestCase):
    def test_cached_tokens_when_litellm_has_no_price_for_them(self):
        import litellm

        prices = {"input_cost_per_token": 4e-6, "output_cost_per_token": 20e-6}
        with mock.patch.dict(litellm.model_cost, {"claude-opus-5-5": prices, "claude-sonnet-5": prices}):
            for model, cost in (("claude-opus-5-5", 0.20), ("claude-sonnet-5", 0.40)):
                self.assertAlmostEqual(spend._anthropic_tokens(f"anthropic/{model}", 10**6, 0, 10**6, 0), cost)


class Reading(unittest.TestCase):
    def test_yes_no_and_options(self):
        self.assertEqual(af.read("So.\n\n**Probability: 7.5%**", binary()), 0.075)
        self.assertEqual(af.read("Probability: 0%", binary()), 0.01)  # the panel's own limits
        question = MultipleChoiceQuestion(question_text="Which?", options=["Red", "Blue", "None"])
        self.assertEqual(af.read("Report.\n\nRed: 60%\nBlue: 39.5%\nNone: 0.5%", question).to_dict()["Red"] > 0.59, True)
        self.assertEqual(af.read("Probability: 45", binary()), 0.45)
        self.assertEqual(af.read("Probability: 0.8%", binary()), 0.01)
        # 0.8 can mean 0.8% or 80%
        for wrong in ("", "Likely.", "Probability: 120%", "Probability: 20%\nBut maybe more.", "Probability: 0.8", "Probability: 1", "Probability: 0.8."):
            with self.assertRaises(ValueError, msg=wrong) as caught:
                af.read(wrong, binary())
        self.assertIn('the last line must be "Probability: ZZ%"', str(caught.exception))
        for wrong in ("Red: 60%\nBlue: 40%", "Red: 60%\nBlue: 60%\nNone: 0%", "Red is likely."):
            with self.assertRaises(ValueError, msg=wrong):
                af.read(wrong, question)
        # The reminder names the line that can't be read, not an option that is fine
        with self.assertRaisesRegex(ValueError, r"Only 1 of 3 options .* stopped at 'Blue: <1%'"):
            af.read("Red: 60%\nBlue: <1%\nNone: 39.5%", question)

    def test_a_curve(self):
        question = numeric()
        curve = heights(af.read(answer(RISING, 1, 2), question))
        places = np.linspace(0, 100, 201)
        points = [0, *RISING, 100], [0.01, *(level / 100 for level in af.LEVELS), 0.98]
        # Straight lines through everything stated, then the package's scaling, as the sealed test did
        expected = question_scale(question, np.interp(places, *points))
        np.testing.assert_allclose(curve, expected, atol=2e-9)

    def test_forms_that_read_the_same(self):
        question = numeric(unit_of_measure="million people")
        plain = heights(af.read(answer(RISING, 1, 2), question))
        for text_ in (
            answer([f"{v}.0" for v in RISING], 1, 2),
            answer([f"{v} million people" for v in RISING], 1, 2),
            answer([f"**{v}**" for v in RISING], 1, 2),
            answer(RISING, 1, 2).replace("Percentile ", "- P"),
            answer(RISING, 1, 2).replace("Chance below range", "Chance below the range"),
            answer(RISING, 1, 2).replace("\nPercentile", "\n\nPercentile"),
            "\n".join(["Report.", *[f"Percentile {p}: {v}" for p, v in zip(af.LEVELS, RISING)], "Chance below range: 1%", "Chance above range: 2%"]),
        ):
            np.testing.assert_allclose(heights(af.read(text_, question)), plain, err_msg=text_)
        big = numeric(0, 5e6)
        np.testing.assert_allclose(
            heights(af.read(answer([f"${v * 10000:,}" for v in RISING], 0, 0), big)),
            heights(af.read(answer([v * 10000 for v in RISING], 0, 0), big)),
        )

    def test_unreadable_numbers(self):
        question = numeric(unit_of_measure="million")
        bad = {
            "a scale word": answer([f"{v} billion" for v in RISING], 1, 2),
            "a scale word in brackets": answer([f"{v} (thousand)" for v in RISING], 1, 2),
            "scientific": answer([f"{v}e0" for v in RISING], 1, 2),
            "a range": answer([f"{v}-{v + 1}" for v in RISING], 1, 2),
            "falling": answer(RISING[::-1], 1, 2),
            "missing the top": answer(RISING[:8], 1, 2),
            "missing the bottom": answer(RISING[3:], 1, 2, af.LEVELS[3:]),
            "twice the same level": answer(RISING, 1, 2, (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 90)),
            "text after": answer(RISING, 1, 2) + "\nThat is my forecast.",
            "nothing": "I can't tell.",
            "both outside": answer(RISING, 60, 60),
            "a hundred percent": answer(RISING, 120, 0),
            "nan": answer(["nan"] * 11, 1, 2),
        }
        for name, text_ in bad.items():
            with self.assertRaises(ValueError, msg=name):
                af.read(text_, question)

    def test_a_wrong_unit_is_caught(self):
        question = numeric(0, 100)
        for values, below, above in (
            ([v * 1000 for v in RISING], 1, 2),  # everything above the range, but a 2% chance of it
            ([v / 1000 for v in RISING], 30, 2),  # everything just inside, but a 30% chance below
            ([-v for v in RISING[::-1]], 1, 2),
            ([v + 55 for v in RISING], 1, 2),  # the upper half beyond the range
        ):
            with self.assertRaises(ValueError):
                af.read(answer(values, below, above), question)
        closed = numeric(0, 100, False, False)
        for values in ([v * 1000 for v in RISING], [v - 40 for v in RISING]):
            with self.assertRaises(ValueError):
                af.read(answer(values), closed)

    def test_mass_outside_the_range(self):
        question = numeric(0, 100)
        curve = heights(af.read(answer([v + 70 for v in RISING], 0.1, 80), question))
        self.assertAlmostEqual(1 - curve[-1], 0.8, delta=0.01)
        # Nearly everything above: no percentile is left inside
        curve = heights(af.read(answer([v + 100 for v in RISING], 0.1, 98), question))
        self.assertAlmostEqual(1 - curve[-1], 0.98, delta=0.02)
        for closed_low in (True, False):
            one_sided = numeric(0, 100, not closed_low, True)
            curve = heights(af.read(answer([v + 100 for v in RISING], None if closed_low else 0.1, 98), one_sided))
            self.assertAlmostEqual(1 - curve[-1], 0.98, delta=0.02)
        # Left out, or written so that it can't be read: asked for again, not guessed
        for above in ("~30", "<1", "2–4", "negligible"):
            with self.assertRaisesRegex(ValueError, f"can't be read: 'Chance above range: {above}%'"):
                af.read(answer(RISING, 1, above), question)
        with self.assertRaises(ValueError) as left_out:
            af.read(answer(RISING, 1), question)
        self.assertTrue(str(left_out.exception).endswith('a line "Chance above range: Y%", with one plain percentage'))
        with self.assertRaisesRegex(ValueError, '"Chance below range: Y%"'):
            af.read(answer(RISING), question)
        with self.assertRaisesRegex(ValueError, "\"Chance below range: Y%\".*read: 'Chance below range: ~1%'"):
            af.read(answer(RISING, "~1", 2).replace("Chance above range: 2%\n", ""), question)
        # There is one reminder, so it names every line that is missing, and no other
        with self.assertRaisesRegex(ValueError, '"Chance below range: Y%" and a line "Chance above range: Y%"'):
            af.read(answer(RISING, "~1", "~2"), question)
        with self.assertRaises(ValueError) as one_end:
            words = answer(RISING).replace("Percentile 5:", "Below is my forecast:\nPercentile 5:")
            af.read(words, numeric(open_low=False))
        self.assertIn('"Chance above range: Y%"', str(one_end.exception))
        self.assertNotIn("Chance below range", str(one_end.exception))
        # A value on an open bound is inside the range, at either end
        curve = heights(af.read(answer([0, 0, 0, 1, 2, 3, 5, 8, 12, 20, 30], 1, 0), question))
        self.assertLess(curve[0], 0.02)
        self.assertGreater(curve[1], 0.15)
        mirrored = heights(af.read(answer([70, 80, 88, 92, 95, 97, 98, 99, 100, 100, 100], 0, 1), question))
        np.testing.assert_allclose(1 - mirrored[::-1], curve, atol=1e-4)

    def test_a_very_sure_answer(self):
        """What one step may not hold goes to the steps beside it, not over the whole range."""
        question = numeric(0, 100)
        curve = af.read(answer([round(41.1 + 0.02 * n, 2) for n in range(11)], 0, 0), question)
        steps = np.diff(heights(curve))
        self.assertGreater(steps[81:84].min(), 0.17)  # 40.5 to 42
        self.assertGreater(steps[80:85].sum(), 0.87)
        legal(self, heights(curve), question)
        # Two likely values keep their own weight
        curve = af.read(answer([20] * 7 + [70] * 4, 0, 0), question)
        steps = np.diff(heights(curve))
        self.assertGreater(steps[36:44].sum(), 0.5)
        self.assertGreater(steps[136:144].sum(), 0.25)
        self.assertLess(steps[60:120].max(), 0.01)
        legal(self, heights(curve), question)
        # An answer within the limit is left as it was read
        plain = af.read(answer(RISING, 1, 2), question)
        self.assertEqual(len(plain.declared_percentiles), 13)

    def test_every_shape_of_question(self):
        rng = random.Random(7)
        for _ in range(400):
            steps = rng.choice([None, None, 3, 10, 45, 120])
            low = rng.choice([0, -50, 1000, 0.001])
            high = low + rng.choice([1, 100, 25000, 0.02])
            zero = None
            if steps is None and rng.random() < 0.3 and low > 0:
                zero = low - 0.5 * (high - low)
            open_low, open_high = rng.random() < 0.5, rng.random() < 0.5
            question = numeric(low, high, open_low, open_high, steps, zero_point=zero)
            center, width = low + (high - low) * rng.uniform(-0.1, 1.1), (high - low) * 10 ** rng.uniform(-4, -0.3)
            values = sorted(center + width * rng.gauss(0, 1) for _ in af.LEVELS)
            if not open_low:
                values = [max(v, low) for v in values]
            if not open_high:
                values = [min(v, high) for v in values]
            if zero is not None:
                values = [max(v, zero + 1e-9 * (high - low)) for v in values]
            share = lambda test: sum(map(test, values)) / len(values)
            below = round(100 * share(lambda v: v <= low), 1) if open_low else None
            above = round(100 * share(lambda v: v >= high), 1) if open_high else None
            if (below or 0) + (above or 0) >= 99.5:
                continue
            try:
                forecast = af.read(answer([np.format_float_positional(v, trim="-") for v in values], below, above), question)
            except ValueError as e:
                self.assertRegex(str(e), "chance (below|above) the range|Percentiles at indices|too close", (values, question))
                continue
            legal(self, heights(forecast), question)


def question_scale(question, raw):
    from forecasting_tools import NumericDistribution

    any_ = NumericDistribution.from_question([Percentile(percentile=0.1, value=20), Percentile(percentile=0.9, value=80)], question)
    return np.array(any_._standardize_cdf(list(raw)))


def legal(test, curve, question):
    """Metaculus's own rules for a number forecast."""
    size = question.cdf_size - 1
    steps = np.diff(curve)
    test.assertGreaterEqual(steps.min(), 0.01 / size - 1e-12)
    test.assertLessEqual(steps.max(), 0.2 * 200 / size + 1e-9)
    test.assertGreaterEqual(curve[0], 0.001) if question.open_lower_bound else test.assertEqual(curve[0], 0)
    test.assertLessEqual(curve[-1], 0.999) if question.open_upper_bound else test.assertEqual(curve[-1], 1)


class Blend(unittest.TestCase):
    def test_chances(self):
        self.assertAlmostEqual(af.even_blend(0.2, 0.6, binary()), 0.4)
        question = MultipleChoiceQuestion(question_text="Which?", options=["Red", "Blue"])
        red, blue = (guards.option_list([guards.OptionGuess(option_name="Red", probability=p), guards.OptionGuess(option_name="Blue", probability=1 - p)], question.options) for p in (0.9, 0.2))
        self.assertAlmostEqual(af.even_blend(red, blue, question).to_dict()["Red"], 0.55)

    def test_curves(self):
        """The posted blend is the average of the two curves each would have posted alone."""
        rng = random.Random(3)
        for _ in range(50):
            steps = rng.choice([None, 8, 45])
            question = numeric(0, 100, rng.random() < 0.5, rng.random() < 0.5, steps)

            def some(spread, levels):
                values = sorted(min(99.0, max(1.0, rng.gauss(50, spread))) for _ in levels)
                points = [Percentile(percentile=p, value=v) for p, v in zip(levels, values)]
                return guards.mixture([guards.NumericDistribution.from_question(points, question)], question)

            levels = (0.1, 0.2, 0.4, 0.6, 0.8, 0.9)
            panel = guards.mixture([some(rng.choice([0.5, 5, 30]), levels) for _ in range(5)], question)
            own = af.read(answer(sorted(round(min(99.0, max(1.0, rng.gauss(40, rng.choice([0.3, 4, 25])))), 3) for _ in af.LEVELS),
                                 0 if question.open_lower_bound else None, 0 if question.open_upper_bound else None), question)
            blended = heights(af.even_blend(panel, own, question))
            np.testing.assert_allclose(blended, (heights(panel) + heights(own)) / 2, atol=2e-6)
            legal(self, blended, question)


class Choosing(unittest.TestCase):
    def mode(self, wanted, testing=False, route="anthropic", counts=True):
        return af.choose(wanted, testing=testing, route=route, counts=counts)

    def test_every_doubt_is_off(self):
        for wanted in ("", "off", " OFF "):
            self.assertEqual(self.mode(wanted, counts=False), af.Choice("off"))
            self.assertEqual(self.mode(wanted, testing=True), af.Choice("off"))
            choice = self.mode(wanted)  # the setup says it counts, so the run page must say it doesn't
            self.assertEqual(choice.mode, "off")
            self.assertIn("AGENT_MODE is empty or off, but the newest setup in setups.py has agent=True", choice.note)
        for wanted in ("on", "true", "silent", "blnd", "blend:all", "blend:50", "1"):
            choice = self.mode(wanted)
            self.assertEqual(choice.mode, "off", wanted)
            self.assertIn("AGENT_MODE must be one of off, blend, ", choice.note)
        choice = self.mode("blend", route="openrouter")
        self.assertEqual(choice.mode, "off")
        self.assertIn("only on your own Anthropic key", choice.note)
        self.assertEqual(self.mode("blend"), af.Choice("blend"))
        self.assertEqual(self.mode("Blend:both"), af.Choice("blend", True))

    def test_it_needs_a_setup_that_counts_it(self):
        choice = self.mode("blend", counts=False)
        self.assertEqual(choice.mode, "off")
        self.assertIn("the newest setup in setups.py doesn't have agent=True", choice.note)
        self.assertEqual(self.mode("blend", counts=False, testing=True), af.Choice("blend"))

    def test_a_later_setup_says_whether_the_blend_goes_on(self):
        """Only the last setup counts. One added for another change has to repeat agent=True, or
        the blend would quietly stop. agent=False ends it on purpose."""
        said = [setup.agent for setup in setups.SETUPS]
        self.assertNotIn(None, said[said.index(True):] if True in said else [])

    def test_counting_tries(self):
        work = {"status": "answered", "cost": 0.7}
        records = [
            {"version": 1, "question_id": 1, "agent": work, "panel": {}},  # posted
            {"version": 1, "agent_for": 1, "agent": work},
            {"version": 1, "agent_for": 2, "agent": work},
            {"version": 1, "agent_for": 1, "agent": work},
            {"version": 1, "agent_for": None, "agent": work},
        ]
        self.assertEqual(af.tries(records), {1: 2, 2: 1})


class Quiet(unittest.TestCase):
    """Questions that went out without it, as the private log has them."""

    @staticmethod
    def blended(post, payload=None, status="time limit"):
        return {"post_id": post, "question_id": post, "agent": {"status": status, "payload": payload}, "panel": {}}

    def test_back_to_the_last_one_it_answered(self):
        had = self.blended(1, {"probability_yes": 0.4}, "answered")
        failed = {"post_id": 9, "agent_for": 9, "agent": {"status": "cancelled"}}  # not posted at all
        plain = {"post_id": 8, "question_id": 8}
        log = [self.blended(5), had, self.blended(2), failed, plain, self.blended(3, status="NotFoundError")]
        self.assertEqual(
            af.quiet(log),
            [("https://www.metaculus.com/questions/3/", "NotFoundError"), ("https://www.metaculus.com/questions/2/", "time limit")],
        )
        self.assertEqual(af.quiet([*log, had]), [])
        self.assertEqual(af.quiet([]), [])


class RunPage(unittest.TestCase):
    def test_rows(self):
        self.assertEqual(af.page([], True), [])
        good = af.Run("https://www.metaculus.com/questions/77/", "answered", 0.63, panel=0.5, seconds=200, cost=0.7, requests=3, searches=4, pages=2)
        bad = af.Run("https://www.metaculus.com/questions/78/", "time limit", seconds=600, cost=0.5, cost_is_rough=True, requests=2, pages_failed=["x"])
        late = af.Run("https://www.metaculus.com/questions/79/", "not started: too late in the run")
        refused = af.Run("https://www.metaculus.com/questions/81/", "error: over the key's limit", seconds=1, requests=1)
        page = "\n".join(af.page([good, bad, late, refused], True))
        self.assertIn("| [77](https://www.metaculus.com/questions/77/) | answered | 63.0% | 50.0% | 4 | 2 | 0 | 200s | $0.70 |", page)
        self.assertIn("| time limit | - | - | 0 | 0 (+1 failed) | 0 | 600s | about $0.50 |", page)
        self.assertIn("1 of 4 gave a forecast. 0 went into the average. About $1.20 in all, $0.60 and 400 seconds a question.", page)
        self.assertNotIn("a question", "\n".join(af.page([late, refused], True)).split("went into the average.")[1].split("\n")[0])
        good.blended = True
        page = "\n".join(af.page([good, late], True))
        self.assertIn("- 1 of 2 gave a forecast. 1 went into the average. $0.70 in all", page)
        self.assertIn("or the panel's alone where it gave none in time.\n- It ran as `blend`.\n", page)
        both = af.Run("https://www.metaculus.com/questions/80/", pages_from_code=True)
        self.assertIn("\n- It ran as `blend:both`: its code could open pages too.\n", "\n".join(af.page([both], True)))
        self.assertIn("gave none in time. This was a dry run, so nothing was posted.\n", "\n".join(af.page([good, late], False)))
        numbers = af.read(answer(RISING, 1, 2), numeric())
        self.assertRegex(af.short(numbers), r"^2\d\.\d+ / 4\d\.?\d* / 6\d\.\d+$")
        # a level beyond an open end is shown as beyond it, not as the end itself
        curve = [af.Percentile(value=10.0, percentile=0.02), af.Percentile(value=80.5, percentile=0.13)]
        self.assertEqual([af._level(curve, p) for p in (0.01, 0.13, 0.5)], ["<10", "80.5", ">80.5"])


class Documents(unittest.TestCase):
    """What the README says, the workflows pass on, and the scorecard leaves out."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_limits_are_the_readmes(self):
        section = (self.ROOT / "README.md").read_text(encoding="utf-8").split("\n## Second forecaster\n")[1].split("\n## ")[0]
        section = " ".join(section.split())
        at_once = {4: "Four"}[af.AT_ONCE]
        for said in (
            f"{af.MAX_SEARCHES} searches, {af.MAX_PAGES} pages of up to {af.PAGE_TOKENS:,} tokens each",
            f"{af.MAX_LINKS} addresses it worked out itself", f"Once a question has cost ${af.COST_LIMIT:.2f} it gets one last request",
            f"cut off after {af.TIME_LIMIT_S // 60} minutes", f"{at_once} questions run at once",
            f"none starts later than {af.LAST_START_S // 60} minutes into a run", f"after {af.MAX_TRIES} such tries",
            f"once {af.QUIET_AFTER} questions in a row",
        ):
            self.assertIn(said, section)
        self.assertEqual(af.MAX_REQUESTS, 16)  # not in the README: the cost and time limits come first

    def test_the_settings_reach_the_bot(self):
        folder = self.ROOT / ".github" / "workflows"
        self.assertIn("AGENT_MODE: ${{ vars.AGENT_MODE }}", (folder / "run_bot_on_tournament.yaml").read_text(encoding="utf-8"))
        tester = (folder / "test_bot.yaml").read_text(encoding="utf-8")
        self.assertIn("TRIAL_AGENT: ${{ inputs.agent }}", tester)
        self.assertIn("TRIAL_CLOSED: ${{ inputs.closed }}", tester)
        for season in ("AIB_TOURNAMENT_ID", "MINIBENCH_ID"):  # its closed questions are this season's
            self.assertIn(f"{season}: ${{{{ vars.{season} }}}}", tester)
        options = tester.split("\n      agent:\n")[1].split("\n\n")[0]
        agent, closed = options.split("\n      closed:\n")
        self.assertRegex(agent, r'default: "off"\s*$')
        self.assertRegex(closed, r"type: boolean\s+default: false\s*$")

    def test_the_scorecard_is_about_the_panel(self):
        import scorecard

        def lines(*more):
            panel = [f"{p}%\nModel: {OPUS}\nSetup: s7" for p in (60.0, 70.0, 80.0)]
            return [{"prediction": words} for words in (*panel, "75.0%\nModel: openrouter/openai/gpt-6.1-sol", *more)]

        def question(forecasters, p):
            return {
                "question_type": "binary", "project_name": "MiniBench", "resolution": "yes",
                "forecast": {"probability_yes": p}, "scores": {"spot_peer_score": 4.0}, "forecast_time": "2026-12-29T12:00:01Z",
                "traces": [{"run_time": "2026-12-29T12:00:05Z", "forecasters": forecasters}],
            }

        plain = question(lines(), 0.725)
        blended = question(lines(f"20.0%\nModel: {af.LABEL}"), 0.4625)
        self.assertEqual(scorecard._members(blended), scorecard._members(plain))
        self.assertEqual((scorecard._blended(plain), scorecard._blended(blended)), (False, True))
        self.assertEqual(scorecard.setup(blended), "s7")
        # The posted average isn't the panel's aggregate, so it has no part in rule D's rows
        told = "\n".join(scorecard.members([plain]))
        self.assertIn("| Posted aggregate − anthropic/claude-opus-5.5-only aggregate | 1 |", told)
        both = "\n".join(scorecard.members([plain, blended]))
        self.assertIn("| Posted aggregate − anthropic/claude-opus-5.5-only aggregate | 1 |", both)
        self.assertIn("| openai/gpt-6.1-sol − anthropic/claude-opus-5.5 | 2 |", both)
        self.assertNotIn("-agent", both)
        # Nor in what rules A and B compare, which are about the panel's changes
        self.assertIn("- s4 on: MiniBench 1 at", "\n".join(scorecard.rule_a([plain, blended])))
        self.assertIn("- s2 on: 1 resolved: mean forecast 72%", "\n".join(scorecard.binary_by_setup([plain, blended])))
        rows = "\n".join(scorecard.setups([plain, blended]))
        self.assertIn("| s4 on | binary | 1 |", rows)
        self.assertIn("| s7 | binary | 2 |", rows)


if __name__ == "__main__":
    unittest.main()
