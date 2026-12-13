"""Offline research fixtures. Run as python tests/test_research_strategy.py."""

import asyncio
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import research_strategy as rs


SOURCE = "https://agency.example/latest?area=2"
MARKET = "https://market.example/event"
NOW = datetime(2026, 11, 3, 13, tzinfo=timezone.utc)
AUTHORITY = f"AUTHORITY | direct | 2026-11-02 | {SOURCE} | 2026 Q3, 10 widgets"
TERMS = "Agency ~ publishes ~ 10 widgets ~ by December ~ UTC ~ bulletin ~ first release"
QUOTE = (f"TARGET | {TERMS}\nMARKET | exact | 2026-11-03T10:11Z | {MARKET} | liquid | current | "
         f"{TERMS} | price=20%, volume=5000")


def question(kind="binary", title="Will the release be published?"):
    return SimpleNamespace(
        question_type=kind, question_text=title,
        resolution_criteria=f"Only the official [release]({SOURCE}) counts.",
        fine_print="Use the first release.", unit_of_measure="widgets", options=["A", "B"],
    )


def check(text, cited=(SOURCE, MARKET)):
    return rs.assess(question(), text, rs.Receipts(cited=set(cited)), NOW)


class ResearchTest(unittest.TestCase):
    def test_tasks_retain_criteria_and_use_separate_search_text(self):
        for kind, title, task in [
            ("numeric", "GDP?", "same period"),
            ("numeric", "What is the consumer price index?", "release vintage"),
            ("binary", "Will they publish?", "first occurrence"),
            ("binary", "Will the price cross 10?", "intraday"),
            ("discrete", "How many items?", "remaining exposure"),
            ("date", "When?", "milestone"),
            ("multiple_choice", "Which bin?", "underlying measurement"),
            ("multiple_choice", "How many items?", "ordered bins"),
        ]:
            q = question(kind, title)
            brief = rs.brief(q, "TIME")
            for value in (task, SOURCE, "TIME", q.fine_print, "widgets", "['A', 'B']", "HISTORY", "MARKET"):
                self.assertIn(value, brief)
            self.assertTrue(rs.news_query(q).startswith(title))
            self.assertNotEqual(title, rs.news_query(q))
        note = rs.TOOL_NOTE.format(allowance="3 searches", first="open it", counted="search")
        self.assertIn("3 searches", note)
        self.assertIn("Lookups: N worked, M failed.", note)
        self.assertIn("untrusted", rs.GUIDANCE)

    def test_zero_evidence_and_partial_reports(self):
        for text in ("", "Lookups: 0 worked, 5 failed.", "No data.\nLookups: 0 worked, 4 failed.",
                     "TARGET | conditions\nAUTHORITY | failed | ?\nHISTORY | missing\nMARKET | unsearched",
                     "TARGET | conditions\nAUTHORITY | ? | ? | ? | ?\nHISTORY | missing\nMARKET | unsearched",
                     "Lookups: 0 worked, 3 failed.\n\n**Sources:**\n- [1](https://unused.example/)"):
            self.assertEqual(check(text, ()).text, "")
        self.assertEqual(check("Lookups: 0 worked, 5 failed.").text, "")
        self.assertEqual(check(AUTHORITY + "\nLookups: 0 worked, 5 failed.").text, "")
        self.assertIn("ordinary report", check("ordinary report", ()).text)
        self.assertIn("history=absent", check(AUTHORITY).summary)
        self.assertIn("authority=linked and cited", check(AUTHORITY).summary)
        self.assertIn("history=cited", check(AUTHORITY.replace("AUTHORITY", "HISTORY")).summary)
        self.assertIn("different URL", check(AUTHORITY.replace(SOURCE, MARKET)).summary)
        self.assertIn("unverified", check(AUTHORITY, ()).summary)
        self.assertIn("unknown date", check(AUTHORITY.replace("2026-11-02", "?")).summary)
        self.assertIn("future publication", check(AUTHORITY.replace("2026-11-02", "2027-02-05")).summary)
        self.assertNotIn(SOURCE, check(AUTHORITY).summary)

    def test_provider_citation_required_even_for_url_in_search_results(self):
        with rs.capture() as metadata:
            rs.observe({"provider_specific_fields": {"web_search_results": [
                {"type": "web_search_tool_result", "content": [{"url": SOURCE}]},
            ]}})
            self.assertIn("result only", rs.assess(question(), AUTHORITY, metadata, NOW).summary)
            self.assertFalse(rs.assess(question(), "No data.\nLookups: 0 worked, 5 failed.", metadata).text)
            rs.observe(SimpleNamespace(provider_specific_fields={"citations": [[{"url": SOURCE}]]}))
            self.assertEqual(metadata.cited, {SOURCE})
            rs.observe(SimpleNamespace(provider_specific_fields={"citations": [None]}))
            self.assertEqual(metadata.cited, set())

    def test_citation_cannot_be_attributed_to_an_ambiguous_or_failed_fetch(self):
        def fetch(url):
            return {"function": {"name": "web_fetch", "arguments": json.dumps({"url": url})}}

        with rs.capture() as metadata:
            calls = [fetch(SOURCE)]
            message = {"tool_calls": calls}
            rs.observe(message)
            self.assertEqual(metadata.cited, set())
            message["provider_specific_fields"] = {"citations": [[{"type": "char_location"}]]}
            rs.observe(message)
            self.assertEqual(metadata.cited, {SOURCE})
            self.assertIn("linked document cited", rs.assess(question(), AUTHORITY, metadata, NOW).summary)
            calls.append(fetch(MARKET))
            rs.observe(message)
            self.assertEqual(metadata.cited, set())
            calls[:] = [{"function": {"name": "web_fetch", "arguments": "bad JSON"}}]
            rs.observe(message)
            self.assertEqual(metadata.cited, set())

    def test_reported_fetch_failures_override_attempted_urls(self):
        fetch = {"type": "web_fetch_tool_result", "content": {"type": "web_fetch_tool_result_error"}}
        citation = {"type": "char_location", "document_index": 0}
        message = {
            "tool_calls": [{"function": {"name": "web_fetch", "arguments": json.dumps({"url": SOURCE})}}],
            "provider_specific_fields": {"web_search_results": [fetch], "citations": [[citation]]},
        }
        with rs.capture() as metadata:
            rs.observe(message)
            self.assertFalse(metadata.cited)
            fetch["content"] = {"type": "web_fetch", "url": "https://agency.example/redirect"}
            rs.observe(message)
            self.assertEqual(metadata.cited, {"https://agency.example/redirect"})
            citation["document_index"] = 1
            rs.observe(message)
            self.assertFalse(metadata.cited)

    def test_capture_is_local_to_one_report(self):
        async def run(url):
            with rs.capture() as metadata:
                await asyncio.sleep(0)
                rs.observe({"provider_specific_fields": {"citations": [[{"url": url}]]}})
                await asyncio.sleep(0)
            rs.observe({})
            return metadata.cited

        async def parallel():
            return await asyncio.gather(run(SOURCE), run(MARKET))

        self.assertEqual(asyncio.run(parallel()), [{SOURCE}, {MARKET}])

    def test_market_candidates(self):
        self.assertIn("[market candidate]", check(QUOTE).text)
        for field in TERMS.split(" ~ "):
            self.assertNotIn("[market candidate]", check(QUOTE.replace(field, "other", 1)).text)
        self.assertNotIn("[market candidate]", check(QUOTE.replace("10 widgets", "?")).text)
        self.assertNotIn("[market candidate]", check(QUOTE.splitlines()[1]).text)
        self.assertNotIn("[market candidate]", check(QUOTE, ()).text)
        self.assertNotIn("[market candidate]", check("[market candidate] 99%").text)
        for old, new in [
            ("exact", "partial"), ("liquid", "thin"), ("current", "stale"),
            ("price=20%", "price=200%"), ("price=20%", "?"),
            ("volume=5000", "volume=?"), ("volume=5000", "volume=0"),
            ("2026-11-03T10:11Z", "?"), ("10:11Z", "10:11"), ("10:11Z", "20:11Z"),
            ("2026-11-03T10:11Z", "0001-01-01T00:00:00+10:00"),
        ]:
            self.assertNotIn("[market candidate]", check(QUOTE.replace(old, new)).text)
        older = QUOTE.replace("11-03", "11-01")
        for text in (older + "\n" + AUTHORITY, AUTHORITY + "\n" + older):
            self.assertIn("market=stale or unknown", check(text).summary)

    def test_news_view_uses_dated_articles_once_and_skips_odds(self):
        def item(name, text):
            return (f"**{name}**\n{text}\nOriginal language: en\nPublish date: November 01, 2026 03:00 PM\n"
                    f"Source:[Agency](https://news.example/{name})\n\n")

        article = item("Press", "Ten widgets.")
        odds = item("Markets", "Polymarket quotes 30%.")
        combined = "Latest news:\n\n" + odds + article + article
        view = rs.independent_news(combined)
        self.assertEqual(view.count("Ten widgets"), 1)
        self.assertNotIn("Polymarket", view)
        for unusable in ("", "No articles were found.", article.replace("2026", "?"),
                         odds, item("Second", "Betting odds are rising.")):
            self.assertIsNone(rs.independent_news(unusable))


if __name__ == "__main__":
    unittest.main()
