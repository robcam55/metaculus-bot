"""Check forecast replies before interpreting prose or trusting a model parse.

These functions raise ValueError on one unusable member. The caller keeps the
other forecasts. None means a complete, checkable variant can use the parser.
"""

from __future__ import annotations

import logging
import math
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

import budget
import forecast_guards as guards
import litellm
import spend
from forecasting_tools import DatePercentile, GeneralLlm, Percentile, PredictedOptionList


logger = logging.getLogger(__name__)


class NoReply(ValueError):
    """A forecaster's reply with no finished answer in it: cut off, or blank."""


@contextmanager
def completed_reply(role: str, seen: list[str] | None = None) -> Iterator[None]:
    """Check after invocation so a cutoff doesn't trigger a new model retry loop. `seen` gets
    the stop reasons too, also when the invocation itself raised."""
    with spend.capture_stops() as stops:
        try:
            yield
        finally:
            if seen is not None:
                seen += stops
    # A forecast is its last reply. The library asks again after a blank one, so a blank refusal
    # or cutoff can come before a finished answer, and doesn't spoil it
    for reason in stops[-1:] if role == "forecast" else stops:
        if reason.lower() in {
            "length", "max_tokens", "max_output_tokens", "pause_turn", "refusal",
            "tool_calls", "function_call", "content_filter", "safety", "error", "incomplete",
        }:
            raise (NoReply if role == "forecast" else ValueError)(f"Incomplete {role} reply ({reason})")


async def invoke(forecaster: GeneralLlm, prompt: str) -> str:
    """The forecaster's finished reply. A forecast it refused is asked of budget.REFUSED_THEN's
    model with the same settings, and that reply starts by saying so: the "Model:" line and the
    scorecard still name the model that was asked first."""
    stops: list[str] = []
    try:
        return await _invoke(forecaster, prompt, stops)
    except Exception as e:
        older = budget.REFUSED_THEN.get(getattr(forecaster, "model", ""))
        # OpenRouter's stop reasons have "content_filter" and no "refusal"; one can come as an error too
        refused = stops[-1:] in (["refusal"], ["content_filter"]) or isinstance(e, litellm.ContentPolicyViolationError)
        if older is None or not refused:
            raise
    asked, stand_in = forecaster.model.split("/")[-1], older.split("/")[-1]
    logger.warning(f"{forecaster.model} refused this forecast; {older} answers in its place")
    print(f"::warning title=Forecast refused::{asked} refused a forecast, so {stand_in} was asked for it")
    settings = {k: v for k, v in forecaster.litellm_kwargs.items() if k != "model"}
    reply = await _invoke(GeneralLlm(model=older, allowed_tries=forecaster.allowed_tries, **settings), prompt)
    return f"({asked} refused this question, so {stand_in} wrote this forecast.)\n\n{reply}"


async def _invoke(forecaster: GeneralLlm, prompt: str, seen: list[str] | None = None) -> str:
    with completed_reply("forecast", seen):
        reply = await forecaster.invoke(prompt)
    if not isinstance(reply, str) or not reply.strip():
        raise NoReply("Empty forecast reply")
    return reply


def _lines(text: str, *, keep_breaks: bool = False) -> list[str]:
    """Remove surrounding presentation markup, preserving minus signs in the data."""
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^(?:[-*+]|#{1,6})\s+", "", line.strip())
        line = line.strip(" \t*`\"'“”")
        if line or (keep_breaks and lines):
            lines.append(line)
    if not lines:
        raise ValueError("No final answer")
    return lines


_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
_PROB = re.compile(
    rf"(?:final\s+(?:answer|forecast)\s*:\s*)?(?:probability|p\s*\(yes\))\s*[:=]\s*"
    rf"({_NUMBER})\s*(%|percent)?\.?", re.I,
)
_VARIANT = re.compile(
    rf"(?:my\s+)?(?:final\s+(?:answer|forecast|prediction|probability)|probability of yes)"
    rf"\s*(?:is|:|=)\s*({_NUMBER})\s*(%|percent)\.?", re.I,
)


def _stated(match: re.Match) -> float:
    """The probability an answer line gives, as written: no clamp yet."""
    value = float(match[1])
    if value == 1 and not match[2]:
        raise ValueError("Ambiguous unmarked probability of one")
    if match[2] or value > 1:
        value /= 100
    if not 0 <= value <= 1:
        raise ValueError("Invalid binary probability")
    return value


def binary_block(reasoning: str) -> str:
    """The reply's last line. A reply may state its answer more than once only if every
    statement gives the number its last line gives: one that repeats itself is clear, and
    one that says two numbers isn't (since s7; before, any repeat failed the forecast)."""
    lines = [line.replace("**", "").strip() for line in _lines(reasoning)]
    answers = [_PROB.fullmatch(line) or _VARIANT.fullmatch(line) for line in lines]
    earlier = [match for match in answers[:-1] if match]
    if earlier and not answers[-1]:
        raise ValueError("The final binary answer isn't the last line")
    if any(not math.isclose(_stated(match), _stated(answers[-1]), abs_tol=1e-9) for match in earlier):
        raise ValueError("Multiple final binary answers")
    return lines[-1]


def _decimal(match: re.Match) -> float:
    return max(.01, min(.99, _stated(match)))


def binary_probability(reasoning: str) -> float | None:
    line = binary_block(reasoning)
    if match := _PROB.fullmatch(line):
        return _decimal(match)
    if match := _VARIANT.fullmatch(line):
        _decimal(match)  # Reject out-of-range values before calling the parser.
        return None
    raise ValueError("Missing or incomplete final binary probability")


def checked_binary(reasoning: str, parsed: float) -> float:
    match = _VARIANT.fullmatch(binary_block(reasoning))
    if not match or not 0 <= parsed <= 1 or not math.isclose(_decimal(match), max(.01, min(.99, parsed))):
        raise ValueError("Binary parser disagrees with the final answer")
    return _decimal(match)


_OPTION = re.compile(
    rf"(.+?)([:=|]| [–—-] )[\s*`]*({_NUMBER})\s*(%|percent)?\.?", re.I
)


def _option_rows(reasoning: str, names: list[str]) -> tuple[list[guards.OptionGuess], bool]:
    rows = []
    scales = set()
    variant = False
    stopped = ""
    for line in reversed(_lines(reasoning, keep_breaks=True)):
        # A separate paragraph above a complete list may end in, e.g., "Base rate: 20%".
        if not line and len(rows) < len(names):
            continue
        match = _OPTION.fullmatch(line.strip("| ").strip("*` "))
        if not match:
            stopped = line
            break
        name, sep, value, mark = match.groups()
        name = name.strip(" \t*`\"'")
        if name not in names:
            name = re.sub(r"^\d+[.)]\s+", "", name)
        p = float(value)
        if p:
            scales.add(bool(mark))
        if mark:
            if p > 100:
                raise ValueError("Option exceeds 100%")
            p /= 100
        variant |= sep not in (":", "=")
        rows.append(guards.OptionGuess(option_name=name, probability=p))
    if len(scales) > 1:
        raise ValueError("Inconsistent option probability units")
    if stopped and len(rows) < len(names):
        # An option is missing whatever comes next. Naming the first one without a row would
        # blame a line that is fine: it's this line that can't be read ("Green: <1%")
        raise ValueError(
            f"Only {len(rows)} of {len(names)} options could be read. Reading up from the last line"
            f" stopped at {stopped[:80]!r}, which isn't an option's name, a colon and a plain percentage"
        )
    return rows[::-1], variant


def options(reasoning: str, names: list[str]) -> PredictedOptionList | None:
    rows, variant = _option_rows(reasoning, names)
    result = guards.option_list(rows, names)
    return None if variant else result


def option_block(reasoning: str, names: list[str]) -> str:
    return "\n".join(_lines(reasoning)[-len(names):])


def checked_options(reasoning: str, names: list[str], guesses: list[guards.OptionGuess]) -> PredictedOptionList:
    rows, _ = _option_rows(reasoning, names)
    expected = guards.option_list(rows, names)
    parsed = guards.option_list(guesses, names).to_dict()
    if any(not math.isclose(p, parsed[name], abs_tol=1e-8) for name, p in expected.to_dict().items()):
        raise ValueError("Option parser disagrees with the final answer")
    return expected


_PERCENTILE = re.compile(
    rf"(?:percentile\s*|p\s*)?({_NUMBER})(?:th|st|nd|rd|%)?(?:\s+percentile)?\s*[:=|]\s*(.*)", re.I
)
_SCALAR = re.compile(rf"[+-]?{_NUMBER}(?:e[+-]?\d+)?", re.I)


def _percentile_rows(reasoning: str) -> list[tuple[float, str]]:
    rows = []
    lines = _lines(reasoning)
    for line in reversed(lines):
        match = _PERCENTILE.fullmatch(line.strip("| ").replace("**", ""))
        if not match:
            break
        level, value = float(match[1]) / 100, match[2].strip(" `*")
        if (
            not 0 < level < 1
            or not re.search(r"\d", value)
            or re.search(r"(?:[-+:,]|\d[eE]|[0-9]\.\.\.)$", value)
        ):
            raise ValueError("Invalid percentile line")
        if rows and level >= rows[-1][0]:
            raise ValueError("Percentile levels must increase")
        rows.append((level, value))
    if len(rows) < 2:
        raise ValueError("Missing final forecast percentiles")
    # A gap in the middle of an explicit list is different from an intact
    # shorter curve. Never turn its suffix into a new forecast.
    before = lines[:-len(rows)]
    if before and re.match(r"^(?:percentile\s*|p\s*)\d", before[-1], re.I):
        raise ValueError("Malformed row in percentile list")
    return rows[::-1]


def percentile_block(reasoning: str) -> str:
    """Keep unit conversion with the legacy parser, isolated from the rationale."""
    return "\n".join(f"Percentile {p*100:g}: {v}" for p, v in _percentile_rows(reasoning))


def check_percentiles(reasoning: str, parsed: list[Percentile] | list[DatePercentile]) -> None:
    """Check levels before spreading ties. A complete but short range stays usable."""
    rows = _percentile_rows(reasoning)
    if len(rows) != len(parsed):
        raise ValueError("Parser added or omitted percentiles")
    previous = -math.inf
    for (p, raw), point in zip(rows, parsed):
        if not math.isclose(point.percentile, p, abs_tol=1e-8):
            raise ValueError("Parser changed a percentile level")
        if isinstance(point.value, datetime):
            # Date-only answers are midnight UTC regardless of the runner's zone.
            if point.value.tzinfo is None:
                point.value = point.value.replace(tzinfo=timezone.utc)
            date = re.sub(r"\s*\([^()]*\)$", "", raw.removesuffix(".")).removesuffix(" UTC").strip()
            if re.match(r"\d{4}-\d", date):
                stated = datetime.fromisoformat(date)
                if stated.tzinfo is None:
                    stated = stated.replace(tzinfo=timezone.utc)
                if point.value != stated:
                    raise ValueError("Parser changed a stated date")
            value = point.value.timestamp()
        else:
            value = point.value
            number = re.sub(r"\s*\((?:lowest|highest) number value\)$", "", raw, flags=re.I)
            if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", number):
                number = number.replace(",", "")
            if _SCALAR.fullmatch(number) and not math.isclose(value, float(number), abs_tol=1e-10):
                raise ValueError("Parser changed a stated value")
        if not math.isfinite(value) or value < previous:
            raise ValueError("Expected finite, nondecreasing percentile values")
        previous = value
