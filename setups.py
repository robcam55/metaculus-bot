"""
The bot's setups, dated: which version of the bot made each forecast, for the weekly
scorecard's "By setup" rows, the run page, and the judging rules in JUDGING.md.

Add an entry for changes that alter forecasts. Starting with s6, code releases
identify themselves in the posted summary, so testing on a branch needs no assumed
deployment date. Date variable-only changes when they go live. Keep the old dated
entries unchanged for historical rows. A summary with no Model line is s1.
Standard library only, so scorecard.py can import it alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class Setup:
    name: str
    since: datetime | None  # UTC for date-based entries, None for s1 and explicit tags
    change: str
    # Whether the second forecaster's blend counts under this setup (agent_forecaster.py).
    # AGENT_MODE=blend alone changes no tournament forecast: it takes a new entry here too.
    # After one that says True, every later entry says True, or False to end the blend
    agent: bool | None = None


SETUPS = (
    Setup("s1", None, "the template-era prompts, Claude Opus only"),
    Setup(
        "s2",
        datetime(2026, 10, 31, 17, 53, 13, tzinfo=timezone.utc),
        "the 2026-10-30 prompt and research rules (#14); research lost most results until s4",
    ),
    Setup(
        "s3",
        datetime(2026, 11, 1, 13, 17, 37, tzinfo=timezone.utc),
        "GPT-6.1 Sol and Gemini 4 Argon join (EXTRA_FORECASTERS, #16)",
    ),
    Setup(
        "s4",
        datetime(2026, 11, 4, 17, 3, 41, tzinfo=timezone.utc),
        "research tools called directly (#17)",
    ),
    Setup(
        "s5",
        datetime(2026, 11, 9, 0, 10, 19, tzinfo=timezone.utc),
        "empty web research waits once for the next run (#20)",
    ),
    Setup("s6", None, "outcome checks, validated answers and logged research assignment"),
    Setup(
        "s7",
        None,
        "number curves with smooth tails, live pages up to 25,000 tokens in research, repeated equal answers accepted",
    ),
    Setup(
        "s8",
        None,
        "Claude Opus 5.6 in place of Opus 5.5 for the panel's Opus forecasts; every prompt says when the question opened",
    ),
    Setup("s9", None, "Claude Sonnet 5.6 in place of Sonnet 5.5 for research, at high effort"),
)

# JUDGING.md rule A compares this setup and later ones against s1: s2 and s3 lost most of
# their research, which would blame the prompts for a research fault
COMPARED_FROM = "s4"
# And rules B and C, and the kinds table, read everything forecast under the 2026-10-30 rules
RULES_FROM = "s2"


def setup_at(when: datetime | None, tagged: bool = True) -> Setup:
    """The setup live at `when`. Untagged (no "Model:" line) is s1 whatever the time; a
    tagged forecast at an unknown time, or one stamped just before s2's merge, is s2."""
    if not tagged:
        return SETUPS[0]
    live = SETUPS[1]
    for setup in SETUPS[2:]:
        if when is not None and setup.since is not None and when >= setup.since:
            live = setup
    return live


def current(now: datetime | None = None) -> Setup:
    """This checkout's setup, or the historical date-based one for a given time."""
    return SETUPS[-1] if now is None else setup_at(now)


def from_(name: str) -> list[str]:
    """The names of a setup and every later one."""
    names = [s.name for s in SETUPS]
    return names[names.index(name):]


def describe(setup: Setup) -> str:
    since = "before s2" if setup.name == "s1" else "explicit tag"
    if setup.since:
        since = f"since {setup.since:%Y-%m-%d %H:%M} UTC"
    return f"{setup.name} ({since}): {setup.change}"
