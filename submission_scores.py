"""Score confirmed forecast payloads and their frozen model-removal alternatives.

Use the recorded grid, including its outside bins. No rounded comment or current
aggregation code participates. See Metaculus scoring/score_math.py (spot scores)
and utils/the_math/formulas.py (bucket convention).
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_CLOCK_SKEW = timedelta(seconds=5)
_BAD_DATA = (KeyError, TypeError, ValueError, ArithmeticError, OSError)


def _tournament(q: dict) -> str | None:
    if q.get("project_id") == 33121:
        return "Fall 2026"
    slug, name = str(q.get("project_slug")), str(q.get("project_name"))
    if season := (  # a later one (AIB_TOURNAMENT_ID), by how Metaculus names them
        re.fullmatch(r"(\w+)-futureeval-(\d{4})", slug)
        or re.fullmatch(r"(\w+) (\d{4}) FutureEval Bot Tournament", name)
    ):
        return f"{season[1].capitalize()} {season[2]}"
    if re.fullmatch(r"minibench(?:-\d{4}-\d{2}-\d{2})?", slug) or (
        not q.get("project_slug") and re.fullmatch(r"MiniBench - \d{4}-\d{2}-\d{2}", name)
    ):
        return "MiniBench"
    return None


def _arm(record: dict) -> str:
    strategy = record["strategy"]
    experiment = record.get("experiment", strategy)
    if strategy not in ("control", "targeted") or experiment not in (strategy, "split"):
        raise ValueError("Unknown strategy or experiment")
    return f"split / {strategy}" if experiment == "split" else strategy


def _time(value: str) -> datetime:
    at = datetime.fromisoformat(value)
    if at.tzinfo is None:
        raise ValueError("Missing time zone")
    return at


def _matched(q: dict, records: list[dict]) -> dict | None:
    """Use the server's submission time, independent of the comment's success."""
    stamp, spot = _time(q["forecast_time"]), _time(q["spot_scoring_time"])
    if stamp > spot:
        return None
    matches = []
    for record in records:
        if record["post_id"] != q["post_id"]:
            continue
        start, end = _time(record["started_at"]), _time(record["posted_at"])
        if start <= end <= spot and start - _CLOCK_SKEW <= stamp <= end + _CLOCK_SKEW:
            matches.append(record)
    return matches[0] if len(matches) == 1 else None


def _bucket(kind: str, resolution: str, scale: dict, n: int) -> int:
    """Bins 1..n include the upper endpoint, with range_min assigned to bin 1."""
    low, high = scale["range_min"], scale["range_max"]
    zero = scale.get("zero_point")
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError("Invalid bounds")
    if zero is not None and (not math.isfinite(zero) or low <= zero <= high):
        raise ValueError("Invalid logarithmic scale")
    if resolution == "below_lower_bound":
        return 0
    if resolution == "above_upper_bound":
        return n + 1
    if kind == "date":
        date = datetime.fromisoformat(resolution)
        value = (date if date.tzinfo else date.replace(tzinfo=timezone.utc)).timestamp()
    else:
        value = float(resolution)
    if not math.isfinite(value):
        raise ValueError("Invalid resolution")
    # Some resolutions are actual values even when outside the bounds.
    if value < low:
        return 0
    if value > high:
        return n + 1
    if zero is None:
        location = (value - low) / (high - low)
    else:
        location = math.log((value - zero) / (low - zero)) / math.log((high - zero) / (low - zero))
    return max(1, min(n, int(location * n + 1 - 1e-10)))


@dataclass(frozen=True)
class GridResult:
    mass: float
    below: float
    middle: float
    above: float
    low_hit: bool
    high_hit: bool
    low_mass: float
    high_mass: float


def _grid(q: dict, scale: dict, cdf: list[float], *, check_baseline: bool) -> GridResult:
    if not isinstance(scale, dict) or not isinstance(cdf, list):
        raise ValueError("Missing scale or CDF")
    n = len(cdf) - 1
    if n < 1 or not (0 <= cdf[0] < cdf[-1] <= 1 and all(a < b for a, b in zip(cdf, cdf[1:]))):
        raise ValueError("Invalid forecast grid")
    lower, upper = scale["open_lower_bound"], scale["open_upper_bound"]
    if type(lower) is not bool or type(upper) is not bool or lower != (cdf[0] > 0) or upper != (cdf[-1] < 1):
        raise ValueError("Outside mass inconsistent with scale")
    idx = _bucket(q["question_type"], q["resolution"], scale, n)
    a, b = (cdf[idx - 1] if idx else 0.0), (cdf[idx] if idx <= n else 1.0)
    mass = b - a
    if mass <= 0:
        raise ValueError("Resolution outside a closed bound")
    if check_baseline:
        # The review holds only a median, but the official baseline score
        # independently verifies the probability of the realized bin.
        score = q["scores"].get("spot_baseline_score")
        baseline = .05 if idx in (0, n + 1) else (1 - .05 * (lower + upper)) / n
        if score is not None and not math.isclose(50 * math.log(mass / baseline), score, abs_tol=1e-4):
            raise ValueError("Baseline score mismatch")
    # Exact expectation over a randomized PIT uniform on the realized bin [a,b].
    # This makes a point mass straddling a decile contribute fractionally.
    below = max(0, min(b, .1) - a) / mass
    middle = max(0, min(b, .9) - max(a, .1)) / mass
    above = max(0, b - max(a, .9)) / mass
    return GridResult(mass, below, middle, above, idx == 0, idx == n + 1, cdf[0], 1 - cdf[-1])


def _outcome(q: dict, r: dict, payload: dict, *, submitted: bool) -> tuple[float, GridResult | None]:
    kind, outcome = q["question_type"], q["resolution"]
    if kind == "binary" and outcome in ("yes", "no"):
        p = payload["probability_yes"]
        if submitted and not math.isclose(p, q["forecast"]["probability_yes"], abs_tol=1e-8):
            raise ValueError("Binary mismatch")
        return (p if outcome == "yes" else 1 - p), None
    if kind == "multiple_choice":
        probs, actual = payload["probability_yes_per_category"], q["forecast"]["probabilities"]
        if not isinstance(probs, dict) or set(probs) != set(actual) or not math.isclose(sum(probs.values()), 1, abs_tol=1e-8):
            raise ValueError("Invalid option set or total")
        if not all(0 < p < 1 for p in probs.values()):
            raise ValueError("Invalid probability")
        if submitted and any(not math.isclose(p, actual[k], abs_tol=1e-8) for k, p in probs.items()):
            raise ValueError("Multiple choice mismatch")
        return probs[outcome], None
    if kind in ("numeric", "discrete", "date"):
        cdf = payload["continuous_cdf"]
        if len(cdf) != len(r["payload"]["continuous_cdf"]):
            raise ValueError("Alternative grid size mismatch")
        grid = _grid(q, r["scale"], cdf, check_baseline=submitted)
        return grid.mass, grid
    raise ValueError("Unknown type or resolution")


def _mean_se(values: list[float], *, rate: bool = False) -> str:
    mean = format(statistics.mean(values), ".1%" if rate else "+.2f")
    if len(values) == 1:
        return mean
    se = statistics.stdev(values) / math.sqrt(len(values))
    return mean + " ± " + format(se, ".1%" if rate else ".2f")


def _alternatives(record: dict, skipped: Counter) -> dict:
    """Only allow removals that leave at least one identified model."""
    without = record.get("without")
    if not isinstance(without, dict):
        without = {}
    if "models" not in record:
        if not without:
            skipped["question without alternatives"] += 1
        return without
    models = record["models"]
    if not isinstance(models, list) or not models or not all(isinstance(m, str) and m.strip() for m in models):
        skipped["unknown panel"] += 1
        return {}
    panel = set(models)
    if len(panel) == 1:
        skipped["single-model panel"] += 1
        return {}
    skipped["missing alternative"] += len(panel - without.keys())
    skipped["model absent from panel"] += len(without.keys() - panel)
    return {model: p for model, p in without.items() if model in panel}


def _split_differences(scores: dict, averaged: int) -> list[str]:
    """Unpaired estimates. Never compare a targeted run to a historical control."""
    rows = []
    for (tournament, arm, kind), treated in sorted(scores.items()):
        if arm != "split / targeted":
            continue
        controls = scores.get((tournament, "split / control", kind))
        if not controls:
            continue
        difference = statistics.mean(treated) - statistics.mean(controls)
        value = f"{difference:+.2f}"
        if min(len(treated), len(controls)) > 1:
            se = math.sqrt(sum(statistics.variance(v) / len(v) for v in (treated, controls)))
            value += f" ± {se:.2f}"
        rows.append(f"| {tournament} | {kind} | {len(treated)} | {len(controls)} | {value} |")
    if not rows:
        return []
    return [
        "", "**Split experiment**", "",
        "Different questions in each arm. Includes fallbacks. Only matched scores count. "
        "Check each arm's missed submissions before interpreting a difference. "
        "Standard errors assume independent questions and require at least two in each arm."
        + (f" Left out: {averaged} with the second forecaster averaged in, which aren't the panel's alone."
           if averaged else ""), "",
        "| Tournament | Type | Targeted | Control | Targeted − control ± SE |",
        "|---|---|---:|---:|---:|", *rows,
    ]


def _second_forecaster(pairs: dict) -> list[str]:
    """What the second forecaster (agent_forecaster.py) added, question by question."""
    if not pairs:
        return []
    lines = [
        "", "**Second forecaster**", "",
        "Paired on the same questions, in spot peer points: its own forecast, and the even average of the two, "
        "each minus the panel's. A question it gave no forecast for counts as 0, because the panel's stands. "
        "A few dozen can't tell a gain of 3 points from none.", "",
        "| Tournament | Type | Questions | No forecast | Its own − panel ± SE | Even average − panel ± SE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, values in sorted(pairs.items()):
        missing = sum(v is None for v in values)
        alone, even = zip(*(v or (0.0, 0.0) for v in values))
        lines.append(
            f"| {' | '.join(key)} | {len(values)} | {missing} | {_mean_se(list(alone))} | {_mean_se(list(even))} |"
        )
    return lines


def report(questions: list[dict], records: list[dict]) -> list[str]:
    """Match one saved submission to each scored question and summarize by arm."""
    by_id = defaultdict(list)
    for record in records:
        if isinstance(record, dict) and record.get("version") == 1 and isinstance(record.get("question_id"), int):
            by_id[record["question_id"]].append(record)
    frequencies = Counter(q["question_id"] for q in questions if isinstance(q.get("question_id"), int))
    exclusions, skipped = Counter(), Counter()
    scores, grids, changes = defaultdict(list), defaultdict(list), defaultdict(list)
    independent, second, split = defaultdict(list), defaultdict(list), defaultdict(list)
    matched = averaged = 0
    for q in questions:
        tournament = _tournament(q)
        if not tournament:
            exclusions["outside tournament scope"] += 1
            continue
        review_scores = q.get("scores")
        peer = review_scores.get("spot_peer_score") if isinstance(review_scores, dict) else None
        if q.get("status") != "resolved" or q.get("forecasted") is False or peer is None:
            exclusions["unresolved or unscored"] += 1
            continue
        qid = q.get("question_id")
        if not isinstance(qid, int) or frequencies[qid] != 1:
            exclusions["unknown or duplicate question"] += 1
            continue
        if not by_id[qid]:
            exclusions["missing submission"] += 1
            continue
        try:
            r = _matched(q, by_id[qid])
            if r is None:
                exclusions["late, unmatched or ambiguous submission"] += 1
                continue
            arm = _arm(r)
            full, grid = _outcome(q, r, r["payload"], submitted=True)
            if not math.isfinite(peer) or not 0 < full < 1:
                raise ValueError("Invalid realized probability")
        except _BAD_DATA:
            exclusions["invalid record or review mismatch"] += 1
            continue
        matched += 1
        keys = [(tournament, arm, kind) for kind in ("all", q["question_type"])]
        # Half of a blended forecast isn't the panel's, so it says nothing about the split
        agent = r.get("agent")
        blended = isinstance(agent, dict) and agent.get("payload") is not None
        averaged += blended and arm.startswith("split")
        for key in keys:
            scores[key].append(peer)
            if not blended:
                split[key].append(peer)
            if r.get("independent") is True:
                independent[key].append(peer)
            if grid:
                grids[key].append(grid)
        points, panel = (50 if grid else 100), full
        try:
            if "panel" in r:  # the second forecaster ran: the panel's own forecast is beside it
                panel, _ = _outcome(q, r, r["panel"], submitted=False)
                if not 0 < panel < 1:
                    raise ValueError("Invalid probability")
        except _BAD_DATA:
            skipped["invalid panel forecast"] += 1
            continue
        if agent:
            try:
                pair = None
                if agent["payload"] is not None:
                    own, _ = _outcome(q, r, agent["payload"], submitted=False)
                    if not 0 < own < 1:
                        raise ValueError("Invalid probability")
                    pair = tuple(points * math.log(p / panel) for p in (own, (own + panel) / 2))
                for key in [("Both", "all"), (tournament, "all"), (tournament, q["question_type"])]:
                    second[key].append(pair)
            except _BAD_DATA:
                skipped["invalid second forecast"] += 1
        for model, alternative in _alternatives(r, skipped).items():
            try:
                p, _ = _outcome(q, r, alternative, submitted=False)
                if not 0 < p < 1 or not isinstance(model, str) or not model.strip():
                    raise ValueError("Invalid model or alternative")
                gain = points * (math.log(panel) - math.log(p))
            except _BAD_DATA:
                skipped["invalid alternative"] += 1
                continue
            beside = next((m for m in r.get("models") or [] if "claude-opus" in m and m != model), None)
            for key in keys:
                changes[(*key, f"{model}, beside {beside}" if beside else model)].append(gain)

    lines = [
        "### Confirmed submissions", "",
        f"Matched {matched} of {len(questions)} review rows to a single pre-spot submission.",
    ]
    for label, counts in [("Excluded review rows", exclusions), ("Excluded model comparisons", skipped)]:
        reasons = [f"{reason} ({n})" for reason, n in sorted(counts.items()) if n]
        if reasons:
            lines.append(label + " — " + ", ".join(reasons) + ".")
    if scores:
        lines += [
            "", "Strategy means are descriptive. Different questions can have different difficulty.", "",
            "The final column describes submissions that included a news-only slot.", "",
            "| Tournament | Research | Type | Questions | Spot peer ± SE | With news-only slot (n, mean) |",
            "|---|---|---|---:|---:|---:|",
        ]
        for key, values in sorted(scores.items()):
            subset = independent[key]
            news = f"{len(subset)}, {statistics.mean(subset):+.2f}" if subset else "0"
            lines.append(f"| {' | '.join(key)} | {len(values)} | {_mean_se(values)} | {news} |")
    lines.extend(_split_differences(split, averaged))
    if grids:
        lines += [
            "", "**Submitted distributions**", "",
            "Each resolved bin contributes its expected share below, inside and above the central 80% "
            "under randomized PIT. Outside columns compare observed counts with summed tail probabilities.", "",
            "| Tournament | Research | Type | Questions | Low 10% | Central 80% ± SE | High 10% | "
            "Outside (obs / exp) | Below bound (obs / exp) | Above bound (obs / exp) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key, values in sorted(grids.items()):
            low, high = sum(g.low_hit for g in values), sum(g.high_hit for g in values)
            low_mass, high_mass = sum(g.low_mass for g in values), sum(g.high_mass for g in values)
            lines.append(
                f"| {' | '.join(key)} | {len(values)} | {statistics.mean(g.below for g in values):.1%} | "
                f"{_mean_se([g.middle for g in values], rate=True)} | {statistics.mean(g.above for g in values):.1%} | "
                f"{low + high} / {low_mass + high_mass:.2f} | {low} / {low_mass:.2f} | {high} / {high_mass:.2f} |"
            )
    if changes:
        lines += [
            "", "**Marginal contribution by model**", "",
            "Positive values favor the full pool. Each pair compares the panel's forecast (the submission, "
            "unless the second forecaster was averaged in) with the same panel without every draw from the "
            "named model, in spot peer points.", "",
            "| Tournament | Research | Type | Model omitted | Pairs | Full − without ± SE |",
            "|---|---|---|---|---:|---:|",
        ]
        for key, values in sorted(changes.items()):
            lines.append(f"| {' | '.join(key)} | {len(values)} | {_mean_se(values)} |")
    lines.extend(_second_forecaster(second))
    return lines
