"""
Guards around forecasting-tools 0.2.92's numeric and multiple-choice forecasts.

In 0.2.92, one forecaster's answer can sink a whole question, after its research and
every forecast are paid for. The 2026-10-28 review reproduced each case offline:
- Numeric: when two of the lowest percentiles are equal at or below an open lower bound,
  the CDF stops increasing. Aggregation then raises for the whole question, or, when a bin
  is also concentrated, `_standardize_cdf` loops forever. It is synchronous, so it freezes
  every question in the run until the 60-minute timeout. forecasting-tools 0.3.5 (#374)
  bounds that loop; `install` backports the bound. `spread_repeats` keeps the trigger from
  arising in the first place.
- Multiple choice: `PredictedOptionList` raises when the stated probabilities don't sum
  to 100% within 1%. It also clamps every option to [1%, 99%], renormalises, and raises if
  any option moved by more than 5 points. So a confident answer with several 0% options
  fails, and the same parsing prompt fails the same way on every retry. `option_list`
  checks the named probabilities, allows a rounding error of up to two points and
  floors each option at 1%, which the validator then accepts unchanged.
- Numeric and date: the package accepts any two percentiles, and puts an open bound
  halfway between the outermost stated level and 0% or 100%. An answer that stops at the
  80th percentile so puts 10% beyond an open upper bound, not 5%. `short_answer` names
  such an answer, and `mixture` writes one warning line when it meets any. Nothing that
  is posted changes: none has been seen on record, so the line is there to show the
  first one (Rob's choice of 2026-11-24, "Warn only").

Numeric forecasts are combined with `mixture`, the mean of the forecasters' CDFs, rather
than the package's pointwise median. The median keeps the spread of a single forecast,
and language models' numeric ranges run too narrow (FermiEval, QuantSightBench). Under
the log score a mixture never scores below the average of its members. (Conditional
questions' numeric legs still use the package's median; the bot tournaments don't ask
conditional questions.)
"""

from __future__ import annotations

import importlib.metadata
import logging
import re

import numpy as np
from forecasting_tools import (
    DateQuestion,
    NumericDistribution,
    NumericQuestion,
    PredictedOptionList,
    Percentile,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption
from forecasting_tools.data_models.numeric_report import NumericDefaults
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# The lowest probability any multiple-choice option gets: 0.2.92's validator clamps to
# 1% and rejects an answer that moves by more than 5 points, so at exactly 1% it accepts
# the answer unchanged
MIN_OPTION_PROBABILITY = 0.01
# A forecast whose probabilities sum this far from 100% is more likely misparsed than
# misadded, so it fails rather than being rescaled
MAX_SUM_ERROR = 0.02


def _standardize_cdf_bounded(self, cdf: list[float] | np.ndarray) -> list[float]:
    """
    See documentation: https://metaculus.com/api/#:~:text=CDF%20generation%20details in the
        "CDF generation details and examples" section

    Takes a cdf and returns a standardized version of it

    - assigns no mass outside of closed bounds (scales accordingly)
    - assigns at least a minimum amount of mass outside of open bounds
    - increasing by at least the minimum amount (0.01 / 200 = 0.0005)
    - caps the maximum growth to 0.2

    Note, thresholds change with different `inbound_outcome_count`s

    Boundary convention: cdf[0] is P(outcome < lower_bound) — strictly less than.
    For closed lower bounds this is forced to 0.0 after standardization; probability
    of landing exactly on lower_bound belongs in the first inbound bucket (cdf[1]).
    cdf[-1] is P(outcome <= upper_bound) — less than or equal to (standard convention).

    (Verbatim from forecasting-tools 0.3.5's NumericDistribution, #374: 0.2.92's has no
    max_scale_expansions, so a non-increasing CDF never leaves the first loop.)
    """

    lower_open = self.open_lower_bound
    upper_open = self.open_upper_bound

    # apply lower bound & enforce boundary values
    scale_lower_to = 0 if lower_open else cdf[0]
    scale_upper_to = 1.0 if upper_open else cdf[-1]
    rescaled_inbound_mass = scale_upper_to - scale_lower_to

    def apply_minimum(F: float, location: float) -> float:
        # `F` is the height of the cdf at `location` (in range [0, 1])
        # rescale
        rescaled_F = (F - scale_lower_to) / rescaled_inbound_mass
        # offset
        if lower_open and upper_open:
            return 0.988 * rescaled_F + 0.01 * location + 0.001
        elif lower_open:
            return 0.989 * rescaled_F + 0.01 * location + 0.001
        elif upper_open:
            return 0.989 * rescaled_F + 0.01 * location
        return 0.99 * rescaled_F + 0.01 * location

    for i, value in enumerate(cdf):
        cdf[i] = apply_minimum(value, i / (len(cdf) - 1))

    # apply upper bound
    # operate in PMF space
    pmf = np.diff(cdf, prepend=0, append=1)
    cap = NumericDefaults.get_max_pmf_value(len(cdf))

    def cap_pmf(scale: float) -> np.ndarray:
        return np.concatenate([pmf[:1], np.minimum(cap, scale * pmf[1:-1]), pmf[-1:]])

    def capped_sum(scale: float) -> float:
        return float(cap_pmf(scale).sum())

    # find the appropriate scale search space
    # An increasing CDF needs at most ~46 expansions (scale <= cap / min bin = 3800), so hitting
    # the limit means no scale works (e.g. negative bins from a non-increasing CDF)
    max_scale_expansions = 100
    lo = hi = scale = 1.0
    expansions = 0
    while capped_sum(hi) < 1.0:
        if expansions >= max_scale_expansions:
            raise ValueError(
                "Could not standardize CDF: no scale makes the capped probability mass sum to 1. "
                f"Smallest in-range bin probability is {pmf[1:-1].min():.3g} "
                "(negative means the CDF is not increasing)."
            )
        hi *= 1.2
        expansions += 1
    # hone in on scale value that makes capped sum 1
    for _ in range(100):
        scale = 0.5 * (lo + hi)
        s = capped_sum(scale)
        if s < 1.0:
            lo = scale
        else:
            hi = scale
        if s == 1.0 or (hi - lo) < 2e-5:
            break
    # apply scale and renormalize
    pmf = cap_pmf(scale)
    pmf[1:-1] *= (cdf[-1] - cdf[0]) / pmf[1:-1].sum()
    # back to CDF space
    cdf = np.cumsum(pmf)[:-1]

    # round to minimize floating point errors
    cdf = np.round(cdf, 10)
    return cdf.tolist()


def install() -> None:
    """Bounds 0.2.x's CDF standardisation, as 0.3.5 does. Later versions carry it already."""
    version = importlib.metadata.version("forecasting-tools")
    if version.startswith("0.2."):
        NumericDistribution._standardize_cdf = _standardize_cdf_bounded  # type: ignore[method-assign]


def spread_repeats(
    percentiles: list[Percentile], question: NumericQuestion | DateQuestion
) -> list[Percentile]:
    """The percentiles in order, with any value repeated at or below an open lower bound
    nudged up at each repeat: by a millionth of the range, or on a log-scaled question a
    millionth of its distance from the zero point (a step in log space, so a range of
    1 to 1e9 doesn't push it past the next percentile). 0.2.92 moves such repeats a hair
    below the bound, and its CDF then isn't increasing (the module's first case).
    Repeats inside the range, at the upper bound or at a closed bound are left alone: the
    package handles those, and a discrete question's repeated integers stay in their bin."""
    ordered = sorted(percentiles, key=lambda p: p.percentile)
    if not question.open_lower_bound:
        return ordered
    if isinstance(question, DateQuestion):
        lower, upper = question.lower_bound.timestamp(), question.upper_bound.timestamp()
    else:
        lower, upper = question.lower_bound, question.upper_bound
    zero = getattr(question, "zero_point", None)
    spread: list[Percentile] = []
    for p in ordered:
        value = p.value
        if spread and value <= lower and value <= spread[-1].value:
            previous = spread[-1].value
            if zero is not None and previous > zero:
                value = zero + (previous - zero) * (1 + 1e-6)
            else:
                value = previous + 1e-6 * (upper - lower)
        spread.append(Percentile(percentile=p.percentile, value=value))
    return spread


def short_answer(prediction: NumericDistribution) -> str | None:
    """Why a number or date forecast is short: its stated percentile levels don't reach
    down to 10 and up to 90 (the prompts ask for 10, 20, 40, 60, 80 and 90). None when the
    lowest level is 10 or less and the highest 90 or more, whatever the levels between, so
    5/25/50/75/95 is complete. The package builds each tail from the outermost stated
    level, so a short answer moves probability toward or beyond a bound that its
    forecaster never put there."""
    levels = [p.percentile for p in prediction.declared_percentiles]
    low, high = min(levels), max(levels)
    if low <= 0.1 + 1e-9 and high >= 0.9 - 1e-9:
        return None
    return f"The forecast's percentiles run from {low * 100:g} to {high * 100:g}, not from 10 to 90"


def _band(heights: np.ndarray, x_axis: list[float]) -> tuple[float, float]:
    """Where a CDF crosses 10% and 90%."""
    low, high = np.interp([0.1, 0.9], heights, x_axis)
    return float(low), float(high)


def mixture(
    predictions: list[NumericDistribution], question: NumericQuestion | DateQuestion,
    *, diagnostics: bool = True,
) -> NumericDistribution:
    """The forecasts' mean CDF, the mixture of their distributions. Under the log score the
    plain mixture never scores below the average of its members. A forecast whose own
    10th-to-90th range doesn't even overlap that of the pointwise-median CDF is left out
    first: that is a misread unit, say, which would put a third of the mass in the wrong
    place (the median ignores it). Ordinary disagreement, overlapping ranges, is what the
    mixture is for and stays in. With fewer than three forecasts nothing is left out,
    since there's no majority to judge by.
    A short answer (see short_answer) is only reported: one warning line gives the lowest
    and highest level each one stated. Nothing is left out for being short, so the mixture
    is exactly what it was before, and the report can't fail the forecast."""
    cdfs = [prediction.get_cdf() for prediction in predictions]
    x_axis = [p.value for p in cdfs[0]]
    heights = np.array([[p.percentile for p in cdf] for cdf in cdfs])
    kept = list(range(len(predictions)))
    if len(predictions) >= 3:
        low, high = _band(np.median(heights, axis=0), x_axis)
        inside = [
            i
            for i in range(len(predictions))
            if _band(heights[i], x_axis)[1] >= low and _band(heights[i], x_axis)[0] <= high
        ]
        if len(inside) >= 2 and len(inside) < len(predictions):
            if diagnostics:
                logger.info(
                    f"Numeric mixture: left out {len(predictions) - len(inside)} forecast(s) far"
                    f" from the others for {question.page_url}"
                )
            kept = inside
    try:  # report only: `kept` is not touched, so nothing is left out for being short
        short = [why for prediction in predictions if (why := short_answer(prediction))] if diagnostics else []
        if short:
            logger.warning(
                f"Numeric mixture: {len(short)} short forecast(s) for {question.page_url},"
                f" handled as before: {short}"
            )
    except Exception as e:
        try:
            logger.warning(f"Numeric mixture: could not read a forecast's levels ({type(e).__name__})")
        except Exception:
            pass
    mean = heights[kept].mean(axis=0)
    return NumericDistribution.from_question(
        [Percentile(value=x, percentile=h) for x, h in zip(x_axis, mean.tolist())], question
    )


class OptionGuess(BaseModel):
    """One option's probability as a forecaster wrote it, before any checks."""

    option_name: str
    probability: float


def _name_key(name: str) -> str:
    name = re.sub(r"^option[\s_:-]+(?=\S)", "", name.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", name).strip(" :.*\"'").casefold()


def _normalize_with_minimum(probabilities: list[float], minimum: float) -> list[float]:
    """Sums to 1 with every option at least `minimum`: options under it are pinned there
    and the rest give up mass in proportion (forecasting-tools 0.3.5's rule)."""
    total = sum(probabilities)
    unadjusted = [p / total for p in probabilities]
    normalized, pinned = unadjusted, set()
    while True:
        newly = {i for i, p in enumerate(normalized) if p < minimum and i not in pinned}
        if not newly:
            break
        pinned |= newly
        free_mass = 1 - minimum * len(pinned)
        free_total = sum(p for i, p in enumerate(unadjusted) if i not in pinned)
        normalized = [
            minimum if i in pinned else p * free_mass / free_total
            for i, p in enumerate(unadjusted)
        ]
    largest = normalized.index(max(normalized))
    normalized[largest] = 1.0 - sum(p for i, p in enumerate(normalized) if i != largest)
    return normalized


def option_list(guesses: list[OptionGuess], options: list[str]) -> PredictedOptionList:
    """A forecaster's parsed answer as the package's PredictedOptionList, every option in
    the question's own order and wording. Names match exactly, or else ignoring case,
    spacing and an "Option" prefix. Percentages are read as such, and the sum is
    renormalised. A missing option, or a sum far from 100%, fails this one forecast: the
    question goes ahead on the others."""
    if len(options) < 2 or len(set(options)) != len(options):
        raise ValueError("Expected at least two distinct options")
    by_name: dict[str, float] = {}
    for guess in guesses:
        name = guess.option_name
        if name not in options:
            matches = [o for o in options if _name_key(o) == _name_key(name)]
            # The prompt's Option_A, Option_B, ... refer to question order.
            # Prefer actual names when, for instance, one of the options is "A".
            label = re.fullmatch(r"option[ _]+([A-Z])", name, re.I)
            if not matches and label:
                index = ord(label[1].upper()) - ord("A")
                if 0 <= index < len(options):
                    matches = [options[index]]
            if len(matches) != 1:
                raise ValueError(f"Unknown or ambiguous option {name!r}")
            name = matches[0]
        if name in by_name:
            raise ValueError(f"Duplicate option {name!r}")
        if not 0 <= guess.probability <= 100:  # includes NaN and infinities
            raise ValueError(f"Invalid probability for option {name!r}")
        by_name[name] = guess.probability
    for option in options:
        if option not in by_name:
            raise ValueError(f"The forecast gives no probability for option {option!r}")
    values = [by_name[o] for o in options]
    if max(values) > 1.0:  # written as percentages
        if any(0 < v < 1 for v in values):
            raise ValueError("Ambiguous mix of fractions and percentages")
        values = [v / 100 for v in values]
    total = sum(values)
    if abs(total - 1) > MAX_SUM_ERROR + 1e-12:
        raise ValueError(f"The forecast's probabilities sum to {total:.0%}, not 100%")
    if len(options) * MIN_OPTION_PROBABILITY >= 1:
        floored = [1 / len(options)] * len(options)
    else:
        floored = _normalize_with_minimum(values, MIN_OPTION_PROBABILITY)
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=option, probability=p)
            for option, p in zip(options, floored)
        ]
    )
