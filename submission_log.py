"""Authenticated, encrypted records of confirmed submissions. Never post from here."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
current: ContextVar[Trace | None] = ContextVar("submission_trace", default=None)


def canonical(model: str) -> str:
    """Combine direct and OpenRouter ids for the same model."""
    model = model.removeprefix("openrouter/")
    return re.sub(r"^(anthropic/claude-[a-z]+-\d+)-(\d+)$", r"\1.\2", model)


def _cipher():
    # Load only for encrypted logs. Historical scorecards still need only Python.
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    secret = os.getenv("SUBMISSION_LOG_KEY") or os.getenv("METACULUS_TOKEN")
    if not secret:
        raise ValueError("Submission log needs an encryption secret")
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
               info=b"rc-bot/submission-log/v1").derive(secret.encode())
    return Fernet(base64.urlsafe_b64encode(key))


def _append(record: dict) -> None:
    path = Path(os.environ["SUBMISSION_LOG"])
    data = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
    line = _cipher().encrypt(data)
    with path.open("ab+") as out:
        # A run stopped in the middle of a line leaves no line break, and would take this one too
        if out.tell():
            out.seek(-1, os.SEEK_END)
            if out.read(1) != b"\n":
                out.write(b"\n")
        out.write(line + b"\n")
    # A per-run recovery copy is independent of the cumulative cache.
    with Path(f"{path}.updated").open("ab") as delta:
        delta.write(line + b"\n")


def load() -> tuple[list[dict], int]:
    """Return readable records and count failures without disclosing any contents."""
    records, skipped = [], 0
    path = os.getenv("SUBMISSION_LOG")
    if not path or not Path(path).is_file():
        return records, skipped
    cipher = _cipher()
    with Path(path).open("rb") as source:
        for line in source:
            try:
                record = json.loads(cipher.decrypt(line.strip()))
                if not isinstance(record, dict) or record.get("version") != 1:
                    raise ValueError("Unknown log version")
                records.append(record)
            except Exception:
                skipped += 1
    return records, skipped


def _number(value) -> float:
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()
    return float(value)


def _payload(value, question) -> dict:
    """Mirror forecasting-tools report serialization only for local alternatives."""
    from forecasting_tools import NumericDistribution, PredictedOptionList

    if isinstance(value, NumericDistribution):
        if value.cdf_size is None:
            value = NumericDistribution.from_question(value.declared_percentiles, question)
        return {"continuous_cdf": [point.percentile for point in value.get_cdf()]}
    if isinstance(value, PredictedOptionList):
        return {"probability_yes_per_category": value.to_dict()}
    return {"probability_yes": float(value)}


@dataclass
class Trace:
    question: Any
    experiment: str
    strategy: str
    members: dict[int, tuple[str, Any, bool]] = field(default_factory=dict)
    confirmed: dict | None = None
    evidence: list[str] = field(default_factory=list)
    # Once the second forecaster's blend is posted: its run, and the panel's forecast alone
    agent: tuple[dict, Any] | None = None
    panel: Any = None

    def member(self, slot: int, model: str | None, value, independent: bool) -> None:
        self.members[slot] = (canonical(model) if model else "", value, independent)

    def accepted(self, question_id: int, payload: dict, started: datetime) -> None:
        if question_id == self.question.id_of_question:
            self.confirmed = {
                "question_id": question_id,
                "post_id": self.question.id_of_post,
                "started_at": started.isoformat(),
                "posted_at": datetime.now(timezone.utc).isoformat(),
                "payload": payload,
            }

    async def save(self, aggregate) -> None:
        """Persist even when a later comment failed. Never change the run outcome."""
        if self.confirmed is None:
            return
        try:
            members = [self.members[i] for i in sorted(self.members)]
            without = {}
            record = {
                **self.confirmed,
                "version": 1,
                "commit": os.getenv("GITHUB_SHA"),
                "experiment": self.experiment,
                "evidence_checks": self.evidence,
                "strategy": self.strategy,
                "independent": any(ind for _, _, ind in members),
                "models": [model for model, _, _ in members],
                "without": without,
            }
            q = self.question
            if "continuous_cdf" in record["payload"]:
                record["scale"] = {
                    "range_min": _number(q.lower_bound),
                    "range_max": _number(q.upper_bound),
                    "zero_point": q.zero_point,
                    "open_lower_bound": q.open_lower_bound,
                    "open_upper_bound": q.open_upper_bound,
                }
            if self.agent is not None:
                run, value = self.agent
                record["agent"] = {**run, "payload": None if value is None else _payload(value, q)}
                record["panel"] = _payload(self.panel, q)
            # Drop every slot of one model. Recompute the trim/filter for each
            # remaining panel, only when all member identities are known.
            models = set(record["models"])
            if len(models) > 1 and "" not in models:
                for dropped in sorted(models):
                    kept = [v for m, v, _ in members if m != dropped]
                    try:
                        alternative = await aggregate(kept, q, diagnostics=False)
                        without[dropped] = _payload(alternative, q)
                    except Exception as exc:
                        logger.warning("Skipped model removal (%s)", type(exc).__name__)
            _append(record)
        except Exception as exc:
            logger.warning("Confirmed forecast log unavailable (%s)", type(exc).__name__)

    def save_agent(self, run: dict, value) -> None:
        """A silent run of the second forecaster (agent_forecaster.py), on a line of its own
        after the question's, so the question's is safe first. It has no question_id: nothing
        may read it as a submission. Its times are the submission's, to pair the two."""
        try:
            confirmed = self.confirmed or {}
            _append({
                "version": 1,
                "agent_for": self.question.id_of_question,
                "post_id": self.question.id_of_post,
                "started_at": confirmed.get("started_at"),
                "posted_at": confirmed.get("posted_at"),
                "commit": os.getenv("GITHUB_SHA"),
                "agent": {**run, "payload": None if value is None else _payload(value, self.question)},
            })
        except Exception as exc:
            logger.warning("Second forecaster's log line unavailable (%s)", type(exc).__name__)
