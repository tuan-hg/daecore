"""Exact, cross-generation reuse for model-backed admission decisions."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from daecore.paths import home

_SCHEMA = "daecore.admission-decision-cache.v2"
_TABLE = "decisions_v2"


@dataclass(frozen=True)
class AdmissionCachedDecision:
    """A reusable semantic decision; transient fail-open outcomes are excluded."""

    verdict: Literal["admit", "reject"]
    stage: Literal["stage2", "stage3"]
    reason: str
    confidence: float
    flagged: bool


def admission_policy_fingerprint(
    *,
    student_fingerprint: str,
    prototype_fingerprint: str,
    embedder_fingerprint: str,
    sample_geometry: str,
    stage3_scoring_mode: str,
    admit_hi: float,
    excl_lo: float,
    junk_support_min: float,
) -> str:
    """Hash every model and geometry identity that can change a decision."""

    payload = {
        "schema": _SCHEMA,
        "student_fingerprint": student_fingerprint,
        "prototype_fingerprint": prototype_fingerprint,
        "embedder_fingerprint": embedder_fingerprint,
        "sample_geometry": sample_geometry,
        "stage3_scoring_mode": stage3_scoring_mode,
        "admit_hi": admit_hi,
        "excl_lo": excl_lo,
        "junk_support_min": junk_support_min,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def admission_route_fingerprint(
    policy_fingerprint: str,
    stage1_reason: str,
) -> str:
    """Bind a cached model decision to the Stage-1 route that permitted it."""

    _validate_sha256(policy_fingerprint, "admission policy")
    if not isinstance(stage1_reason, str) or not stage1_reason:
        raise ValueError("Stage-1 admission route is missing")
    payload = {
        "schema": "daecore.admission-decision-route.v1",
        "policy_fingerprint": policy_fingerprint,
        "stage1_reason": stage1_reason,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


class AdmissionDecisionCache:
    """Small SQLite cache keyed by exact file bytes and admission policy."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (home() / "admission" / "decisions.sqlite3")

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=2.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=2000")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decisions_v2 (
                cache_key TEXT PRIMARY KEY,
                input_sha256 TEXT NOT NULL,
                policy_fingerprint TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL
            ) WITHOUT ROWID
            """
        )
        return conn

    def lookup(
        self,
        input_sha256: str,
        policy_fingerprint: str,
    ) -> AdmissionCachedDecision | None:
        """Return a verified exact hit; corruption and I/O failures are misses."""

        return self.lookup_many((input_sha256,), policy_fingerprint).get(
            input_sha256
        )

    def lookup_many(
        self,
        input_sha256s: Sequence[str],
        policy_fingerprint: str,
    ) -> dict[str, AdmissionCachedDecision]:
        """Return verified hits using one connection and bounded SQL batches."""

        try:
            identities = {
                input_sha256: _cache_key(input_sha256, policy_fingerprint)
                for input_sha256 in input_sha256s
            }
            if not identities:
                return {}
            rows: list[sqlite3.Row] = []
            keys = tuple(identities.values())
            with self._connect() as conn:
                for start in range(0, len(keys), 500):
                    batch = keys[start:start + 500]
                    placeholders = ",".join("?" for _ in batch)
                    rows.extend(
                        conn.execute(
                            f"SELECT * FROM {_TABLE} WHERE cache_key IN ({placeholders})",
                            batch,
                        ).fetchall()
                    )
        except (OSError, sqlite3.Error, ValueError):
            return {}

        hits: dict[str, AdmissionCachedDecision] = {}
        for row in rows:
            input_sha256 = str(row["input_sha256"])
            if (
                identities.get(input_sha256) != row["cache_key"]
                or row["policy_fingerprint"] != policy_fingerprint
            ):
                continue
            decision = _verified_decision(row)
            if decision is not None:
                hits[input_sha256] = decision
        return hits

    def store(
        self,
        input_sha256: str,
        policy_fingerprint: str,
        decision: AdmissionCachedDecision,
    ) -> bool:
        """Persist one decision. Cache unavailability never blocks admission."""

        return self.store_many(
            ((input_sha256, policy_fingerprint, decision),)
        ) == 1

    def store_many(
        self,
        rows: Sequence[tuple[str, str, AdmissionCachedDecision]],
    ) -> int:
        """Persist valid decisions in one transaction; return rows written."""

        validated: list[tuple[str, str, str, str]] = []
        for input_sha256, policy_fingerprint, decision in rows:
            _validate_decision(decision)
            payload_json = _canonical_json(asdict(decision))
            validated.append(
                (
                    input_sha256,
                    policy_fingerprint,
                    payload_json,
                    hashlib.sha256(payload_json.encode("utf-8")).hexdigest(),
                )
            )
        try:
            prepared: list[tuple[str, str, str, str, str]] = []
            for (
                input_sha256,
                policy_fingerprint,
                payload_json,
                payload_sha256,
            ) in validated:
                prepared.append(
                    (
                        _cache_key(input_sha256, policy_fingerprint),
                        input_sha256,
                        policy_fingerprint,
                        payload_json,
                        payload_sha256,
                    )
                )
            if not prepared:
                return 0
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT INTO decisions_v2 (
                        cache_key, input_sha256, policy_fingerprint,
                        payload_json, payload_sha256
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        input_sha256 = excluded.input_sha256,
                        policy_fingerprint = excluded.policy_fingerprint,
                        payload_json = excluded.payload_json,
                        payload_sha256 = excluded.payload_sha256
                    """,
                    prepared,
                )
            return len(prepared)
        except (OSError, sqlite3.Error, ValueError):
            return 0


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _cache_key(input_sha256: str, policy_fingerprint: str) -> str:
    _validate_sha256(input_sha256, "admission decision input")
    _validate_sha256(policy_fingerprint, "admission policy")
    return hashlib.sha256(
        f"{_SCHEMA}\n{input_sha256}\n{policy_fingerprint}".encode()
    ).hexdigest()


def _validate_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} SHA-256 is malformed")


def _validate_decision(decision: AdmissionCachedDecision) -> None:
    if decision.verdict not in {"admit", "reject"}:
        raise ValueError("cached admission verdict is invalid")
    if decision.stage not in {"stage2", "stage3"}:
        raise ValueError("only model-backed decisions are cacheable")
    if (
        not isinstance(decision.reason, str)
        or not decision.reason
        or not isinstance(decision.confidence, int | float)
        or isinstance(decision.confidence, bool)
        or not math.isfinite(decision.confidence)
        or not isinstance(decision.flagged, bool)
    ):
        raise ValueError("cached admission evidence is invalid")


def _decision_from_payload(payload: object) -> AdmissionCachedDecision:
    if not isinstance(payload, dict):
        raise ValueError("cached admission payload is not an object")
    if set(payload) != {"verdict", "stage", "reason", "confidence", "flagged"}:
        raise ValueError("cached admission payload fields are invalid")
    if (
        not isinstance(payload["verdict"], str)
        or not isinstance(payload["stage"], str)
        or not isinstance(payload["reason"], str)
        or not isinstance(payload["confidence"], int | float)
        or isinstance(payload["confidence"], bool)
        or not isinstance(payload["flagged"], bool)
    ):
        raise ValueError("cached admission payload types are invalid")
    decision = AdmissionCachedDecision(
        verdict=payload["verdict"],
        stage=payload["stage"],
        reason=payload["reason"],
        confidence=float(payload["confidence"]),
        flagged=payload["flagged"],
    )
    _validate_decision(decision)
    return decision


def _verified_decision(row: sqlite3.Row) -> AdmissionCachedDecision | None:
    payload_json = str(row["payload_json"])
    if (
        hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        != row["payload_sha256"]
    ):
        return None
    try:
        return _decision_from_payload(json.loads(payload_json))
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


__all__ = [
    "AdmissionCachedDecision",
    "AdmissionDecisionCache",
    "admission_policy_fingerprint",
]
