"""Typed, content-free events for the encrypted assurance ledger."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from daecore.digests import is_sha256
from daecore.time_utils import format_time, parse_time

EVENT_SCHEMA_VERSION = 1
MAX_EVENT_PAYLOAD_BYTES = 16_384
MAX_EVENT_STRING_CHARS = 2_048


class EvidencePrivacyError(ValueError):
    """An event attempted to retain content or a private path."""


class AssuranceEventFamily(str, Enum):
    DECISION = "decision"
    OBSERVATION = "observation"
    SCHEDULE = "schedule"
    FINDING = "finding"
    REPAIR = "repair"
    SCAN = "scan"
    CHECKPOINT = "checkpoint"
    RECOVERY_POLICY = "recovery_policy"
    BREACH = "breach"


class AssuranceEventType(str, Enum):
    DECISION_COMMITTED = "decision.committed"
    OBSERVATION_RECORDED = "observation.recorded"
    # A sealed journal from before seals stopped repeating each observation. Only read: history
    # and older checkpoints hold them, and each can be the last word on a check's evaluation time.
    OBSERVATION_HEARTBEAT = "observation.heartbeat"
    OBSERVATION_SEALED = "observation.sealed"
    MONITOR_TRANSITION = "monitor.transition"
    MONITOR_RESUMED = "monitor.resumed"
    MONITOR_TRIGGERED = "monitor.triggered"
    MONITOR_TRIGGER_CLEARED = "monitor.trigger_cleared"
    FINDING_OPENED = "finding.opened"
    FINDING_CHANGED = "finding.changed"
    FINDING_RESOLVED = "finding.resolved"
    REPAIR_ADMITTED = "repair.admitted"
    REPAIR_QUEUED = "repair.queued"
    REPAIR_STARTED = "repair.started"
    REPAIR_STEP = "repair.step"
    REPAIR_VERIFYING = "repair.verifying"
    REPAIR_VERIFIED = "repair.verified"
    REPAIR_BLOCKED = "repair.blocked"
    REPAIR_FAILED = "repair.failed"
    # A Doctor scan's events keep the values the hash chain already stores,
    # from when the complete check was called Deep.
    SCAN_STARTED = "deep.started"
    SCAN_COMPLETED = "deep.completed"
    SCAN_PARTIAL = "deep.partial"
    SCAN_INVALIDATED = "deep.invalidated"
    SCAN_INTERRUPTED = "deep.interrupted"
    CHECKPOINT_CREATED = "checkpoint.created"
    CHECKPOINT_VERIFIED = "checkpoint.verified"
    CHECKPOINT_FAILED = "checkpoint.failed"
    RECOVERY_APPLICABILITY_LATCHED = "recovery.applicability_latched"
    BREACH_OPENED = "breach.opened"
    BREACH_CLOSED = "breach.closed"


_OBSERVATION_TYPES = frozenset({
    AssuranceEventType.OBSERVATION_RECORDED,
    AssuranceEventType.OBSERVATION_HEARTBEAT,
    AssuranceEventType.OBSERVATION_SEALED,
    AssuranceEventType.MONITOR_TRANSITION,
    AssuranceEventType.MONITOR_RESUMED,
})
_FINDING_TYPES = frozenset({
    AssuranceEventType.FINDING_OPENED,
    AssuranceEventType.FINDING_CHANGED,
    AssuranceEventType.FINDING_RESOLVED,
})
_SCHEDULE_TYPES = frozenset({
    AssuranceEventType.MONITOR_TRIGGERED,
    AssuranceEventType.MONITOR_TRIGGER_CLEARED,
})
_REPAIR_TYPES = frozenset({
    AssuranceEventType.REPAIR_ADMITTED,
    AssuranceEventType.REPAIR_QUEUED,
    AssuranceEventType.REPAIR_STARTED,
    AssuranceEventType.REPAIR_STEP,
    AssuranceEventType.REPAIR_VERIFYING,
    AssuranceEventType.REPAIR_VERIFIED,
    AssuranceEventType.REPAIR_BLOCKED,
    AssuranceEventType.REPAIR_FAILED,
})
_SCAN_TYPES = frozenset({
    AssuranceEventType.SCAN_STARTED,
    AssuranceEventType.SCAN_COMPLETED,
    AssuranceEventType.SCAN_PARTIAL,
    AssuranceEventType.SCAN_INVALIDATED,
    AssuranceEventType.SCAN_INTERRUPTED,
})
_CHECKPOINT_TYPES = frozenset({
    AssuranceEventType.CHECKPOINT_CREATED,
    AssuranceEventType.CHECKPOINT_VERIFIED,
    AssuranceEventType.CHECKPOINT_FAILED,
})
_RECOVERY_POLICY_TYPES = frozenset({
    AssuranceEventType.RECOVERY_APPLICABILITY_LATCHED,
})
_BREACH_TYPES = frozenset({
    AssuranceEventType.BREACH_OPENED,
    AssuranceEventType.BREACH_CLOSED,
})

_EVENT_FAMILIES = {
    AssuranceEventFamily.DECISION: frozenset({AssuranceEventType.DECISION_COMMITTED}),
    AssuranceEventFamily.OBSERVATION: _OBSERVATION_TYPES,
    AssuranceEventFamily.SCHEDULE: _SCHEDULE_TYPES,
    AssuranceEventFamily.FINDING: _FINDING_TYPES,
    AssuranceEventFamily.REPAIR: _REPAIR_TYPES,
    AssuranceEventFamily.SCAN: _SCAN_TYPES,
    AssuranceEventFamily.CHECKPOINT: _CHECKPOINT_TYPES,
    AssuranceEventFamily.RECOVERY_POLICY: _RECOVERY_POLICY_TYPES,
    AssuranceEventFamily.BREACH: _BREACH_TYPES,
}
_EVENT_TO_FAMILY: dict[AssuranceEventType, AssuranceEventFamily] = {}
for _family, _event_types in _EVENT_FAMILIES.items():
    for _event_type in _event_types:
        if _event_type in _EVENT_TO_FAMILY:
            raise RuntimeError(f"assurance event type has competing families: {_event_type.value}")
        _EVENT_TO_FAMILY[_event_type] = _family
if set(_EVENT_TO_FAMILY) != set(AssuranceEventType):
    missing = sorted(item.value for item in set(AssuranceEventType) - set(_EVENT_TO_FAMILY))
    raise RuntimeError(f"assurance event types lack a family: {missing}")


def event_family(event_type: AssuranceEventType | str) -> AssuranceEventFamily:
    kind = AssuranceEventType(event_type)
    return _EVENT_TO_FAMILY[kind]


_SENSITIVE_KEYS = frozenset({
    "absolute_path",
    "body",
    "content",
    "password",
    "path",
    "prompt",
    "query",
    "raw",
    "raw_text",
    "secret",
    "text",
    "token",
})
_SENSITIVE_SUFFIXES = (
    "_body", "_content", "_password", "_path", "_prompt", "_query", "_secret", "_text", "_token",
)
_PRIVATE_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/(?:home|Users|var|tmp)/|~[\\/])")
_SCOPE_REF = re.compile(r"^[a-z0-9][a-z0-9:._-]{0,127}$")
_OPAQUE_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$")

_REQUIRED_FIELDS = {
    AssuranceEventFamily.DECISION: frozenset({"decision_kind", "outcome"}),
    AssuranceEventFamily.OBSERVATION: frozenset(
        {"health_id", "provider_id", "verdict", "evidence_digest"}
    ),
    AssuranceEventFamily.SCHEDULE: frozenset(
        {"health_id", "provider_id", "trigger_name", "state"}
    ),
    AssuranceEventFamily.FINDING: frozenset(
        {"issue_key", "occurrence_id", "health_id", "state"}
    ),
    AssuranceEventFamily.REPAIR: frozenset(
        {"work_id", "recipe_id", "issue_key", "occurrence_id", "state"}
    ),
    AssuranceEventFamily.SCAN: frozenset({"scan_id", "completeness"}),
    AssuranceEventFamily.CHECKPOINT: frozenset({"checkpoint_id", "state"}),
    AssuranceEventFamily.RECOVERY_POLICY: frozenset({"state"}),
    AssuranceEventFamily.BREACH: frozenset({"issue_key", "state"}),
}
_OPTIONAL_FIELDS = {
    AssuranceEventFamily.DECISION: frozenset(
        {"reason_code", "target_ref", "catalog_digest", "evidence_digest"}
    ),
    AssuranceEventFamily.OBSERVATION: frozenset(
        {
            "provider_version",
            "observed_at",
            "reason_code",
            "counts",
            "evaluation_count",
            "window_started_at",
            "window_ended_at",
            "catalog_digest",
            "freshness_state",
        }
    ),
    AssuranceEventFamily.SCHEDULE: frozenset({"reason_code"}),
    AssuranceEventFamily.FINDING: frozenset(
        {"evidence_digest", "provider_id", "verdict", "severity", "reason_code"}
    ),
    AssuranceEventFamily.REPAIR: frozenset(
        {"attempt", "step", "reason_code", "evidence_digest", "checkpoint_id"}
    ),
    AssuranceEventFamily.SCAN: frozenset(
        {
            "reason_code",
            "catalog_digest",
            "baseline_digest",
            "seal_digest",
            "provider_count",
            "passed_count",
            "failed_count",
            "warning_count",
            "skipped_count",
            "finding_count",
        }
    ),
    AssuranceEventFamily.CHECKPOINT: frozenset(
        {"manifest_digest", "reason_code", "evidence_digest"}
    ),
    AssuranceEventFamily.RECOVERY_POLICY: frozenset(
        {"reason_code", "evidence_digest"}
    ),
    AssuranceEventFamily.BREACH: frozenset({"reason_code", "evidence_digest"}),
}
_REFERENCE_FIELDS = frozenset(
    {
        "checkpoint_id",
        "completeness",
        "decision_kind",
        "freshness_state",
        "health_id",
        "issue_key",
        "occurrence_id",
        "outcome",
        "provider_id",
        "reason_code",
        "recipe_id",
        "scan_id",
        "severity",
        "state",
        "step",
        "target_ref",
        "trigger_name",
        "verdict",
        "work_id",
    }
)
_DIGEST_FIELDS = frozenset(
    {
        "baseline_digest",
        "catalog_digest",
        "evidence_digest",
        "manifest_digest",
        "seal_digest",
    }
)
_TIMESTAMP_FIELDS = frozenset({"observed_at", "window_started_at", "window_ended_at"})
_INTEGER_FIELDS = frozenset(
    {
        "attempt",
        "evaluation_count",
        "provider_count",
        "passed_count",
        "failed_count",
        "warning_count",
        "skipped_count",
        "finding_count",
    }
)
_VERSION_FIELDS = frozenset({"provider_version"})
_COUNTER_FIELDS = frozenset({"counts"})
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}$")
_HEARTBEAT_FIELDS = frozenset(
    {
        "heartbeat_root",
        "evaluation_count",
        "window_started_at",
        "window_ended_at",
        "observations",
    }
)
_SEAL_FIELDS = frozenset(
    {
        "heartbeat_root",
        "evaluation_count",
        "window_started_at",
        "window_ended_at",
        "observations_digest",
        "evaluations",
    }
)
_RESUMED_FIELDS = frozenset({"window_started_at", "window_ended_at", "health_ids"})
_MAX_SUMMARIZED_CHECKS = 256

_ALL_PAYLOAD_FIELDS = frozenset().union(
    *(
        _REQUIRED_FIELDS[family] | _OPTIONAL_FIELDS[family]
        for family in AssuranceEventFamily
    )
)
_CLASSIFIED_PAYLOAD_FIELDS = (
    _REFERENCE_FIELDS
    | _DIGEST_FIELDS
    | _TIMESTAMP_FIELDS
    | _INTEGER_FIELDS
    | _VERSION_FIELDS
    | _COUNTER_FIELDS
)
if _ALL_PAYLOAD_FIELDS != _CLASSIFIED_PAYLOAD_FIELDS:
    missing = sorted(_ALL_PAYLOAD_FIELDS - _CLASSIFIED_PAYLOAD_FIELDS)
    extra = sorted(_CLASSIFIED_PAYLOAD_FIELDS - _ALL_PAYLOAD_FIELDS)
    raise RuntimeError(
        f"assurance payload field classification drifted: missing={missing}, extra={extra}"
    )


def _required_fields(event_type: AssuranceEventType) -> frozenset[str]:
    required = _REQUIRED_FIELDS[event_family(event_type)]
    if event_type is AssuranceEventType.REPAIR_ADMITTED:
        required = required | {"evidence_digest"}
    return required


def _allowed_fields(event_type: AssuranceEventType) -> frozenset[str]:
    family = event_family(event_type)
    return _REQUIRED_FIELDS[family] | _OPTIONAL_FIELDS[family]


def _validate_value(value: Any, *, key: str | None = None) -> None:
    if key is not None:
        normalized = key.lower()
        if normalized in _SENSITIVE_KEYS or normalized.endswith(_SENSITIVE_SUFFIXES):
            raise EvidencePrivacyError(f"assurance event field is content-bearing: {key}")
    if value is None or isinstance(value, bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("assurance event numbers must be finite")
        return
    if isinstance(value, str):
        if len(value) > MAX_EVENT_STRING_CHARS:
            raise EvidencePrivacyError("assurance event string exceeds the content-free bound")
        if _PRIVATE_PATH.match(value):
            raise EvidencePrivacyError("assurance event contains a private absolute path")
        return
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            if not isinstance(child_key, str) or not child_key:
                raise ValueError("assurance event object keys must be non-empty strings")
            _validate_value(child, key=child_key)
        return
    if isinstance(value, list | tuple):
        for child in value:
            _validate_value(child)
        return
    raise TypeError(f"assurance event value is not JSON-safe: {type(value).__name__}")


def _normalized_time(key: str, value: Any) -> str:
    parsed = parse_time(value)
    if parsed is None:
        raise ValueError(f"{key} must include a valid timezone")
    return format_time(parsed)


class RepeatedObservations:
    """The observations one pass over a ledger has already validated.

    Heartbeats repeat the same health facts thousands of times while only
    ``observed_at`` moves, and validation depends on nothing but its input, so
    a repeat needs only that field checked. The enclosing heartbeat's size
    bound still covers the whole observation.
    """

    def __init__(self) -> None:
        self._validated: dict[tuple[str, bool], dict[str, Any]] = {}

    def validate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            return validate_event_payload(AssuranceEventType.OBSERVATION_RECORDED, payload)
        timed = "observed_at" in payload
        facts = {key: value for key, value in payload.items() if key != "observed_at"}
        repeat = json.dumps(facts, sort_keys=True, ensure_ascii=False), timed
        clean = self._validated.get(repeat)
        if clean is None:
            clean = validate_event_payload(AssuranceEventType.OBSERVATION_RECORDED, payload)
            self._validated[repeat] = clean
            return clean
        if not timed:
            return dict(clean)
        _validate_value(payload["observed_at"], key="observed_at")
        return {**clean, "observed_at": _normalized_time("observed_at", payload["observed_at"])}


def _window_payload(
    kind: AssuranceEventType,
    payload: Mapping[str, Any],
    fields: frozenset[str],
) -> dict[str, Any]:
    """Check the exact fields of a payload that covers a span of time, and that span."""
    normalized = dict(payload)
    missing = sorted(fields - set(normalized))
    if missing:
        raise ValueError(
            f"{kind.value} payload is missing required fields: " + ", ".join(missing)
        )
    unexpected = sorted(set(normalized) - fields)
    if unexpected:
        raise EvidencePrivacyError(
            f"{kind.value} payload contains unapproved metadata: " + ", ".join(unexpected)
        )
    started = parse_time(normalized["window_started_at"])
    ended = parse_time(normalized["window_ended_at"])
    if started is None or ended is None:
        raise ValueError(f"{kind.value} window timestamps must include a valid timezone")
    if started > ended:
        raise ValueError(f"{kind.value} window starts after it ends")
    normalized["window_started_at"] = format_time(started)
    normalized["window_ended_at"] = format_time(ended)
    return normalized


def _journal_summary(
    kind: AssuranceEventType,
    payload: Mapping[str, Any],
    fields: frozenset[str],
) -> dict[str, Any]:
    """The fields every sealed journal states: its window, its root and how many results it held."""
    normalized = _window_payload(kind, payload, fields)
    if not is_sha256(normalized["heartbeat_root"]):
        raise EvidencePrivacyError("heartbeat_root must be a lowercase SHA-256 digest")
    count = normalized["evaluation_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("evaluation_count must be a positive integer")
    return normalized


def _bounded_payload(normalized: dict[str, Any]) -> dict[str, Any]:
    if len(_encoded(normalized)) > MAX_EVENT_PAYLOAD_BYTES:
        raise EvidencePrivacyError("assurance event payload exceeds the content-free bound")
    return normalized


def _encoded(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _validate_seal_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Each check's last evaluation in a sealed journal, as [health id, scope, evaluated, observed].

    ``observations_digest`` covers the observations those evaluations repeated; see
    :func:`sealed_observations_digest`. A check with a later permanent record is not listed.
    """
    normalized = _journal_summary(AssuranceEventType.OBSERVATION_SEALED, payload, _SEAL_FIELDS)
    if not is_sha256(normalized["observations_digest"]):
        raise EvidencePrivacyError("observations_digest must be a lowercase SHA-256 digest")
    raw = normalized["evaluations"]
    if not isinstance(raw, list | tuple) or len(raw) > _MAX_SUMMARIZED_CHECKS:
        raise ValueError("sealed evaluations must be a bounded list")
    evaluations: list[list[Any]] = []
    for item in raw:
        if not isinstance(item, list | tuple) or len(item) != 4:
            raise ValueError("sealed evaluation is malformed")
        health_id, scope_ref, evaluated_at, observed_at = item
        evaluations.append([
            validate_opaque_ref(health_id, field="health_id"),
            validate_scope_ref(scope_ref),
            _normalized_time("evaluated_at", evaluated_at),
            None if observed_at is None else _normalized_time("observed_at", observed_at),
        ])
    identities = [tuple(item[:2]) for item in evaluations]
    if identities != sorted(set(identities)):
        raise ValueError("sealed evaluations must name each health scope once, in order")
    if normalized["evaluation_count"] < len(evaluations):
        raise ValueError("evaluation_count is smaller than its evaluation summary")
    normalized["evaluations"] = evaluations
    return _bounded_payload(normalized)


def sealed_observations_digest(observations: Iterable[tuple[str, str, Mapping[str, Any]]]) -> str:
    """One digest for what a seal vouches for: (scope, evaluated at, observation), in the seal's order."""
    return hashlib.sha256(_encoded([list(item) for item in observations])).hexdigest()


def _validate_resumed_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """A gap nothing watched, and the checks whose first result after it repeated the one before."""
    normalized = _window_payload(AssuranceEventType.MONITOR_RESUMED, payload, _RESUMED_FIELDS)
    raw = normalized["health_ids"]
    if not isinstance(raw, list | tuple) or not 0 < len(raw) <= _MAX_SUMMARIZED_CHECKS:
        raise ValueError("resumed health ids must be a bounded non-empty list")
    health_ids = [validate_opaque_ref(item, field="health_id") for item in raw]
    if health_ids != sorted(set(health_ids)):
        raise ValueError("resumed health ids must be distinct and in order")
    normalized["health_ids"] = health_ids
    return _bounded_payload(normalized)


def _validate_heartbeat_payload(
    payload: Mapping[str, Any],
    repeats: RepeatedObservations | None,
) -> dict[str, Any]:
    normalized = _journal_summary(AssuranceEventType.OBSERVATION_HEARTBEAT, payload, _HEARTBEAT_FIELDS)
    raw_observations = normalized["observations"]
    if (
        not isinstance(raw_observations, list | tuple)
        or not raw_observations
        or len(raw_observations) > _MAX_SUMMARIZED_CHECKS
    ):
        raise ValueError("heartbeat observations must be a bounded non-empty list")
    observations: list[dict[str, Any]] = []
    identities: set[tuple[str, str]] = set()
    for item in raw_observations:
        if not isinstance(item, Mapping) or set(item) != {
            "scope_ref",
            "evaluated_at",
            "observation",
        }:
            raise ValueError("heartbeat observation envelope is malformed")
        scope_ref = validate_scope_ref(item["scope_ref"])
        evaluated_at = parse_time(item["evaluated_at"])
        if evaluated_at is None:
            raise ValueError(
                "heartbeat observation evaluated_at must include a valid timezone"
            )
        observation = (
            validate_event_payload(AssuranceEventType.OBSERVATION_RECORDED, item["observation"])
            if repeats is None
            else repeats.validate(item["observation"])
        )
        identity = (str(observation["health_id"]), scope_ref)
        if identity in identities:
            raise ValueError("heartbeat contains duplicate health scope")
        identities.add(identity)
        observations.append(
            {
                "scope_ref": scope_ref,
                "evaluated_at": format_time(evaluated_at),
                "observation": observation,
            }
        )
    if normalized["evaluation_count"] < len(observations):
        raise ValueError("evaluation_count is smaller than its observation summary")
    normalized["observations"] = observations
    # Every field and envelope key is fixed and validated above, and each
    # observation passed the full content walk, so none is repeated here.
    return _bounded_payload(normalized)


def validate_event_payload(
    event_type: AssuranceEventType | str,
    payload: Mapping[str, Any],
    *,
    repeats: RepeatedObservations | None = None,
) -> dict[str, Any]:
    kind = AssuranceEventType(event_type)
    if not isinstance(payload, Mapping):
        raise TypeError("assurance event payload must be a mapping")
    if kind is AssuranceEventType.OBSERVATION_HEARTBEAT:
        return _validate_heartbeat_payload(payload, repeats)
    if kind is AssuranceEventType.OBSERVATION_SEALED:
        return _validate_seal_payload(payload)
    if kind is AssuranceEventType.MONITOR_RESUMED:
        return _validate_resumed_payload(payload)
    normalized = dict(payload)
    missing = sorted(_required_fields(kind) - set(normalized))
    if missing:
        raise ValueError(
            f"{kind.value} payload is missing required fields: {', '.join(missing)}"
        )
    unexpected = sorted(set(normalized) - _allowed_fields(kind))
    if unexpected:
        raise EvidencePrivacyError(
            f"{kind.value} payload contains unapproved metadata: {', '.join(unexpected)}"
        )
    _validate_value(normalized)
    for key, value in normalized.items():
        if key in _REFERENCE_FIELDS:
            validate_opaque_ref(value, field=key)
        elif key in _DIGEST_FIELDS:
            if not is_sha256(value):
                raise EvidencePrivacyError(f"{key} must be a lowercase SHA-256 digest")
        elif key in _TIMESTAMP_FIELDS:
            normalized[key] = _normalized_time(key, value)
        elif key in _INTEGER_FIELDS:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} must be a non-negative integer")
        elif key in _VERSION_FIELDS:
            if not isinstance(value, str) or not _VERSION.fullmatch(value):
                raise ValueError(f"{key} must be a normalized version token")
        elif key in _COUNTER_FIELDS:
            if not isinstance(value, Mapping):
                raise ValueError(f"{key} must be a counter mapping")
            for counter, count in value.items():
                validate_opaque_ref(counter, field=f"{key} key")
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise ValueError(f"{key} values must be non-negative integers")
    if kind is AssuranceEventType.BREACH_OPENED and normalized["state"] != "open":
        raise ValueError("breach.opened state must be open")
    if kind is AssuranceEventType.BREACH_CLOSED and normalized["state"] != "closed":
        raise ValueError("breach.closed state must be closed")
    return _bounded_payload(normalized)


def observation_facts(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return the durable health facts that distinguish a new observation.

    ``observed_at`` may advance while every health fact stays unchanged; that
    is the only observation field eligible for the bounded heartbeat journal.
    """
    clean = validate_event_payload(
        AssuranceEventType.OBSERVATION_RECORDED,
        payload,
    )
    clean.pop("observed_at", None)
    return clean


def validate_scope_ref(scope_ref: str) -> str:
    if not isinstance(scope_ref, str) or not _SCOPE_REF.fullmatch(scope_ref):
        raise EvidencePrivacyError("scope_ref must be an opaque normalized reference")
    return scope_ref


def validate_opaque_ref(value: str, *, field: str) -> str:
    if not isinstance(value, str) or not _OPAQUE_REF.fullmatch(value):
        raise EvidencePrivacyError(f"{field} must be an opaque normalized reference")
    return value


@dataclass(frozen=True, slots=True)
class AssuranceLedgerEvent:
    sequence: int
    event_id: str
    schema_version: int
    event_type: AssuranceEventType
    timestamp: str
    correlation_id: str
    scope_ref: str
    payload: dict[str, Any]
    prev_hash: str
    event_hash: str


__all__ = [
    "AssuranceEventFamily",
    "AssuranceEventType",
    "AssuranceLedgerEvent",
    "EVENT_SCHEMA_VERSION",
    "EvidencePrivacyError",
    "MAX_EVENT_PAYLOAD_BYTES",
    "RepeatedObservations",
    "event_family",
    "observation_facts",
    "sealed_observations_digest",
    "validate_event_payload",
    "validate_opaque_ref",
    "validate_scope_ref",
]
