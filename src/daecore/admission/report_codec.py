"""Content-free serialization for durable admission decision receipts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_VERDICTS = frozenset({"admit", "reject", "unsure"})
_STAGES = frozenset({"stage1", "stage2", "stage3", "fail-open", "extraction"})


def _required_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"admission receipt {name} must be non-empty text")
    return value


def _optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _required_text(value, name)


def _sha256(value: object, name: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    text = _required_text(value, name)
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError(f"admission receipt {name} must be a lowercase SHA-256")
    return text


def _nonnegative_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"admission receipt {name} must be a non-negative integer")
    return value


def _verdict_payload(verdict: Any) -> dict[str, object]:
    return {
        "rel_path": verdict.rel_path,
        "verdict": verdict.verdict,
        "stage": verdict.stage,
        "reason": verdict.reason,
        "confidence": verdict.confidence,
        "discovered_by": verdict.discovered_by,
    }


def _verdict_from_payload(payload: object):
    from daecore.admission.cascade import FileVerdict

    if not isinstance(payload, Mapping):
        raise ValueError("admission receipt verdict must be an object")
    verdict = _required_text(payload.get("verdict"), "verdict")
    stage = _required_text(payload.get("stage"), "stage")
    if verdict not in _VERDICTS or stage not in _STAGES:
        raise ValueError("admission receipt verdict metadata is invalid")
    confidence = payload.get("confidence")
    if confidence is not None and (
        not isinstance(confidence, int | float)
        or isinstance(confidence, bool)
        or not math.isfinite(float(confidence))
    ):
        raise ValueError("admission receipt confidence must be finite")
    return FileVerdict(
        rel_path=_required_text(payload.get("rel_path"), "verdict path"),
        verdict=verdict,
        stage=stage,
        reason=_required_text(payload.get("reason"), "verdict reason"),
        confidence=float(confidence) if confidence is not None else None,
        discovered_by=_optional_text(payload.get("discovered_by"), "discovery lane"),
    )


def _inventory_payload(inventory: Any | None) -> dict[str, object] | None:
    if inventory is None:
        return None
    return {
        "complete": inventory.complete,
        "error": inventory.error,
        "ignore_sha256": inventory.ignore_sha256,
        "directories_seen": inventory.directories_seen,
        "files_seen": inventory.files_seen,
        "candidates": [
            {"path": item.rel_path, "sha256": item.sha256}
            for item in inventory.candidates
        ],
        "ignore_files": [
            {"path": path, "in_tree": in_tree, "sha256": digest}
            for path, in_tree, digest in inventory.ignore_files
        ],
    }


def _ignore_files_from_payload(payload: object) -> tuple[tuple[str, bool, str | None], ...]:
    if payload is None:
        return ()
    if not isinstance(payload, list):
        raise ValueError("admission receipt ignore files must be a list")
    restored = []
    for item in payload:
        if not isinstance(item, Mapping) or not isinstance(item.get("in_tree"), bool):
            raise ValueError("admission receipt ignore file is invalid")
        restored.append((
            _required_text(item.get("path"), "ignore file path"),
            item["in_tree"],
            _sha256(item.get("sha256"), "ignore file hash", optional=True),
        ))
    if len({path for path, _in_tree, _digest in restored}) != len(restored):
        raise ValueError("admission receipt ignore files are duplicated")
    return tuple(restored)


def _inventory_from_payload(payload: object):
    if payload is None:
        return None
    from daecore.admission.discovery import CandidateFingerprint, DiscoveryInventory

    if not isinstance(payload, Mapping):
        raise ValueError("admission receipt inventory must be an object")
    complete = payload.get("complete")
    candidates = payload.get("candidates")
    if not isinstance(complete, bool) or not isinstance(candidates, list):
        raise ValueError("admission receipt inventory metadata is invalid")
    restored = tuple(
        CandidateFingerprint(
            rel_path=_required_text(item.get("path"), "candidate path"),
            sha256=str(_sha256(item.get("sha256"), "candidate hash")),
        )
        for item in candidates
        if isinstance(item, Mapping)
    )
    if len(restored) != len(candidates) or len({item.rel_path for item in restored}) != len(restored):
        raise ValueError("admission receipt candidates are invalid or duplicated")
    return DiscoveryInventory(
        candidates=restored,
        ignore_sha256=_sha256(
            payload.get("ignore_sha256"), "ignore hash", optional=True
        ),
        complete=complete,
        error=_optional_text(payload.get("error"), "inventory error"),
        directories_seen=_nonnegative_int(
            payload.get("directories_seen", 0), "directories seen"
        ),
        files_seen=_nonnegative_int(payload.get("files_seen", 0), "files seen"),
        ignore_files=_ignore_files_from_payload(payload.get("ignore_files")),
    )


def report_to_payload(report: Any | None) -> dict[str, object] | None:
    """Serialize decision evidence without source contents or temporary paths."""

    if report is None:
        return None
    return {
        "admitted": [_verdict_payload(item) for item in report.admitted],
        "rejected": [_verdict_payload(item) for item in report.rejected],
        "unsure": [_verdict_payload(item) for item in report.unsure],
        "walker_excluded": [
            {"rel_path": item.rel_path, "reason": item.reason}
            for item in report.walker_excluded
        ],
        "discovery_inventory": _inventory_payload(report.discovery_inventory),
        "prototype_fingerprint": report.prototype_fingerprint,
        "embedder_fingerprint": report.embedder_fingerprint,
        "student_fingerprint": report.student_fingerprint,
        "student_error": report.student_error,
    }


def inventory_to_payload(inventory: Any | None) -> dict[str, object] | None:
    """Serialize a discovery inventory for a larger hash-bound envelope."""

    return _inventory_payload(inventory)


def inventory_from_payload(payload: object):
    """Validate and restore a discovery inventory."""

    return _inventory_from_payload(payload)


def report_from_payload(payload: object, *, root: Path):
    """Validate and restore one content-free admission decision receipt."""

    from daecore.admission.cascade import AdmissionReport
    from daecore.admission.discovery import ExcludedPath

    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise ValueError("admission receipt must be an object")
    buckets: dict[str, tuple] = {}
    for name in ("admitted", "rejected", "unsure"):
        rows = payload.get(name)
        if not isinstance(rows, list):
            raise ValueError(f"admission receipt {name} must be a list")
        buckets[name] = tuple(_verdict_from_payload(row) for row in rows)
    excluded = payload.get("walker_excluded")
    if not isinstance(excluded, list):
        raise ValueError("admission receipt walker exclusions must be a list")
    walker_excluded = tuple(
        ExcludedPath(
            rel_path=_required_text(item.get("rel_path"), "excluded path"),
            reason=_required_text(item.get("reason"), "exclusion reason"),
        )
        for item in excluded
        if isinstance(item, Mapping)
    )
    if len(walker_excluded) != len(excluded):
        raise ValueError("admission receipt walker exclusions are invalid")
    admitted_paths = {item.rel_path for item in buckets["admitted"]}
    if not {item.rel_path for item in buckets["unsure"]} <= admitted_paths:
        raise ValueError("flagged admission rows must also be admitted")
    if admitted_paths & {item.rel_path for item in buckets["rejected"]}:
        raise ValueError("admission receipt contains contradictory verdicts")
    inventory = _inventory_from_payload(payload.get("discovery_inventory"))
    return AdmissionReport(
        root=Path(root),
        admitted=buckets["admitted"],
        rejected=buckets["rejected"],
        unsure=buckets["unsure"],
        walker_excluded=walker_excluded,
        discovery_inventory=inventory,
        content_snapshot_store=None,
        prototype_fingerprint=_optional_text(
            payload.get("prototype_fingerprint"), "prototype fingerprint"
        ),
        embedder_fingerprint=_optional_text(
            payload.get("embedder_fingerprint"), "embedder fingerprint"
        ),
        student_fingerprint=_optional_text(
            payload.get("student_fingerprint"), "student fingerprint"
        ),
        student_error=_optional_text(payload.get("student_error"), "student error"),
    )


__all__ = [
    "inventory_from_payload",
    "inventory_to_payload",
    "report_from_payload",
    "report_to_payload",
]
