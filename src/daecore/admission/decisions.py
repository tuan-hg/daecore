"""Reuse admission decisions so the model stages judge each exact input once.

A decision applies again only to the same source bytes and sample, under the
same admission policy and Stage-1 route. Across passes the decision cache holds
it; within a pass byte-identical files share one judgment. Everything else
reaches the model stages, and what they decide is kept for the next pass.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from daecore.admission.cache import (
    AdmissionCachedDecision,
    AdmissionDecisionCache,
    admission_policy_fingerprint,
    admission_route_fingerprint,
)
from daecore.admission.discovery import Candidate
from daecore.admission.prototypes import DEFAULT_SCORING_MODE, AdmissionBands
from daecore.admission.report import FileVerdict
from daecore.admission.snapshot import (
    ADMISSION_SEMANTIC_SAMPLE_GEOMETRY,
    candidate_admission_sample,
)


@dataclass(frozen=True)
class ModelDecisions:
    """What the model stages concluded, or what was concluded for them earlier."""

    verdicts: list[FileVerdict]
    flagged: set[str]
    errors: list[str]


@dataclass(frozen=True)
class DecisionMemory:
    """Where decisions are kept, under one complete admission policy."""

    policy: str
    cache: AdmissionDecisionCache


def decision_memory(
    *,
    student_fingerprint: str | None,
    prototype_fingerprint: str,
    embedder_fingerprint: str | None,
    bands: AdmissionBands,
    cache: AdmissionDecisionCache | None,
) -> DecisionMemory | None:
    """The memory for this policy; None without an identity for the student or embedder."""
    if student_fingerprint is None or not embedder_fingerprint:
        return None
    policy = admission_policy_fingerprint(
        student_fingerprint=student_fingerprint,
        prototype_fingerprint=prototype_fingerprint,
        embedder_fingerprint=embedder_fingerprint,
        sample_geometry=ADMISSION_SEMANTIC_SAMPLE_GEOMETRY,
        stage3_scoring_mode=DEFAULT_SCORING_MODE,
        admit_hi=bands.admit_hi,
        excl_lo=bands.excl_lo,
        junk_support_min=bands.junk_support_min,
    )
    return DecisionMemory(policy, cache or AdmissionDecisionCache())


def reuse_or_decide(
    candidates: Sequence[Candidate],
    stage1_reasons: Mapping[str, str],
    *,
    memory: DecisionMemory | None,
    replay: bool,
    decide: Callable[[list[Candidate]], ModelDecisions],
) -> ModelDecisions:
    """Decide every candidate, asking ``decide`` only about inputs not yet judged.

    ``decide`` receives one representative of each undecided input. Its verdicts
    and flags spread to the files that share that input, and its errors name
    them all. ``replay`` False ignores earlier decisions but still keeps new
    ones, which is how a cold pass refreshes the memory.
    """
    inputs = {candidate.rel_path: _decision_input_sha256(candidate) for candidate in candidates}
    routes = {} if memory is None else {
        rel_path: admission_route_fingerprint(memory.policy, reason)
        for rel_path, reason in stage1_reasons.items()
    }
    earlier = _earlier_decisions(candidates, inputs, routes, memory) if replay and memory is not None else {}
    replayed: list[FileVerdict] = []
    flagged: set[str] = set()
    undecided: list[Candidate] = []
    for candidate in candidates:
        decision = earlier.get((inputs[candidate.rel_path], routes.get(candidate.rel_path)))
        if decision is None:
            undecided.append(candidate)
            continue
        replayed.append(FileVerdict(
            candidate.rel_path,
            decision.verdict,
            decision.stage,
            decision.reason,
            confidence=decision.confidence,
        ))
        if decision.flagged:
            flagged.add(candidate.rel_path)

    representatives, groups = _deduplicate_model_candidates(undecided, inputs, stage1_reasons=stage1_reasons)
    fresh = decide(representatives)
    flagged |= fresh.flagged
    _expand_model_flags(flagged, groups)
    if memory is not None:
        _remember(fresh.verdicts, inputs, routes, flagged, memory)
    return ModelDecisions(
        [*replayed, *_expand_model_verdicts(fresh.verdicts, groups)],
        flagged,
        _expand_model_errors(fresh.errors, groups),
    )


def _earlier_decisions(candidates, inputs, routes, memory):
    """Read every reusable decision, one lookup per routed policy."""
    identities_by_route: dict[str, list[str]] = {}
    for candidate in candidates:
        identity = inputs[candidate.rel_path]
        if identity is not None:
            identities_by_route.setdefault(routes[candidate.rel_path], []).append(identity)
    earlier: dict[tuple[str, str], AdmissionCachedDecision] = {}
    for route, identities in identities_by_route.items():
        for identity, decision in memory.cache.lookup_many(tuple(identities), route).items():
            earlier[(identity, route)] = decision
    return earlier


def _remember(verdicts, inputs, routes, flagged, memory) -> None:
    """Keep each decision a model made with a confidence, under its exact input and route."""
    rows: list[tuple[str, str, AdmissionCachedDecision]] = []
    for verdict in verdicts:
        identity = inputs[verdict.rel_path]
        if verdict.stage not in {"stage2", "stage3"} or verdict.confidence is None or identity is None:
            continue
        rows.append((
            identity,
            routes[verdict.rel_path],
            AdmissionCachedDecision(
                verdict=verdict.verdict,
                stage=verdict.stage,
                reason=verdict.reason,
                confidence=verdict.confidence,
                flagged=verdict.rel_path in flagged,
            ),
        ))
    memory.cache.store_many(tuple(rows))


def _decision_input_sha256(candidate: Candidate) -> str | None:
    """Bind exact source bytes and the exact semantic sample seen by the gates."""

    if candidate.snapshot_sha256 is None:
        return None
    sample = candidate_admission_sample(candidate)
    if sample is None:
        return None
    payload = {
        "schema": "daecore.admission-decision-input.v1",
        "source_sha256": candidate.snapshot_sha256,
        "sample_sha256": hashlib.sha256(sample.encode("utf-8")).hexdigest(),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _deduplicate_model_candidates(
    candidates: Sequence[Candidate],
    inputs: Mapping[str, str | None],
    *,
    stage1_reasons: Mapping[str, str],
) -> tuple[list[Candidate], dict[str, tuple[Candidate, ...]]]:
    """Select one representative per exact input and Stage-1 route.

    The persistent decision cache helps later refreshes. This local grouping
    also avoids scoring byte-identical files repeatedly during their first
    workspace pass. Candidates without a verified snapshot identity or route
    remain independent.
    """

    representatives: list[Candidate] = []
    groups: dict[str, list[Candidate]] = {}
    representative_by_key: dict[tuple[str, str], Candidate] = {}
    for candidate in candidates:
        identity = inputs[candidate.rel_path]
        reason = stage1_reasons.get(candidate.rel_path)
        key = (
            (identity, reason)
            if identity is not None and isinstance(reason, str) and reason
            else None
        )
        representative = representative_by_key.get(key) if key is not None else None
        if representative is None:
            representatives.append(candidate)
            groups[candidate.rel_path] = [candidate]
            if key is not None:
                representative_by_key[key] = candidate
        else:
            groups[representative.rel_path].append(candidate)
    return representatives, {
        rel_path: tuple(group)
        for rel_path, group in groups.items()
    }


def _expand_model_verdicts(
    verdicts: Sequence[FileVerdict],
    groups: Mapping[str, Sequence[Candidate]],
) -> list[FileVerdict]:
    """Fan one representative decision back out to every matching path."""

    expanded: list[FileVerdict] = []
    for verdict in verdicts:
        group = groups.get(verdict.rel_path)
        if not group:
            expanded.append(verdict)
            continue
        expanded.extend(
            replace(verdict, rel_path=candidate.rel_path)
            for candidate in group
        )
    return expanded


def _expand_model_flags(
    flagged_paths: set[str],
    groups: Mapping[str, Sequence[Candidate]],
) -> None:
    """Apply a representative review flag to all equivalent paths."""

    representative_flags = tuple(
        rel_path for rel_path in groups if rel_path in flagged_paths
    )
    for rel_path in representative_flags:
        flagged_paths.update(candidate.rel_path for candidate in groups[rel_path])


def _expand_model_errors(
    errors: Sequence[str],
    groups: Mapping[str, Sequence[Candidate]],
) -> list[str]:
    """Retain per-path diagnostics when one equivalent sample fails."""

    expanded: list[str] = []
    for error in errors:
        rel_path, separator, detail = error.partition(": ")
        group = groups.get(rel_path)
        if not separator or not group:
            expanded.append(error)
            continue
        expanded.extend(
            f"{candidate.rel_path}: {detail}"
            for candidate in group
        )
    return expanded
