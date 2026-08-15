"""Deterministic discovery and admission for the guided repair inbox."""
from __future__ import annotations

import json
from typing import Any

from daecore.assurance.ledger import LedgerIntegrityError
from daecore.assurance.repair.contracts import RepairClassification
from daecore.assurance.repair.engine import RepairEngine, RepairSource, RepairWork
from daecore.assurance.repair.registry import RepairRegistry
from daecore.doctor.repair.contracts import RepairCandidate


class RepairInbox:
    def __init__(self, ledger, registry: RepairRegistry, engine: RepairEngine) -> None:
        self._ledger = ledger
        self._registry = registry
        self._engine = engine

    def candidates(self, *, limit: int = 256) -> tuple[RepairCandidate, ...]:
        candidates: list[tuple[int, RepairCandidate]] = []
        for finding in self._ledger.active_findings(limit=limit):
            payload = self._payload(finding)
            issue_key = str(finding["issue_key"])
            occurrence_id = str(finding["occurrence_id"])
            scope_ref = str(finding["scope_ref"])
            health_id = str(finding["health_id"])
            reason_code = payload.get("reason_code")
            if reason_code is not None:
                reason_code = str(reason_code)
            existing = {
                str(row["recipe_id"]): str(row["work_id"])
                for row in self._ledger.repairs_for_occurrence(
                    occurrence_id,
                    scope_ref,
                )
            }
            for binding in self._registry.matching(
                issue_key=issue_key,
                health_id=health_id,
                reason_code=reason_code,
                scope_ref=scope_ref,
            ):
                if (
                    binding.recipe.classification
                    is RepairClassification.AUTOMATIC_SAFE
                ):
                    continue
                candidates.append(
                    (
                        int(finding["last_event_sequence"]),
                        RepairCandidate(
                            binding,
                            issue_key,
                            occurrence_id,
                            scope_ref,
                            reason_code,
                            existing.get(binding.recipe.recipe_id),
                        ),
                    )
                )
        return tuple(
            candidate
            for _sequence, candidate in sorted(
                candidates,
                key=lambda item: (
                    item[0],
                    item[1].binding.recipe.recipe_id,
                    item[1].scope_ref,
                ),
            )
        )

    def active_work(self, *, limit: int = 256) -> tuple[RepairWork, ...]:
        return self._engine.list_active_work(limit=limit)

    def work(self, work_id: str) -> RepairWork:
        return self._engine.get(work_id)

    def recipe(self, recipe_id: str):
        return self._registry.require(recipe_id).recipe

    def admit(self, candidate: RepairCandidate) -> RepairWork:
        return self._engine.admit(
            candidate.binding.recipe.recipe_id,
            issue_key=candidate.issue_key,
            occurrence_id=candidate.occurrence_id,
            scope_ref=candidate.scope_ref,
            source=RepairSource.DOCTOR,
            consent=True,
        )

    @staticmethod
    def _payload(row: dict[str, Any]) -> dict[str, Any]:
        try:
            payload = json.loads(row["payload"])
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError(
                "repair inbox finding payload is malformed"
            ) from exc
        if not isinstance(payload, dict):
            raise LedgerIntegrityError(
                "repair inbox finding payload is not an object"
            )
        return payload


__all__ = ["RepairInbox"]
