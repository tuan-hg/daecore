"""Canonical history and lifecycle credit for an exact written recall response."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from daecore.memory.records.lifecycle import LIFECYCLE_CREDIT_RANK_MAX
from daecore.retrieval.presentation import evidence_reference
from daecore.time_utils import format_time, utc_now


@dataclass(frozen=True)
class ReturnedRecall:
    response_id: str
    focus: str | None
    requester: str | None
    retrieval_identity: str | None
    links: tuple[dict[str, Any], ...]


def credit_eligible(atom: dict[str, Any], rank: int) -> bool:
    """The item-level rule for durable return credit; presentation never grants it."""
    return (atom.get('kind') == 'owned_memory' and 1 <= rank <= LIFECYCLE_CREDIT_RANK_MAX
            and atom.get('selection_confident') is True)


def returned_links(bundle: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """Keep the final visible order, including non-creditable source links.

    Each link keeps the rank the composer gave its item, so a cursor page's
    results stay at the ranks they were shown at, from 21, and earn no credit.
    """
    return tuple(
        {
            "memory_id": evidence_reference(atom),
            "revision_identity": atom.get("revision_identity"),
            "incarnation_id": atom.get("incarnation_id"),
            "kind": atom.get("kind", "source_projection"),
            "final_rank": atom["rank"],
            "score_kind": atom.get("score_kind"),
            "lifecycle_credit": credit_eligible(atom, atom["rank"]),
        }
        for atom in bundle.get("items") or ()
    )


def record_written(recalled: ReturnedRecall, serving) -> None:
    """Best-effort canonical write after transport success, never agent-use proof."""
    from daecore.daemon.quiescence import background_mutation_unit

    outcome, credited = "unavailable", 0
    try:


        with serving.request(), background_mutation_unit("recall-return") as admitted:
            if admitted:
                at = utc_now()
                occurrence = {
                    "schema_version": 1,
                    "occurrence_id": "occ_" + recalled.response_id.removeprefix("resp_"),
                    "created_at": format_time(at),
                    "focus": recalled.focus,
                    "requester": recalled.requester,
                    "retrieval_identity": recalled.retrieval_identity,
                }
                result = record_against_current_corpus(
                    store=serving.memory_store(),
                    index_path=serving.config().index_path,
                    response_id=recalled.response_id,
                    occurrence=occurrence,
                    links=list(recalled.links),
                    now=at,
                )
                outcome, credited = result["outcome"], len(result["credited"])
    except Exception:  # noqa: BLE001 - credit cannot retract a written response; the event below records it
        pass
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            "recall_return",
            "warn" if outcome == "unavailable" else "info",
            outcome=outcome,
            credited=credited,
        )
    except Exception:  # noqa: BLE001 - telemetry cannot break a completed response
        pass


def record_against_current_corpus(
    *,
    store,
    index_path,
    response_id: str,
    occurrence: dict,
    links: list[dict],
    now,
):
    """Serialize source-link recording with withdrawal and generation publication."""
    from daecore.evidence_identity import EvidenceKind, parse_canonical

    source_ids = tuple(
        dict.fromkeys(
            str(link["memory_id"])
            for link in links
            if parse_canonical(link["memory_id"]).kind is EvidenceKind.CORPUS
        )
    )
    if not source_ids:
        return store.record_return(
            response_id=response_id, occurrence=occurrence, links=links, now=now
        )
    from daecore.storage.index import connections
    from daecore.storage.index import generations as gens

    with gens.generation_lease(index_path):
        if not gens.index_exists(index_path):
            raise RuntimeError("cannot record source return without a current index generation")
        conn = connections.open_db_readonly(index_path, allow_wal=True, require_current_schema=True)
        try:
            placeholders = ",".join("?" for _ in source_ids)
            present = {
                str(row["id"])
                for row in conn.execute(
                    f"SELECT id FROM chunks WHERE memory_id IS NULL AND id IN ({placeholders})",
                    source_ids,
                )
            }
        finally:
            conn.close()
        return store.record_return(
            response_id=response_id,
            occurrence=occurrence,
            links=links,
            withdrawn_source_ids=set(source_ids) - present,
            now=now,
        )
