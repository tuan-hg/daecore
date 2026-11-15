"""The citations a correction's replacement carries over from its targets.

A correction that names no citations gives its replacement the targets' body
citations that still hold, each with the binding it was made with. This module
decides which ones carry, and why each other one does not; the correction
writes them in its own commit.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from daecore.memory.records.citations import (
    CITATIONS_PER_RECORD_MAX,
    cites_document,
    rebind_citation_entry,
)
from daecore.memory.records.schema import MemoryRecord

# A citation as a target holds it, and the same citation rebound to the replacement.
_Candidate = tuple[dict[str, Any], dict[str, Any]]

# Why a target's citation does not carry, in the order a citation is judged; the first that applies is given.
CITES_RETIRED_MEMORY = 'cites_retired_memory'
CITES_REPLACEMENT = 'cites_replacement'
QUOTE_NOT_IN_NEW_TEXT = 'quote_not_in_new_text'
STALE = 'stale'
OVER_LIMIT = 'over_limit'
DROP_REASONS = (CITES_RETIRED_MEMORY, CITES_REPLACEMENT, QUOTE_NOT_IN_NEW_TEXT, STALE, OVER_LIMIT)


@dataclass(frozen=True)
class CarriedCitations:
    """What a replacement takes from its targets: the rebound ``entries`` it gains, in the targets'
    order; the cited ids ``carried``, each once and in that order; and ``dropped``, each citation not
    carried as its cited ``target_id`` and ``reason``, each pair once and in that order."""

    entries: list[dict[str, Any]]
    carried: list[str]
    dropped: list[dict[str, str]]


def _memory_citation_status(entry: dict[str, Any], get_record: Callable[[str], Any]) -> str:
    """A cited owned memory's status for the revision the citation bound."""
    cited = get_record(entry['target_id'])
    binding = entry['target_binding']
    if cited is None or not cited.is_current or str(cited.incarnation_id) != binding['incarnation_id']:
        return 'stale'
    return 'current' if binding['content_revision'] == str(cited.correction_revision_identity) else 'modified'


def _next_citation_batch(pending: list[int], candidates: list[_Candidate], room: int) -> tuple[list[int], list[int]]:
    """The candidates to judge now and those that wait: what fits, one per edge."""
    batch, edges, deferred = [], set(), []
    for index in pending:
        edge = candidates[index][1]['edge_id']
        if len(batch) < room and edge not in edges:
            batch.append(index)
            edges.add(edge)
        else:
            deferred.append(index)
    return batch, deferred


def _unstale_citations(
    batch: list[int],
    candidates: list[_Candidate],
    *,
    get_record: Callable[[str], Any],
    judge_documents: Callable[[list[dict[str, Any]]], list[str | None]],
) -> list[int]:
    """The batch's citations that are not stale."""
    documents = [candidates[index][0] for index in batch if cites_document(candidates[index][0])]
    statuses = judge_documents(documents) if documents else []
    judged = dict(zip((entry['edge_id'] for entry in documents), statuses, strict=True))

    def status(entry: dict[str, Any]) -> str | None:
        return judged[entry['edge_id']] if cites_document(entry) else _memory_citation_status(entry, get_record)

    return [index for index in batch if status(candidates[index][0]) != 'stale']


def _kept_citations(
    pending: list[int],
    candidates: list[_Candidate],
    held: set[str],
    room: int,
    *,
    get_record: Callable[[str], Any],
    judge_documents: Callable[[list[dict[str, Any]]], list[str | None]],
) -> tuple[dict[int, dict[str, Any]], set[int]]:
    """The candidates that carry, by index, judged in batches no larger than the room left, and those
    judged stale.

    Each kept citation adds its edge to ``held``. A stale one frees its slot,
    and the next citation of the same words, for the next batch.
    """
    kept: dict[int, dict[str, Any]] = {}
    stale: set[int] = set()
    while pending and len(kept) < room:
        batch, pending = _next_citation_batch(pending, candidates, room - len(kept))
        current = _unstale_citations(batch, candidates, get_record=get_record, judge_documents=judge_documents)
        stale.update(set(batch) - set(current))
        for index in current:
            kept[index] = candidates[index][1]
            held.add(kept[index]['edge_id'])
        pending = [index for index in pending if candidates[index][1]['edge_id'] not in held]
    return kept, stale


def carried_citations(
    winner: MemoryRecord,
    targets: list[MemoryRecord],
    *,
    retired: frozenset[str],
    get_record: Callable[[str], Any],
    judge_documents: Callable[[list[dict[str, Any]]], list[str | None]],
) -> CarriedCitations:
    """The targets' body citations the winner takes when the agent names none, and why each other one
    does not carry.

    The fresh targets are read under the commit lock, and each citation keeps
    the binding it was made with, so one whose target has changed since still
    reads ``modified``. Each citation not carried gets the first reason that
    applies, in ``DROP_REASONS`` order: it cites a record the correction
    retires (``retired``) or the winner itself; it is bound to quoted words the
    winner's text does not hold exactly once, judged without a read; it is
    stale; or the winner has no room left for it. One that would become an
    edge the winner already holds, such as another occurrence of a section it
    cites, adds nothing and never replaces the winner's own binding. Citations
    of the same words from two targets share one edge, which the first one
    kept takes: a stale one never shuts out a still-current one that follows
    it. ``judge_documents`` judges document citations in batches no larger
    than the room left. A stale one frees its slot for the next batch, so a
    merge whose targets carry many stale document citations can judge each of
    them under the lock, at most 32 per target. A failed judgement refuses the
    whole correction rather than dropping evidence.
    """
    # The edge the winner would hold decides a duplicate, its own edges first;
    # a target's citation takes its edge only once it is kept.
    held = {entry['edge_id'] for entry in winner.citations}
    candidates: list[_Candidate] = []
    # Each target citation in target order: the reason it cannot carry, or its candidate index.
    judged: list[tuple[dict[str, Any], str | int]] = []
    for entry in (entry for target in targets for entry in target.citations):
        if entry['target_id'] in retired:
            judged.append((entry, CITES_RETIRED_MEMORY))
        elif entry['target_id'] == winner.id:
            judged.append((entry, CITES_REPLACEMENT))
        elif (rebound := rebind_citation_entry(entry, source_record=winner)) is None:
            judged.append((entry, QUOTE_NOT_IN_NEW_TEXT))
        elif rebound['edge_id'] not in held:
            judged.append((entry, len(candidates)))
            candidates.append((entry, rebound))
    kept, stale = _kept_citations(list(range(len(candidates))), candidates, held,
                                  CITATIONS_PER_RECORD_MAX - len(winner.citations),
                                  get_record=get_record, judge_documents=judge_documents)
    # Candidate order is target order; a citation kept in a later batch keeps its place.
    entries = [kept[index] for index in sorted(kept)]
    dropped: dict[tuple[str, str], None] = {}
    for entry, outcome in judged:
        if isinstance(outcome, int):
            # A citation whose edge another target's kept citation took was carried, not dropped.
            if outcome in kept or candidates[outcome][1]['edge_id'] in held:
                continue
            outcome = STALE if outcome in stale else OVER_LIMIT
        dropped[entry['target_id'], outcome] = None
    return CarriedCitations(entries, list(dict.fromkeys(entry['target_id'] for entry in entries)),
                            [{'target_id': target_id, 'reason': reason} for target_id, reason in dropped])


__all__ = ['DROP_REASONS', 'CarriedCitations', 'carried_citations']
