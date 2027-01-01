"""Document citations without a quote.

Every write refuses a new one, yet a memory can still hold one: saved before
quotes were required, or brought back by an undo, a restore or a correction's
carry-over. These fixtures build one from the public locator and edge
functions the binder uses, so tests can check what reads, judges, carries and
moves such citations.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from daecore.documents.locators import locate_citation
from daecore.memory.citation_resolution import CitationTargets
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citation_changes import apply_citation_delta
from daecore.memory.records.citations import CitationInput, CitationTarget, edge_identity
from daecore.time_utils import format_time
from tests._helpers.memory_state import append_historical_events, set_exact_record_state


def citation_target(reference: str, *, store: Any, corpus_resolver: Any | None) -> CitationTarget:
    """The current target a cited id names."""
    return CitationTargets(store, corpus_resolver).resolve(CitationInput(reference))


def citation_entry(*, source_record: Any, target: CitationTarget, now: Any, target_quote: str | None = None) -> dict:
    """One body citation of a document ``target``, bound as the binder binds it, with no quote required."""
    document = target.document
    locator = locate_citation(document.outline, scope=document.scope, path=document.path, quote=target_quote,
                              entry=document.entry, passage=document.passage, runs=document.runs)
    bound = CitationTarget(id=target.id, content=target.content, binding=locator.to_binding())
    return {
        'edge_id': edge_identity(source_id=source_record.id, source_incarnation_id=str(source_record.incarnation_id),
                                 target=bound, source_quote=None, target_quote=locator.quote),
        'target_id': bound.id,
        'target_binding': dict(bound.binding),
        'source_quote': None,
        'source_span': None,
        'target_quote': locator.quote,
        'target_span': list(locator.span) if locator.span is not None else None,
        'at': format_time(now),
    }


def store_unquoted_citations(store: Any, record_id: str, targets: Iterable[CitationTarget], *, now: Any) -> Any:
    """Give a stored memory an unquoted citation of each target, with the history a write records."""
    record = store.get(record_id)
    event = apply_citation_delta(
        record, operation='update', now=now, author=MemoryAuthor(client=None, model=None, session=None),
        added=[citation_entry(source_record=record, target=target, now=now) for target in targets],
    )
    set_exact_record_state(store, [record])
    append_historical_events(store, [event])
    return store.get(record_id)


__all__ = ['citation_entry', 'citation_target', 'store_unquoted_citations']
