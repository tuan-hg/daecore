"""The citations a write refused, as its reply lists them, with whole citations that could replace each."""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any

from daecore.memory.citation_choices import ResolverFor, citation_choices, part_found
from daecore.memory.citation_resolution import RefusedCitation
from daecore.memory.records.citations import CitationInput
from daecore.server.packets import CitationChoice, RefusedCitationItem
from daecore.server.rendering import EVIDENCE_LINE

logger = logging.getLogger(__name__)

CHOICES_SHOWN = 8
"""The most for one citation: in a recorded run, most repeated quotes stood under five or six headings."""
CHOICES_BYTES = 6_000
"""The most one reply spends on choices, shared evenly among its refused citations."""
CHOICES_SECONDS = 2.0
"""How long one reply looks for them."""

_REPAIR = ('Nothing was written. Fix every citation in `citations_refused`, then send the call again: copy whole the one of '
           'its `choices` that your claim rests on, or do what its message says.')
_REPAIR_EDIT = f'{_REPAIR} A choice with an `edge_id` goes in `edit`.'
_SAVED_WITHOUT = 'The memory is saved without the citations in `citations_refused`. Repair them in one call (add model): '
_ADD_REPAIRED = (f'{_SAVED_WITHOUT}for each, copy whole into `add` the one of its `choices` that the claim rests on, or do what '
                 'its message says. Leave out any that does not support the claim.')
_ADD_REPLAYED = (f'{_SAVED_WITHOUT}add each again as its `code` asks. This repeat of the reply holds no `choices`, but a refusal '
                 'of that call does.')


@dataclass(frozen=True)
class RefusedCitations:
    """The citations one write could not make, and how its request looks a citation up."""

    refused: tuple[RefusedCitation, ...]
    resolver_for: ResolverFor

    def items(self) -> list[RefusedCitationItem]:
        """Each citation as the reply names it before anything that could repair it is sought."""
        return [{'citation': one.item.entry or '', 'code': one.error.code, 'message': str(one.error)}
                for one in self.refused]


def offer_repairs(packet: dict[str, Any], found: RefusedCitations | None) -> None:
    """Complete a reply that names refused citations, once its write has let go of the store, so that no other write waits
    for the search. A replayed save has ``found`` none, and names them by place and code alone."""
    items = packet['citations_refused']
    if offered := found is not None and _offer_choices(items, found):
        packet['evidence_policy'] = EVIDENCE_LINE
    if not packet['ok']:
        if found is not None and (offered or len(items) > 1):
            packet['action'] = _REPAIR_EDIT if any(one.edge_id for one in found.refused) else _REPAIR
    elif packet['retry']['result_availability'] == 'unchanged':
        # A memory that changed since may already hold this very repair.
        packet['next'] = [{'tool': 'update_citations',
                           'arguments': {'id': packet['id'], 'memory_revision': packet['memory_revision']},
                           'reason': _ADD_REPLAYED if found is None else _ADD_REPAIRED}]


def _offer_choices(items: Sequence[RefusedCitationItem], found: RefusedCitations) -> bool:
    """Add to each item what could repair its citation, while there is time. Whether any holds words of a file."""
    end, room = time.perf_counter() + CHOICES_SECONDS, CHOICES_BYTES // max(1, len(items))
    try:
        for item, one in zip(items, found.refused, strict=True):
            if time.perf_counter() > end:
                break
            if (part := part_found(one, until=end)) is not None:
                item['part_found'] = part
            if choices := _choices(one, found.resolver_for, room=room, end=end):
                item['choices'] = choices
    except Exception:  # noqa: BLE001 - the refusal stands without them
        logger.warning('choices for a refused citation could not be found', exc_info=True)
    return any('choices' in item for item in items)


def _choices(one: RefusedCitation, resolver_for: ResolverFor, *, room: int, end: float) -> list[CitationChoice]:
    shown: list[CitationChoice] = []
    for choice in islice(citation_choices(one, resolver_for, until=end), CHOICES_SHOWN):
        shown.append(_shown(choice, one))
        room -= len(json.dumps(shown[-1], ensure_ascii=False).encode('utf-8'))
        if room < 0:
            return shown[:-1]
    return shown


def _shown(choice: CitationInput, one: RefusedCitation) -> CitationChoice:
    fields = {'edge_id': one.edge_id, 'target_id': choice.target_id, 'target_path': choice.target_path,
              'target_quote': choice.target_quote, 'source_quote': choice.source_quote}
    shown: CitationChoice = {name: value for name, value in fields.items() if value is not None}
    if one.edge_id is not None and one.item.source_quote is None and 'source_quote' not in one.item.keeps:
        shown['source_quote'] = None  # An edit keeps a quote it leaves out, so one that drops it has to say so.
    return shown


__all__ = ['RefusedCitations', 'offer_repairs']
