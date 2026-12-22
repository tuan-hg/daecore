"""What one update_citations call asks of a memory's citations, checked for shape before anything is read."""
from __future__ import annotations

from dataclasses import dataclass

from daecore.memory.records.citations import CitationError, CitationInput


@dataclass(frozen=True)
class CitationChanges:
    """The ids a call names are resolved under the writer lock, against the citations its memory_revision names."""

    add: tuple[CitationInput, ...]
    remove: tuple[str, ...]
    edit: tuple[tuple[str, CitationInput], ...]
    renew: tuple[str, ...]

    @property
    def targets(self) -> tuple[CitationInput, ...]:
        """The targets the call names itself."""
        return (*self.add, *(change for _edge, change in self.edit))

    def renewed_targets(self, held) -> tuple[CitationInput, ...]:
        """The sources the renewals bind again, from the citations ``held``, the memory as read before the write, keeps.
        One that names no citation here is left for the write, which refuses it after checking the revision."""
        from daecore.evidence_identity import EvidenceIdentityError, resolve
        from daecore.memory.citation_updates import renewal_sources

        entries = {entry['edge_id']: entry for entry in (held.citations if held is not None else ())}
        named = []
        for edge in self.renew:
            try:
                named.extend(renewal_sources(entries[edge if edge in entries else
                                                     resolve(edge, list(entries), operation='update_citations')]))
            except (EvidenceIdentityError, KeyError):
                continue
        return tuple(CitationInput(target) for target in dict.fromkeys(named))


def read_changes(add, remove, edit, renew) -> CitationChanges:
    from daecore.memory.records.citation_inputs import CITATION_DELTA_MAX, normalize_citation_inputs

    additions = normalize_citation_inputs(add, field='add')
    removals, renewals = _edges(remove, 'remove[{}]'), _edges(renew, 'renew[{}]')
    edits = [change if isinstance(change, dict) else {} for change in edit or []]
    replaced = _edges([change.get('edge_id') for change in edits], 'edit[{}].edge_id')
    # The new form of each edited citation is read exactly as an addition.
    changes = normalize_citation_inputs(
        [{key: value for key, value in change.items() if key != 'edge_id'} for change in edits], field='edit')
    if len(additions) + len(removals) + len(changes) + len(renewals) > CITATION_DELTA_MAX:
        raise CitationError('citation_limit',
                            f'at most {CITATION_DELTA_MAX} additions, removals, edits and renewals per request.')
    return CitationChanges(additions, removals, tuple(zip(replaced, changes, strict=True)), renewals)


def _edges(values, field: str) -> tuple[str, ...]:
    """The citation ids of one list, each written at ``field``."""
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind, require_kind

    edges = []
    for index, value in enumerate(values or []):
        try:
            edges.append(require_kind(str(value).strip(), EvidenceKind.EDGE, operation='update_citations').text)
        except EvidenceIdentityError as exc:
            raise CitationError(exc.code, f'{field.format(index)}: {exc}') from exc
    return tuple(edges)


__all__ = ['CitationChanges', 'read_changes']
