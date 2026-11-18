"""Validate correction snapshots, participant events and readoption history."""
from __future__ import annotations

from typing import TYPE_CHECKING

from daecore.digests import is_sha256
from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.contracts import (
    READOPTION_MAX_HOPS,
)
from daecore.memory.records.succession import (
    SUCCESSION_KEY,
    SuccessionEndpoint,
)
from daecore.time_utils import format_time, parse_time

from .contracts import CorrectionHistoryError

if TYPE_CHECKING:
    pass

from .contracts import (
    _PROVENANCE_FIELDS,
)


def _instance(value: object) -> None:
    if not is_sha256(value):
        raise CorrectionHistoryError('a correction participant needs its exact saved instance')



def _references(value: object, kind: EvidenceKind | tuple[EvidenceKind, ...], name: str, *, unique: bool = True) -> None:
    if (not isinstance(value, list) or any(not isinstance(item, str) for item in value)
            or unique and len(set(value)) != len(value)):
        raise CorrectionHistoryError(f'{name} must be a list of distinct identities')
    for identity in value:
        require_canonical_kind(identity, kind, operation=name)



def _validate_retirement_fields(value: dict) -> None:
    _instance(value['incarnation_id'])
    validate_retirement_state(value)


def validate_retirement_state(value: dict) -> None:
    """The retirement fields of a recorded state: canonical references and time, no retirement edge on a current
    state, and a closed state's surviving route, an unavailable one included, agreeing with its retirement."""
    for key, kind in (('superseded_by', EvidenceKind.MEMORY), ('closed_by', EvidenceKind.CORRECTION)):
        if value[key] is not None:
            require_canonical_kind(value[key], kind, operation='correction prior state')
    at = value['invalid_at']
    if at is not None and (not isinstance(at, str) or format_time(parse_time(at)) != at):
        raise CorrectionHistoryError('the prior retirement time is not canonical')
    if at is None and (value['closed_by'] is not None or value['superseded_by'] is not None):
        raise CorrectionHistoryError('a current prior state cannot own a retirement edge')
    if value[SUCCESSION_KEY] is not None:
        route = SuccessionEndpoint.from_dict(value[SUCCESSION_KEY])
        if at is None or route.target_id != value['superseded_by']:
            raise CorrectionHistoryError('the prior surviving succession disagrees with its retirement')
    elif at is not None:
        raise CorrectionHistoryError('a prior closed state requires its surviving succession')



def _validate_adoption_path(path, subject) -> None:
    if not isinstance(path, list) or not 1 <= len(path) <= READOPTION_MAX_HOPS + 1:
        raise CorrectionHistoryError('the adoption requires a bounded prior retirement path')
    seen = set()
    for index, prior in enumerate(path):
        if isinstance(prior, dict) and set(prior) == {'erased'} and prior['erased'] is True:
            if index == 0:
                raise CorrectionHistoryError('an adoption cannot outlive its erased subject')
            continue
        if (not isinstance(prior, dict)
                or set(prior) != {'id', 'incarnation_id', 'invalid_at', 'superseded_by', 'closed_by', SUCCESSION_KEY}):
            raise CorrectionHistoryError('the adoption requires exact prior retirement states')
        require_canonical_kind(prior['id'], EvidenceKind.MEMORY, operation='adoption path')
        if prior['id'] in seen or (index == 0 and prior['id'] != subject):
            raise CorrectionHistoryError('the adoption path repeats an identity or has another subject')
        seen.add(prior['id'])
        _validate_retirement_fields(prior)
        if prior['invalid_at'] is None:
            raise CorrectionHistoryError('readoption requires a previously retired record')


def _validate_adoption_links(path) -> None:
    for prior, successor in zip(path, [*path[1:], None], strict=True):
        if 'id' in prior:
            expected = successor.get('id') if successor is not None else None
            if prior['superseded_by'] != expected:
                raise CorrectionHistoryError('the adoption path does not match its prior successor edges')
            route = SuccessionEndpoint.from_dict(prior[SUCCESSION_KEY])
            if expected is not None and route.target_incarnation_id != successor['incarnation_id']:
                raise CorrectionHistoryError('the adoption path names a different saved successor instance')
            if successor is None and route.state != 'terminal':
                raise CorrectionHistoryError('the adoption path must end in a proved terminal retirement')
            if successor is not None and expected is None and route.state != 'unavailable':
                raise CorrectionHistoryError('an erased adoption successor requires an explicit history gap')


def validate_adoption(*, path, subject, assertion) -> None:
    """The reviewed path must lead from this subject through its exact instances to a retired terminal."""
    from daecore.memory.records.authorship import assertion_provenance

    require_canonical_kind(subject, EvidenceKind.MEMORY, operation='readoption subject')
    _validate_adoption_path(path, subject)
    _validate_adoption_links(path)
    if not isinstance(assertion, dict) or set(assertion) != {'origin', 'origin_subtype', 'workspace_id'}:
        raise CorrectionHistoryError('the adoption assertion provenance is invalid')
    assertion_provenance(**assertion)


def validate_first_recorded(dates) -> None:
    if not isinstance(dates, dict) or set(dates) != {'created_at', 'carried'} or not isinstance(dates['carried'], dict):
        raise CorrectionHistoryError('the prior first-recorded basis is invalid')
    for correction, instant in dates['carried'].items():
        require_canonical_kind(correction, EvidenceKind.CORRECTION, operation='carried date basis')
        parsed = parse_time(instant)
        if parsed is None or format_time(parsed) != instant:
            raise CorrectionHistoryError('the carried date is not canonical')
    created = parse_time(dates['created_at'])
    if created is None or format_time(created) != dates['created_at']:
        raise CorrectionHistoryError('the original creation date is not canonical')


def validate_snapshot(value: object, *, winner: bool = False) -> None:
    """Validate a selective preimage, including explicitly erased references."""
    required = {'incarnation_id', 'superseded_by', 'invalid_at', 'closed_by', 'authors', 'first_recorded', SUCCESSION_KEY}
    if winner:
        required |= {'linked_memory_ids', 'provenance'}
    if not isinstance(value, dict) or set(value) - {'erased_references'} != required:
        raise CorrectionHistoryError('the correction has an incomplete or unknown prior-state snapshot')
    _validate_retirement_fields(value)
    if not isinstance(value['authors'], list) or any(not isinstance(entry, dict) for entry in value['authors']):
        raise CorrectionHistoryError('the prior authorship must be a list of recorded entries')
    dates = value['first_recorded']
    validate_first_recorded(dates)
    erased = value.get('erased_references', [])
    if not isinstance(erased, list) or any(key not in required for key in erased) or len(set(erased)) != len(erased):
        raise CorrectionHistoryError('the prior state has an invalid erasure fact')
    if winner:
        _references(value['linked_memory_ids'], (EvidenceKind.MEMORY, EvidenceKind.IMPORTED), 'prior memory links',
                    unique=False)
        provenance = value['provenance']
        if (not isinstance(provenance, dict) or provenance.keys() - set(_PROVENANCE_FIELDS)
                or any(not isinstance(entries, list) for entries in provenance.values())):
            raise CorrectionHistoryError('the prior assertion provenance is invalid')
