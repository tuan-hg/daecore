"""Shared artifact validation and vocabulary; rendering never scans storage."""
from __future__ import annotations

import json

from daecore.artifact_observation import (
    MAX_ARTIFACT_OBSERVATIONS,
    REFRESH_SECONDS,
    ArtifactObservation,
    ObservationBudget,
)
from daecore.time_utils import parse_time, utc_now

MAX_ARTIFACT_BYTES = 384 * 1024


def artifact_bytes(item: ArtifactObservation) -> int:
    return len(json.dumps(item.as_dict()).encode('utf-8'))


def build_observation(items, *, budget: ObservationBudget) -> dict:
    """One record/byte limit for metadata and its optional page evidence."""
    rows = []
    encoded_bytes = 0
    for item in items:
        if len(rows) >= MAX_ARTIFACT_OBSERVATIONS:
            budget.note('Artifact entry limit reached; additional artifacts are not listed.')
            break
        encoded_bytes += artifact_bytes(item)
        if encoded_bytes > MAX_ARTIFACT_BYTES:
            budget.note('Artifact details exceed the observation byte budget; coverage is partial.')
            break
        rows.append(item.as_dict())
    return {'state': 'partial' if budget.issues else 'available', 'observed_at': utc_now().isoformat(),
            'items': rows, 'issues': budget.issues}


def validate_observation(value: dict) -> None:
    """Validate the one current cache shape; no historical schema fallback."""
    if (not isinstance(value, dict) or set(value) != {'state', 'observed_at', 'items', 'issues'}
            or value['state'] not in {'available', 'partial'} or not isinstance(value['items'], list)
            or len(value['items']) > MAX_ARTIFACT_OBSERVATIONS or not isinstance(value['issues'], list)
            or len(value['issues']) > 32 or any(not isinstance(row, str) or len(row) > 4096 for row in value['issues'])):
        raise ValueError('invalid artifact observation')
    observed = parse_time(value['observed_at'])
    if observed is None or observed > utc_now():
        raise ValueError('artifact observation time is invalid')
    seen = set()
    for row in value['items']:
        artifact = ArtifactObservation.from_dict(row)
        key = artifact.owner, artifact.path
        if key in seen:
            raise ValueError('artifact observation contains duplicate identities')
        seen.add(key)


def compatibility_label(artifact: ArtifactObservation) -> str:
    if artifact.compatibility == 'supported':
        return 'supported format; full restore verification required' if artifact.owner == 'checkpoints' else 'supported metadata'
    return {'unknown': 'compatibility unknown', 'unsupported': 'unsupported format',
            'incompatible': 'incompatible with this runtime'}[artifact.compatibility]


def needs_attention(artifact: ArtifactObservation) -> bool:
    return bool(artifact.blockers or artifact.compatibility in {'incompatible', 'unsupported'}
                or artifact.cleanup == 'deferred')


def artifact_counts(value: dict) -> dict:
    """The observation without its per-file list, which `status --json -v` keeps."""
    if 'items' not in value:
        return value
    items = [ArtifactObservation.from_dict(row) for row in value['items']]
    return {**{key: item for key, item in value.items() if key != 'items'},
            'files': len(items), 'needs_attention': sum(map(needs_attention, items))}


def _attention_reason(item: ArtifactObservation) -> str:
    """Why a retained file needs attention, in its owner's first words."""
    if item.compatibility in {'incompatible', 'unsupported'}:
        return compatibility_label(item)
    if item.blockers:
        reason = item.blockers[0].split('; ')[0].rstrip('.')
        return reason[:1].lower() + reason[1:]
    return 'cleanup deferred'


def observed_ago(observed_at: str) -> str:
    """How long ago an observation was taken; stale after two missed refreshes."""
    from daecore import term
    from daecore.time_utils import parse_time, utc_now

    age = max(0, int((utc_now() - parse_time(observed_at)).total_seconds()))
    return term.format_ago(age) + (' (stale)' if age > 2 * REFRESH_SECONDS else '')


def render_retained(value: dict, *, stream) -> None:
    """Retained files that need attention, one row per kind and reason, with when the list was checked;
    never inspects storage."""
    from daecore import term

    if value.get('state') == 'unavailable' or not value:
        term.step('info', 'Retained file details unavailable',
                  detail=value.get('detail', 'Not yet observed by Daecore.'), stream=stream)
        return
    items = [ArtifactObservation.from_dict(row) for row in value['items']]
    groups: dict[tuple[str, str], list[ArtifactObservation]] = {}
    for item in filter(needs_attention, items):
        kind = 'unrecognized file' if item.role == 'unknown' else item.role.replace('_', ' ')
        groups.setdefault((kind, _attention_reason(item)), []).append(item)
    if groups:
        dot = term.glyph('·', stream)

        def size(members):
            sizes = [member.size.unique for member in members]
            return None if None in sizes else sum(sizes)

        rows = []
        for (kind, reason), members in sorted(groups.items(), key=lambda entry: -(size(entry[1]) or 0)):
            total = size(members)
            parts = [*([f'{len(members):,}'] if len(members) > 1 else []),
                     term.format_bytes(total) if total is not None else 'size unmeasured', reason]
            rows.append((kind.capitalize(), f' {dot} '.join(parts)))
        term.panel('Retained files', rows, subtitle=f"checked {observed_ago(value['observed_at'])}", stream=stream)
        others = len(items) - sum(map(len, groups.values()))
        if others:
            term.step('info', f'{term.count(others, "more retained file")}',
                      detail=term.for_details('daecore status --json -v'), stream=stream)
    if value.get('issues'):
        term.step('warn', 'Retained file list incomplete', detail='; '.join(value['issues']), stream=stream)


__all__ = ['MAX_ARTIFACT_BYTES', 'artifact_bytes', 'artifact_counts', 'build_observation', 'compatibility_label',
           'needs_attention', 'observed_ago', 'render_retained', 'validate_observation']
