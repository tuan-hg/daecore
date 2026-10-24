"""Shared artifact validation and vocabulary; rendering never scans storage."""
from __future__ import annotations

from pathlib import Path

from daecore.artifact_observation import (
    MAX_ARTIFACT_OBSERVATIONS,
    REFRESH_SECONDS,
    ArtifactObservation,
)
from daecore.time_utils import parse_time, utc_now

_DETAIL_LIMIT = 20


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


def render_artifacts(value: dict, *, verbose: bool = False, stream) -> None:
    """Render a prepared observation only; never inspect filesystem or owners."""
    from daecore import term

    if value.get('state') == 'unavailable' or not value:
        if verbose:
            term.step('info', 'Retained artifact details unavailable',
                      detail=value.get('detail', 'Not yet observed by Daecore.'), persistent=True, stream=stream)
        return
    artifacts = tuple(ArtifactObservation.from_dict(row) for row in value['items'])
    attention = sum(needs_attention(item) for item in artifacts)
    observed = parse_time(value['observed_at'])
    when = term.format_when(observed)
    if (utc_now() - observed).total_seconds() > 2 * REFRESH_SECONDS:
        when += ' (stale)'
    if not verbose:
        runtimes = [item for item in artifacts if item.owner == 'runtimes']
        if len(runtimes) > 1:
            versions = sorted({item.version or 'unknown' for item in runtimes})
            declared = ', '.join(versions[:3]) + (f'; {len(versions) - 3} more' if len(versions) > 3 else '')
            term.step('info', f'{len(runtimes)} runtime environments recorded',
                      detail=f'Declared versions: {declared}. Observed {when}; see daecore status -v.', persistent=True, stream=stream)
        if attention:
            term.step('warn', f'{term.count(attention, "retained artifact")} recorded for review',
                      detail=f'Observed {when}; see daecore status -v.', persistent=True, stream=stream)
        elif value.get('issues'):
            term.step('info', 'Retained artifact observation is partial', detail='See daecore status -v.', persistent=True, stream=stream)
        return
    term.section('Retained artifacts', stream=stream)
    term.step('info', 'Dated metadata observations', detail=(
        f'Observed {when}; these records do not authorize restore or deletion.'), persistent=True, stream=stream)
    ordered = sorted(artifacts, key=lambda item: (not needs_attention(item), item.owner, item.path))
    for item in ordered[:_DETAIL_LIMIT]:
        size = item.size
        measured = 'size unmeasured' if size.unique is None else (
            ('' if size.complete else 'at least ') + term.format_bytes(size.unique) + ' unique file bytes')
        if size.allocated is not None:
            measured += f'; {term.format_bytes(size.allocated)} allocated'
        if size.shared:
            measured += f'; {term.format_bytes(size.shared)} shared allocation'
        version = f'; version {item.version}' if item.version else ''
        term.step('warn' if needs_attention(item) else 'info',
                  f'{Path(item.path).name}: {item.role.replace("_", " ")}{version}',
                  detail=f'{compatibility_label(item)}; {measured}', path=item.path, persistent=True, stream=stream)
        rows = [('retained because', item.retention_reason), ('checked', item.verification.scope)]
        if item.blockers:
            rows.append(('blocked by', '; '.join(item.blockers)))
        rows.append(('next', item.next_action))
        term.report([('info', label, detail) for label, detail in rows], indent=4, stream=stream)
    if len(ordered) > _DETAIL_LIMIT:
        term.step('info', f'{len(ordered) - _DETAIL_LIMIT} additional artifacts in status --json', persistent=True, stream=stream)
    if value.get('issues'):
        term.step('warn', 'Artifact coverage incomplete', detail='; '.join(value['issues']), persistent=True, stream=stream)


__all__ = ['compatibility_label', 'needs_attention',
           'render_artifacts', 'validate_observation']
