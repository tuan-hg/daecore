"""The record of host files setup manages.

A later version may stop writing a file an earlier one wrote, or drop a host
integration altogether, and the inventory then no longer names that file.
Setup therefore records every target it manages together with the rules for
removing Daecore's content from it. Planning removes what a recorded target
still holds once no current row declares it, and uninstall removes it too, so
no version has to list what its predecessors installed.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from daecore.setup.hosts import MANAGED_INTEGRATIONS, REMOVAL_KINDS, RemovalSpec
from daecore.setup.merge.syntax import syntax_of
from daecore.setup.merge.types import SetupError

RECORD_FILENAME = 'setup-targets.json'
_SCHEMA_VERSION = 1
_ENTRY_KEYS = frozenset({
    'host', 'path', 'kind', 'sentinels', 'json_paths', 'md_section', 'rationale',
})


@dataclass(frozen=True)
class RecordedTarget:
    """One host file setup manages, and how to remove Daecore's content from it."""

    host: str
    target_path: Path
    removal: RemovalSpec
    rationale: str


def record_path() -> Path:
    from daecore.paths import home

    return home() / RECORD_FILENAME


def target_key(path: Path) -> str:
    """The identity two spellings of one target file share."""
    return os.path.normcase(str(path.resolve(strict=False)))


def declared_targets(hosts: Iterable[str] | None = None) -> tuple[RecordedTarget, ...]:
    """The targets the current inventory declares, for `hosts` or for every host."""
    selected = None if hosts is None else set(hosts)
    return tuple(
        RecordedTarget(integration.key, target, artifact.removal, artifact.rationale)
        for integration in MANAGED_INTEGRATIONS
        if selected is None or integration.key in selected
        for artifact in integration.artifacts
        for target in integration.artifact_paths(artifact)
    )


def retired_targets(recorded: Iterable[RecordedTarget]) -> tuple[RecordedTarget, ...]:
    """Recorded targets no current row of any host declares, one per file.

    A file another row now manages is that row's: its own engine prunes what
    the current template does not ship, so it is never removed wholesale. A
    file recorded twice with different removal rules cannot be removed safely
    and raises `SetupError`.
    """
    current = {target_key(target.target_path) for target in declared_targets()}
    retired: dict[str, RecordedTarget] = {}
    for target in recorded:
        key = target_key(target.target_path)
        if key in current:
            continue
        prior = retired.setdefault(key, target)
        if prior.removal != target.removal:
            raise SetupError(
                f'setup target record holds {target.target_path} twice with different removal rules '
                f'({prior.host}, {target.host})',
            )
    return tuple(retired.values())


def read_record() -> tuple[RecordedTarget, ...]:
    """Every recorded target; none before setup first records any.

    A record that exists but cannot be read raises `SetupError`, so planning
    and uninstall stop rather than forget what they would have to remove.
    """
    path = record_path()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return ()
    except OSError as exc:
        raise SetupError(f'setup target record {path} is unreadable: {exc}') from exc
    try:
        document = json.loads(raw.decode('utf-8'))
        return _parse(document)
    except (UnicodeDecodeError, ValueError) as exc:
        raise SetupError(
            f'setup target record {path} is damaged ({exc}); removing it makes the next setup '
            'record the current targets, and a target an earlier version alone wrote is then '
            'no longer removed.',
        ) from exc


def write_record(targets: Iterable[RecordedTarget]) -> None:
    """Publish `targets` as the record; raises `OSError` when that fails."""
    from daecore._atomic_file import atomic_write_bytes

    entries = sorted(
        (_entry(target) for target in {(t.host, target_key(t.target_path)): t for t in targets}.values()),
        key=lambda entry: (entry['host'], entry['path']),
    )
    payload = json.dumps(
        {'schema_version': _SCHEMA_VERSION, 'targets': entries}, indent=2, sort_keys=True,
    ).encode('utf-8') + b'\n'
    path = record_path()
    try:
        if path.read_bytes() == payload:
            return
    except OSError:
        pass  # Absent or unreadable: publication below decides.
    path.parent.mkdir(parents=True, exist_ok=True)
    if not atomic_write_bytes(path, payload):
        raise OSError(f'could not publish {path}')


def updated_record(
    recorded: Iterable[RecordedTarget],
    planned_hosts: Iterable[str],
    current: Iterable[RecordedTarget],
    unremoved: Iterable[RecordedTarget],
) -> tuple[RecordedTarget, ...]:
    """The record after an apply.

    A planned host's entries become the `current` targets its plan carried,
    plus its retired targets whose removal was planned but not written, so the
    next run retries them. Every other host keeps its entries, except for a
    file a planned host now carries, which is that host's.
    """
    planned = set(planned_hosts)
    current = tuple(current)
    claimed = {target_key(target.target_path) for target in current}
    return (
        *(target for target in recorded
          if target.host not in planned and target_key(target.target_path) not in claimed),
        *unremoved,
        *current,
    )


def _entry(target: RecordedTarget) -> dict[str, object]:
    removal = target.removal
    return {
        'host': target.host,
        'path': str(target.target_path),
        'kind': removal.kind,
        'sentinels': list(removal.sentinels),
        'json_paths': list(removal.json_paths),
        'md_section': removal.md_section,
        'rationale': target.rationale,
    }


def _parse(document: object) -> tuple[RecordedTarget, ...]:
    if not isinstance(document, dict) or set(document) != {'schema_version', 'targets'}:
        raise ValueError('expected an object with schema_version and targets')
    if document['schema_version'] != _SCHEMA_VERSION:
        raise ValueError(f'unsupported schema_version {document["schema_version"]!r}')
    entries = document['targets']
    if not isinstance(entries, list):
        raise ValueError('targets must be a list')
    return tuple(_target(entry) for entry in entries)


def _target(entry: object) -> RecordedTarget:
    if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
        raise ValueError(f'a target entry must have exactly the keys {sorted(_ENTRY_KEYS)}')
    for key in ('host', 'path', 'kind', 'rationale'):
        if not isinstance(entry[key], str) or not entry[key]:
            raise ValueError(f'target {key} must be a non-empty string')
    for key in ('sentinels', 'json_paths'):
        if not isinstance(entry[key], list) or not all(isinstance(item, str) for item in entry[key]):
            raise ValueError(f'target {key} must be a list of strings')
    if entry['md_section'] is not None and not isinstance(entry['md_section'], str):
        raise ValueError('target md_section must be a string or null')
    path = Path(entry['path'])
    if not path.is_absolute():
        raise ValueError(f'target path {entry["path"]!r} is not absolute')
    if entry['kind'] not in REMOVAL_KINDS:
        raise ValueError(f'unknown removal kind {entry["kind"]!r}')
    if syntax_of(entry['kind']) is not None and (
        not entry['sentinels'] or len(entry['sentinels']) != len(entry['json_paths'])
    ):
        raise ValueError('a JSON removal pairs each sentinel with one JSON path')
    if entry['kind'] == 'delete-file' and not entry['sentinels']:
        raise ValueError('a whole-file removal names the owner its ownership line must carry')
    return RecordedTarget(
        host=entry['host'],
        target_path=path,
        removal=RemovalSpec(
            kind=entry['kind'],
            sentinels=tuple(entry['sentinels']),
            json_paths=tuple(entry['json_paths']),
            md_section=entry['md_section'],
        ),
        rationale=entry['rationale'],
    )


__all__ = [
    'RECORD_FILENAME',
    'RecordedTarget',
    'declared_targets',
    'read_record',
    'record_path',
    'retired_targets',
    'target_key',
    'updated_record',
    'write_record',
]
