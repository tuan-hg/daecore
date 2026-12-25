"""What the folder of an index holds, for the storage report: every file, why it stays and when it may go."""
from __future__ import annotations

import os
import re
from pathlib import Path

from daecore.artifact_observation import ArtifactObservation, ArtifactVerification
from daecore.storage.index.diagnostics import observe, record_directory, source_blocker
from daecore.storage.index.generations.lease import CONTROL_SUFFIXES
from daecore.storage.index.pointer import (
    ACTIVATION_SUFFIX,
    POINTER_SUFFIX,
    logical_index_base,
    read_pointer,
)


def observe_generation_artifacts(base: Path, budget):
    """Inspect names and the current pointer, never open or modify databases."""
    base = base.absolute()
    evidence, reported = record_directory(base), set()
    for observation in observe(base, budget):
        reported.update((observation.path, *observation.members))
        yield observation
    selected = _selected(base, budget)
    children = budget.children(base.parent)
    names = _Names(base, children)
    for path in children:
        budget.check()
        if str(path) in reported or path == evidence:
            continue
        if names.is_index(path):
            yield _index_file(base, path, active=path == selected)
        elif reason := names.why_unknown(path):
            yield _unknown_file(path, *reason)


def _selected(base: Path, budget) -> Path | None:
    """The file the pointer selects, or None with a note when it cannot be told."""
    try:
        pointer = read_pointer(
            base, read_metadata=lambda path: budget.read_bytes(path, max_bytes=4096).decode('utf-8'))
    except (OSError, ValueError, RuntimeError) as exc:
        budget.note(f'{base}: {exc}')
        return None
    return base if pointer is None else pointer.path.absolute()


class _Names:
    """Tells the files of one index apart by name."""

    def __init__(self, base: Path, children):
        self._pattern = re.compile(
            re.escape(base.name) + r'(?:\.gen-\d+(?:\.quarantined-[0-9a-f]+)?|\.objects-[0-9a-f]{32}\.enc)?$',
            re.IGNORECASE if os.name == 'nt' else 0)
        self._base = os.path.normcase(base.name)
        self._indexes = {os.path.normcase(path.name) for path in children if self.is_index(path)}
        self._controls = {os.path.normcase(base.name + suffix)
                          for suffix in (POINTER_SUFFIX, ACTIVATION_SUFFIX, *CONTROL_SUFFIXES)}

    def is_index(self, path: Path) -> bool:
        return self._pattern.fullmatch(path.name) is not None

    def why_unknown(self, path: Path) -> tuple[str, str] | None:
        """The role and the reason of a file nobody accounts for. None for a control file, a side file beside its
        index, and a file of something else."""
        name = os.path.normcase(path.name)
        index = self._index_of(name)
        if name in self._controls or index in self._indexes or not name.startswith((self._base + '.', self._base + '-')):
            return None
        if index is not None and self._pattern.fullmatch(index):
            return 'orphaned_index_artifact', 'No primary file for this index sidecar was observed.'
        return 'unknown_index_artifact', 'The current index owner does not recognize this artifact name.'

    @staticmethod
    def _index_of(name: str) -> str | None:
        """The index file that a side file belongs to by its name; only a payload catalog has roots."""
        for suffix in ('-wal', '-shm', '.roots'):
            if name.endswith(suffix):
                index = name.removesuffix(suffix)
                return index if suffix != '.roots' or '.objects-' in index else None
        return None


def _unknown_file(path: Path, role: str, reason: str) -> ArtifactObservation:
    return ArtifactObservation(
        path=str(path), owner='indexes', purpose='Unclassified index artifact', role=role, identity=str(path),
        compatibility_reason=reason, retention_reason='Recovery value and ownership remain unverified.',
        cleanup='protected', blockers=(reason,),
        next_action='Preserve for the index owner to inspect before repair or explicit retirement.')


def _index_file(base: Path, path: Path, *, active: bool) -> ArtifactObservation:
    shared = '.objects-' in path.name
    pending_move = source_blocker(base, path) if path != base and logical_index_base(path) == base else None
    rejected = '.quarantined-' in path.name
    if rejected or pending_move:
        role = 'quarantined_index'
    elif active:
        role = 'active_index'
    else:
        role = 'shared_payloads' if shared else 'retained_generation'
    if active:
        stays = 'Selected generation and its readers require these files.'
    elif rejected:
        stays = 'Unowned rejected generation requires local review; filename age does not authorize deletion.'
    else:
        stays = 'Retained generations, readers and rollback snapshots may require these files.'
    return ArtifactObservation(
        path=str(path), owner='indexes', purpose='Derived index database family', role=role, identity=str(path),
        compatibility_reason='Database schemas and payloads were not opened or verified.',
        verification=ArtifactVerification.metadata('Index family names and recorded generation selection only.'),
        retention_reason=pending_move or stays,
        cleanup='protected' if active or role == 'quarantined_index' else 'retained',
        blockers=('No current diagnostic ownership and verified replacement evidence.',) if rejected else (),
        next_action='The index owner checks publication, readers and shared roots before retirement.',
        members=tuple(str(path) + suffix for suffix in ('-wal', '-shm', *(('.roots',) if shared else ()))))
