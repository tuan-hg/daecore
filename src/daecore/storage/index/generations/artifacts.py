"""What the folder of an index holds, for the storage report: every file, why it stays and when it may go."""
from __future__ import annotations

import os
from pathlib import Path

from daecore.storage.index import pointer as _pointer
from daecore.storage.index.generations.lease import CONTROL_SUFFIXES


def observe_generation_artifacts(base: Path, budget):
    """Inspect names and the current pointer, never open or modify databases."""
    import re

    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification
    from daecore.storage.index.diagnostics import observe, record_directory, source_blocker

    base = base.absolute()
    diagnostic_paths = set()
    for observation in observe(base, budget):
        diagnostic_paths.update((observation.path, *observation.members))
        yield observation
    selected = None
    try:
        pointer = _pointer.read_pointer(
            base, read_metadata=lambda path: budget.read_bytes(path, max_bytes=4096).decode('utf-8'),
        )
        selected = base if pointer is None else pointer.path.absolute()
    except (OSError, ValueError, RuntimeError) as exc:
        budget.note(f'{base}: {exc}')
    pattern = re.compile(re.escape(base.name) + r'(?:\.gen-\d+(?:\.quarantined-[0-9a-f]+)?|\.objects-[0-9a-f]{32}\.enc)?$',
                         re.IGNORECASE if os.name == 'nt' else 0)
    children = budget.children(base.parent)
    primaries = {os.path.normcase(path.name) for path in children if pattern.fullmatch(path.name)}
    controls = {os.path.normcase(base.name + suffix) for suffix in
                (_pointer.POINTER_SUFFIX, _pointer.ACTIVATION_SUFFIX, *CONTROL_SUFFIXES)}
    for path in children:
        budget.check()
        if str(path) in diagnostic_paths or path == record_directory(base):
            continue
        if pattern.fullmatch(path.name) is None:
            name = os.path.normcase(path.name)
            suffix = next((tail for tail in ('-wal', '-shm', '.roots') if name.endswith(tail)), None)
            primary = name.removesuffix(suffix) if suffix is not None else None
            if suffix == '.roots' and '.objects-' not in primary:
                primary = None
            if name in controls or primary in primaries:
                continue
            if not name.startswith((os.path.normcase(base.name) + '.', os.path.normcase(base.name) + '-')):
                continue
            orphaned = primary is not None and pattern.fullmatch(primary) is not None
            reason = ('No primary file for this index sidecar was observed.' if orphaned else
                      'The current index owner does not recognize this artifact name.')
            yield ArtifactObservation(
                path=str(path), owner='indexes', purpose='Unclassified index artifact',
                role='orphaned_index_artifact' if orphaned else 'unknown_index_artifact', identity=str(path),
                compatibility_reason=reason, retention_reason='Recovery value and ownership remain unverified.',
                cleanup='protected', blockers=(reason,),
                next_action='Preserve for the index owner to inspect before repair or explicit retirement.',
            )
            continue
        shared = '.objects-' in path.name
        quarantined = '.quarantined-' in path.name
        active = path == selected
        pending_move = source_blocker(base, path) if path != base and _pointer.logical_index_base(path) == base else None
        role = ('quarantined_index' if quarantined or pending_move else 'active_index' if active else
                'shared_payloads' if shared else 'retained_generation')
        yield ArtifactObservation(
            path=str(path), owner='indexes', purpose='Derived index database family', role=role,
            identity=str(path), compatibility_reason='Database schemas and payloads were not opened or verified.',
            verification=ArtifactVerification.metadata('Index family names and recorded generation selection only.'),
            retention_reason=pending_move or ('Selected generation and its readers require these files.' if active else
            'Unowned rejected generation requires local review; filename age does not authorize deletion.' if quarantined else
            'Retained generations, readers and rollback snapshots may require these files.'),
            cleanup='protected' if active or quarantined or pending_move else 'retained',
            blockers=('No current diagnostic ownership and verified replacement evidence.',) if quarantined else (),
            next_action='The index owner checks publication, readers and shared roots before retirement.',
            members=tuple(str(path) + suffix for suffix in ('-wal', '-shm', *(('.roots',) if shared else ()))),
        )
