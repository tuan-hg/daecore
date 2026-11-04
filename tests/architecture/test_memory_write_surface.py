"""The owned-memory write path exposes no general record-write bypass.

Every ordinary mutation of a stored record commits that record, its typed
lifecycle event, and its projection obligation in one transaction. The
whole-table writers and the retired-database reflection fallbacks that used to
sit beside that contract are gone, and this census refuses their return —
including through a test fixture, which is how the last ones survived.

Specialized transactions (creation, delivery settlement, correction, mirror
reconciliation, native-mirror removal, forget, continuity-transfer publication,
snapshot replacement/restore) are deliberately NOT covered here: they touch additional
tables and carry their own idempotency and recovery contracts.
"""

from __future__ import annotations

import re
from pathlib import Path

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.store import MemoryStore
from daecore.memory.writes import MemoryWriter
from tests.architecture import _census

# Names retired by the atomic-restamp pass. Each was a whole-table writer, a
# private alias for one, or a caller-supplied predicate/patch callback that
# could change a record without emitting its lifecycle event.
RETIRED_WRITE_SURFACE = (
    'commit_activation',
    'patch_matching_under_lock',
    'reinforce_edges',
    'save_record',
    'update_many',
    'write_edges',
    'write_events',
    'write_records',
    '_write_edges',
    '_write_records',
    '_reinforce_edges_locked',
)

# A retired name only matters where it is REACHED: called as an attribute, or
# named as a string for reflection or monkeypatching. Matching bare substrings
# instead would flag private transaction helpers and any local helper that
# borrows the wording without protecting the actual product boundary.
_REACHES = tuple(
    (name, re.compile(rf'\.{name}\s*\(|["\']{name}["\']'))
    for name in RETIRED_WRITE_SURFACE
)


def _flagged_occurrences(text: str) -> set[str]:
    return {name for name, pattern in _REACHES if pattern.search(text)}


def _python_files(root: Path) -> list[Path]:
    return [p for p in root.rglob('*.py') if '__pycache__' not in p.parts]


def test_no_general_record_write_bypass_in_source() -> None:
    offenders: dict[str, list[str]] = {}
    for path in _python_files(_census.SRC):
        names = _flagged_occurrences(path.read_text(encoding='utf-8', errors='replace'))
        if names:
            offenders[path.relative_to(_census.REPO).as_posix()] = sorted(names)
    assert not offenders, (
        'a retired general record-write surface reappeared in production; a '
        'record change must commit with its lifecycle event through '
        f'CanonicalDatabase.commit_record_events: {offenders}'
    )


def test_no_general_record_write_bypass_in_tests() -> None:
    offenders: dict[str, list[str]] = {}
    for path in _python_files(_census.REPO / 'tests'):
        if path.name == Path(__file__).name:
            continue  # this census names them on purpose
        names = _flagged_occurrences(path.read_text(encoding='utf-8', errors='replace'))
        if names:
            offenders[path.relative_to(_census.REPO).as_posix()] = sorted(names)
    assert not offenders, (
        'a test reintroduced a retired record-write bypass; build ordinary '
        'state through MemoryStore lifecycle verbs, and exact historical '
        f'state through tests/_helpers/memory_state.py: {offenders}'
    )


def test_the_retired_write_surface_is_absent_from_the_live_classes() -> None:
    """Text is a proxy; attribute absence is the fact the text stands in for."""
    for name in RETIRED_WRITE_SURFACE:
        for owner in (CanonicalDatabase, MemoryWriter, MemoryStore):
            assert not hasattr(owner, name), (
                f'{owner.__name__}.{name} is back — the general write bypass '
                'it provided is exactly what the atomic commit replaced'
            )


def test_the_writer_never_reflects_over_database_commit_methods() -> None:
    """No `getattr(database, "commit_...", None)` compatibility branches.

    There is one persistence adapter. A reflective lookup with a fallback arm
    is how the retired plaintext database's dual-write path survived its own
    removal, and the fallback arm was the non-atomic one.
    """
    text = (_census.SRC / 'memory' / 'writes.py').read_text(encoding='utf-8')
    reflected = re.findall(r"getattr\([^)]*['\"]commit_\w+['\"]", text)
    assert not reflected, (
        'the memory writer reflects over a database commit method again: '
        f'{reflected}. Call the transaction directly so a missing method is '
        'an error, not a silent fallback to separate writes'
    )
