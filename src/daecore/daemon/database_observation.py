"""Compose bounded page evidence from domain custody on the background worker."""
from __future__ import annotations

import sqlite3
import stat
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from daecore import file_probe
from daecore.artifact_observation import (
    ArtifactObservation,
    DatabaseObservation,
    ObservationBudget,
    ObservationLimit,
)
from daecore.sqlite_space import observe_pages

_INDEX_ROLES = {'active_index', 'retained_generation', 'shared_payloads'}
_MAX_DATABASES = 32


def _page_evidence(item, key, *, budget):
    path = Path(item.path)
    try:
        budget.check()
        budget.require_directory(path.parent)
        before = path.lstat()
        budget.remaining -= 1
        if not stat.S_ISREG(before.st_mode) or getattr(before, 'st_file_attributes', 0) & 0x400:
            raise OSError('database path is linked or is not a regular file')
        deadline = min(budget.deadline, time.monotonic() + .25)
        if item.role == 'admission_cache':
            connection = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=0)
            connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        else:
            from daecore.storage.database import open_encrypted_db

            connection = open_encrypted_db(path, key(), mode='recovery-ro', deadline=deadline)
        with closing(connection):
            usage = observe_pages(connection)
        after = path.lstat()
        if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
            raise OSError('database identity changed during page observation')
        incremental = usage.auto_vacuum == 2 and item.role in {'shared_payloads', 'admission_cache'}
        return DatabaseObservation(
            usage, 'incremental' if incremental else 'reuse-only',
            'Incremental cleanup retains reusable headroom and waits for readers and writers.' if incremental else
            'Free pages remain reusable; this owner does not automatically rewrite or compact this database.',
        )
    except Exception as exc:  # noqa: BLE001 - optional evidence stays explicitly unknown without dropping other owners
        budget.read_ran_late = budget.read_ran_late or isinstance(exc, TimeoutError)
        budget.note(f'{path}: database page observation unavailable ({exc})')
        return DatabaseObservation(None, 'unknown', f'Read-only page accounting unavailable: {exc}'[:4096])


def database_budget() -> ObservationBudget:
    """The database owners' own small census budget."""
    return ObservationBudget(seconds=2, entries=128)


def observe_databases(config, home: Path, observation: dict, *, budget: ObservationBudget | None = None) -> dict:
    """Enrich current database owners; immutable recovery artifacts stay unopened."""
    from daecore.resources.artifacts import MAX_ARTIFACT_BYTES, artifact_bytes, build_observation
    from daecore.security.key_material import (
        derive_erasure_ledger_key,
        derive_meta_key,
        derive_project_key,
        resolve_master,
    )
    from daecore.storage.index.key import resolve_index_key

    budget = budget or database_budget()
    for issue in observation['issues']:
        budget.note(issue)
    originals = [ArtifactObservation.from_dict(row) for row in observation['items']]
    # Optional page details must not displace already captured recovery metadata.
    room = MAX_ARTIFACT_BYTES - sum(artifact_bytes(item) for item in originals)
    keys = {}
    checked = 0

    def cached_key(name, resolve):
        if name not in keys:
            try:
                keys[name] = resolve()
            except Exception as exc:  # noqa: BLE001 - one key-provider failure is reused for this observation only
                keys[name] = exc
        value = keys[name]
        if isinstance(value, Exception):
            raise value
        return value

    def master():
        return cached_key('master', lambda: bytes(resolve_master(home=home, deadline=budget.deadline).key))

    def index_key():
        return cached_key('index', lambda: resolve_index_key(index_path=Path(config.index_path), home_dir=home,
                                                           deadline=budget.deadline))

    def enriched(item, key):
        nonlocal checked, room
        if checked >= _MAX_DATABASES or room < 4096:
            budget.note('Database page detail budget exhausted; coverage is partial.')
            return item
        try:
            budget.check()
        except ObservationLimit:
            return item
        checked += 1
        candidate = replace(item, database=_page_evidence(item, key, budget=budget))
        added = artifact_bytes(candidate) - artifact_bytes(item)
        if added > room:
            budget.note('Database page details exceed their byte budget; coverage is partial.')
            return item
        room -= added
        return candidate

    def current_files():
        yield home / 'meta.enc', 'assurance_database', lambda: derive_meta_key(master())
        yield home / 'erasure.enc', 'erasure_database', lambda: derive_erasure_ledger_key(master())
        yield home / 'admission' / 'decisions.sqlite3', 'admission_cache', None
        for project in budget.children(home / 'projects'):
            try:
                budget.require_directory(project)
            except OSError as exc:
                budget.note(f'{project}: database directory unavailable ({exc})')
                continue
            yield project / 'store.enc', 'saved_memory_database', lambda name=project.name: derive_project_key(master(), name)

    def items():
        nonlocal room
        for item in originals:
            yield enriched(item, index_key) if item.owner == 'indexes' and item.role in _INDEX_ROLES else item
        try:
            for path, role, key in current_files():
                budget.check()
                try:
                    budget.require_directory(path.parent)
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    budget.note(f'{path}: database directory unavailable ({exc})')
                    continue
                if not file_probe.path_exists(path, follow_symlinks=False):
                    continue
                cached = role == 'admission_cache'
                item = ArtifactObservation(
                    path=str(path.absolute()), owner='databases', purpose='Database page-space observation',
                    role=role, identity=str(path.absolute()),
                    compatibility_reason='Page accounting does not verify schema compatibility, integrity or recovery.',
                    retention_reason='Recomputable decisions remain subject to their cache policy.' if cached else
                    'Authoritative saved data is retained regardless of its free-page count.',
                    next_action='The owning collector checks eligibility before incremental work.' if cached else
                    'Retain this database; free pages can support later writes without growing the file.',
                    cleanup='retained' if cached else 'protected',
                    members=(str(path.absolute()) + '-wal', str(path.absolute()) + '-shm'),
                )
                if artifact_bytes(item) > room:
                    budget.note('Additional database observations exceed the artifact budget.')
                    break
                room -= artifact_bytes(item)
                yield enriched(item, key)
        except (OSError, ObservationLimit) as exc:
            budget.note(f'Database inventory is incomplete: {exc}')

    return build_observation(items(), budget=budget)
