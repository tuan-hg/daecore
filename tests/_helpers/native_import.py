"""Shared native-import fixtures for focused memory test modules."""
from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from daecore.memory import consent as memory_consent
from daecore.memory import native_import
from daecore.memory.native_import import (
    ClearedBy,
    ImportProblem,
    NativeImportReport,
    NativeReconciliation,
)
from daecore.memory.store import MemoryStore

_RECONCILIATION_BASE = datetime(2030, 1, 1, tzinfo=UTC)


def refused(path: Path, reason: str) -> ImportProblem:
    """A file whose own content the importer refuses until it changes."""
    return ImportProblem(reason, ClearedBy.FILE_CHANGE, path)


def report_with(*problems: ImportProblem | str, **counts) -> NativeImportReport:
    """An import report holding ``problems``; plain text is a failure another sync may clear."""
    return NativeImportReport(
        problems=[ImportProblem(item) if isinstance(item, str) else item for item in problems], **counts)


def _wire_home(monkeypatch, tmp_path):
    fake_home = tmp_path / 'home'
    fake_home.mkdir()
    daecore_home = fake_home / '.daecore'
    monkeypatch.setenv('HOME', str(fake_home))
    monkeypatch.setenv('USERPROFILE', str(fake_home))
    monkeypatch.setenv('DAECORE_HOME', str(daecore_home))
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: fake_home))
    return fake_home


def _config(tmp_path):
    return SimpleNamespace(
        repo_root=tmp_path / 'project',
        memory_root=tmp_path / 'home' / '.daecore' / 'memory',
    )


def _claude_project_dir_name(project_root):
    return re.sub(r'[^a-zA-Z0-9]', '-', str(project_root.resolve()))


def _reconciliation(
    epoch: int,
    *,
    positive_removed_paths: tuple[Path, ...] = (),
) -> NativeReconciliation:
    return NativeReconciliation(
        epoch_id=f'test-epoch-{epoch}',
        observed_at=_RECONCILIATION_BASE + timedelta(seconds=epoch * 10),
        minimum_epoch_separation=timedelta(seconds=10),
        positive_removed_paths=positive_removed_paths,
    )


def _grant_consent(*sources) -> None:
    from daecore.sync.consent import grant_install_sources

    grant_install_sources(list(sources))


def _select_consented_sources(home_dir):
    """Exercise the same full-discovery selection used by explicit catch-up."""
    from daecore.memory import native_import as ni

    discovered = ni.discover_native_memory_sources(
        home_dir,
        include_empty=True,
    )
    return ni.select_consented_native_memory_sources(
        discovered,
        state=memory_consent.consent_state(),
        include_all_consent=True,
    )


def _revoke_consent(source) -> None:
    from daecore.memory.consent import (
        consent_write_guard,
        save_consent_entries,
        utc_timestamp,
    )

    with consent_write_guard():
        entries = memory_consent.consent_state()
        entry = dict(entries[source.consent_key])
        entry['enabled'] = False
        entry['lifecycle'] = 'disconnected'
        entry['updated_at'] = utc_timestamp()
        entry['disconnected_at'] = entry['updated_at']
        entry['imported_count'] = 0
        entries[source.consent_key] = entry
        save_consent_entries(entries)


def _parse_every_chunk_as(monkeypatch, content: str) -> None:
    """Hand the importer each parsed chunk carrying ``content`` instead.

    A real parse never yields an oversized or blank chunk, so this is how the
    importer's own refusal of one is reached through a real import.
    """
    chunk_type = native_import.NativeMemoryChunk
    construct = chunk_type.__init__
    chunk_hash = 'sha256:' + hashlib.sha256(content.encode('utf-8')).hexdigest()

    def with_content(self, **fields):
        construct(self, **{**fields, 'content': content, 'chunk_hash': chunk_hash, 'header_length': 0})

    # Patch the published constructor itself, so every importer of the class
    # observes the injected result without depending on where it was bound.
    monkeypatch.setattr(chunk_type, '__init__', with_content)


def _import_native_file(root: Path, monkeypatch, text: str):
    """Import one consented Codex memory file holding exactly ``text``: the report and every record."""
    root.mkdir(parents=True, exist_ok=True)
    fake_home = _wire_home(monkeypatch, root)
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    (memory / 'MEMORY.md').write_bytes(text.encode('utf-8'))
    source = native_import.discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    config = _config(root)
    report = native_import.import_native_memory_sources(config, [source])
    store = MemoryStore(config)
    try:
        return report, store.list_records(include_inactive=True)
    finally:
        store.close()


def _file_version(config, record):
    """The record of the file one mirrored record came from, its members, or None while it has none."""
    from daecore.memory.records.origin_rights import mirrored_file

    store = MemoryStore(config)
    try:
        return store.database.read_imported_file(*mirrored_file(record.metadata))
    finally:
        store.close()


def _copy_mirror_rows(connection, record_id: str, count: int) -> None:
    """Seed independent identities in the real driver for population tests."""
    from daecore.evidence_identity import EvidenceKind, derive
    from daecore.memory.records.contracts import correction_revision_identity
    from daecore.memory.records.origin_rights import IMPORTED_SOURCE_UID_KEY

    source_prefix = 'daecore.test-fixture/imp/population/'
    connection.create_function('mirror_test_id', 1, lambda n: derive(EvidenceKind.IMPORTED, source_prefix + str(n)))
    connection.create_function('mirror_test_revision', 2,
                               lambda n, content: correction_revision_identity(
                                   derive(EvidenceKind.IMPORTED, source_prefix + str(n)), content))
    for table in ('records', 'record_queries'):
        columns = [row[1] for row in connection.execute(f'PRAGMA table_info({table})')]
        replacements = {
            'id': 'mirror_test_id(n)',
            'rowid': '(SELECT rowid FROM records WHERE id=mirror_test_id(n))',
            'incarnation_id': "printf('%064x', n)",
            'correction_revision_identity': 'mirror_test_revision(n, content)',
            'payload': "json_set(payload, '$.id', mirror_test_id(n), "
                       "'$.incarnation_id', printf('%064x', n), "
                       "'$.correction_revision_identity', mirror_test_revision(n, content), "
                       f"'$.metadata.{IMPORTED_SOURCE_UID_KEY}', '{source_prefix}' || n)",
        }
        names = ', '.join(f'"{column}"' for column in columns)
        values = ', '.join(replacements.get(column, f'"{column}"') for column in columns)
        connection.execute(
            'WITH RECURSIVE sequence(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM sequence WHERE n < ?) '
            f'INSERT INTO {table} ({names}) SELECT {values} FROM sequence '
            f'CROSS JOIN (SELECT * FROM {table} WHERE id=?)',
            (count, record_id),
        )
