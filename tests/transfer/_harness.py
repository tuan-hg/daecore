"""Two independent installations with distinct key custody and a shared export folder."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import socket
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from tests._helpers.memory_revisions import reviewed_revisions

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
IMPORT_SCRIPT = Path(__file__).with_name('_import_process.py')

SOURCE_USER = 'transfer-source-operator'
DESTINATION_USER = 'transfer-destination-operator'

OWNED_CONTENTS = (
    'The launcher distinguishes startup readiness from maintenance readiness.',
    'Never verify an index rebuild with an exit code; read one record back.',
    'Local custody is one coherent system across backup, restore, and relocate.',
)
NATIVE_CONTENT = 'A native note that becomes owned memory on the new device.'
CODEX_CONSENT_KEY = 'imported:codex'
CLAUDE_CONSENT_KEY = 'imported:claude-code:C--source-workspace'
CLAUDE_CONTENT = 'Use Decimal for money; a workspace-scoped native note.'


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        return int(probe.getsockname()[1])


@contextlib.contextmanager
def cli_operation(path: str) -> Iterator[None]:
    """Admit the engine the way the CLI dispatcher does for ``daecore <path>``."""
    from types import SimpleNamespace

    from daecore.operations.contract import Initiator
    from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES, operation_type_for_cli
    from daecore.operations.runtime import operation_scope

    if path == 'memory restore':
        operation_type = operation_type_for_cli(SimpleNamespace(cmd='memory', memory_cmd='restore', dry_run=False))
    else:
        (operation_type,) = CLI_ENTRYPOINT_OPERATION_TYPES[path]
    with operation_scope(operation_type, initiator=Initiator.CLI):
        yield


@contextlib.contextmanager
def canonical_mutation() -> Iterator[None]:
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
        initiator=Initiator.INTERNAL,
    ):
        yield


class TransferHomes:
    """Paths and environments for one source/destination pair."""

    def __init__(self, tmp_path: Path, *, source_user: str = SOURCE_USER) -> None:
        self.root = tmp_path
        # A second move re-uses a completed destination as its source, and that
        # home's master is derived from the operator name that created it.
        self.source_user = source_user
        self.source = tmp_path / 'source-home'
        self.destination = tmp_path / 'destination-home'
        self.exchange = tmp_path / 'exchange'
        self.source_codex_root = tmp_path / 'source-codex-native'
        self.destination_codex_root = tmp_path / 'destination-codex-native'
        self.source_claude_root = tmp_path / 'source-claude-native'
        self.destination_claude_root = tmp_path / 'destination-claude-native'
        self.workspace = tmp_path / 'workspace'
        self.exchange.mkdir(parents=True, exist_ok=True)
        # No child process may ever probe or stop the operator's daemon.
        self.daemon_port = free_port()

    # -- environments ------------------------------------------------------

    def env_for(self, home: Path, user: str) -> dict[str, str]:
        env = dict(os.environ)
        # Each home is a separate machine, so each gets its own platform
        # control plane (lifecycle gate, admission locks, maintenance state);
        # sharing one would let the source's live admission block the
        # destination's offline fence, which no real deployment can do.
        control = home.parent / f'{home.name}-control'
        env.update({
            'DAECORE_HOME': str(home),
            'LOCALAPPDATA': str(control / 'local-app-data'),
            'XDG_STATE_HOME': str(control / 'xdg-state'),
            'USERNAME': user,
            'USER': user,
            'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': '1',
            'DAECORE_DAEMON_PORT': str(self.daemon_port),
            'CODEX_HOME': str(
                self.source_codex_root if home == self.source else self.destination_codex_root
            ),
            # An installed-wheel rehearsal points every child interpreter at
            # the installed package instead of the source tree.
            'PYTHONPATH': os.environ.get('DAECORE_TRANSFER_TEST_PYTHONPATH', str(SRC)),
        })
        env.pop('DAECORE_CLASSIFIER_DIR', None)
        env.pop('DAECORE_DAEMON_URL', None)
        env.pop('DAECORE_CRASHPOINT', None)
        return env

    @contextlib.contextmanager
    def as_source(self) -> Iterator[None]:
        with mock.patch.dict(os.environ, self.env_for(self.source, self.source_user)):
            yield

    @contextlib.contextmanager
    def as_destination(self) -> Iterator[None]:
        with mock.patch.dict(os.environ, self.env_for(self.destination, DESTINATION_USER)):
            yield

    # -- seeding -----------------------------------------------------------

    def seed_source(
        self,
        *,
        imported: bool = True,
        owned: int = len(OWNED_CONTENTS),
        bulk_records: int = 0,
        bulk_bytes: int = 0,
        clock_step: timedelta = timedelta(minutes=1),
        native_files: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Populate the source with owned memory, history, and imported memory."""
        from daecore.config import load_config
        from daecore.memory.records.contracts import MemoryEventType
        from daecore.memory.records.schema import (
            MemoryEvent,
        )
        from daecore.memory.store import MemoryStore
        from tests._helpers.records import make_created_event, make_record

        with self.as_source():
            base = datetime(2026, 8, 30, 12, 0, tzinfo=UTC)
            contents = list(OWNED_CONTENTS[:owned])
            generator = random.Random(2026)
            for index in range(bulk_records):
                words = ' '.join(
                    generator.choice(('memory', 'transfer', 'continuity', 'evidence', 'custody'))
                    for _ in range(bulk_bytes // 8)
                )
                contents.append(f'bulk record {index}: {words}')
            records = [
                make_record(
                    content,
                    created_at=base + clock_step * index,
                    updated_at=base + clock_step * index,
                )
                for index, content in enumerate(contents)
            ]
            events = [
                make_created_event(record.id, at=record.created_at)
                for record in records
            ]
            if len(records) >= 2:
                events.append(
                    MemoryEvent(
                        record_id=records[0].id,
                        event_type=MemoryEventType.REINFORCED,
                        created_at=base + timedelta(hours=2),
                        reason=f'reinforced alongside {records[1].id}',
                        metadata={'peer': records[1].id},
                    )
                )
            config = load_config()
            store = MemoryStore(config)
            try:
                if records:
                    with canonical_mutation():
                        store.database.commit_record_events(records, events)
            finally:
                store.close()
            imported_ids: list[str] = []
            if imported:
                imported_ids = self._import_codex_source(native_files)
        source_records = self.read_store(self.source, self.source_user)['records']
        return {
            'owned_ids': sorted(record.id for record in records),
            'imported_ids': sorted(imported_ids),
            'record_ids': sorted([record.id for record in records] + imported_ids),
            'records': records,
            'native_contents': sorted(
                source_records[record_id].content for record_id in imported_ids
            ),
        }

    def _import_codex_source(self, native_files: dict[str, str] | None = None) -> list[str]:
        """Connect and mirror one Codex memory directory through the real path."""
        from daecore.sync.consent import apply_connect, plan_connect
        from daecore.sync.discovery import persist_native_discovery

        memories = self.source_codex_root / 'memories'
        memories.mkdir(parents=True, exist_ok=True)
        for name, body in (native_files or {'memory_summary.md': NATIVE_CONTENT}).items():
            (memories / name).write_text(body + '\n', encoding='utf-8')
        source = _codex_source(memories)
        persist_native_discovery([source], complete_scan=True)
        plan = plan_connect('codex')

        with canonical_mutation():
            outcome = apply_connect(plan)
        assert outcome.reconciled is True, outcome
        assert outcome.lifecycle == 'current', outcome
        return sorted(self._imported_ids_in(self.source, self.source_user))

    def add_claude_family(self) -> dict[str, Any]:
        """Connect one workspace-scoped Claude family on the source through the real path."""
        from daecore.sync.consent import apply_connect, plan_connect
        from daecore.sync.discovery import persist_native_discovery
        from daecore.workspace.registry import WorkspaceEntry, register_workspace
        from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry

        memory = self.source_claude_root / 'memory'
        memory.mkdir(parents=True, exist_ok=True)
        (memory / 'feedback_rules.md').write_text(CLAUDE_CONTENT + '\n', encoding='utf-8')
        workspace = self.root / 'source-workspace'
        (workspace / 'docs').mkdir(parents=True, exist_ok=True)
        (workspace / 'docs' / 'guide.md').write_text('# Guide\n\nA source corpus document.\n', encoding='utf-8')
        with self.as_source():
            before = set(self._imported_ids_in(self.source, self.source_user))
            register_workspace(
                WorkspaceEntry(
                    workspace_id='ws-source',
                    display_name='demo',
                    root_path=str(workspace),
                    added_at='2026-08-31T00:00:00Z',
                )
            )
            sync_authority_with_registry({'ws-source': docs_source_stanza('ws-source')})
            source = _claude_source(memory, workspace_id='ws-source')
            rows = persist_native_discovery(
                [source],
                complete_scan=True,
                workspace_display={'ws-source': 'demo'},
            )
            ref = next(row.source_ref for row in rows if row.consent_key == CLAUDE_CONSENT_KEY)
            plan = plan_connect(ref)

            with canonical_mutation():
                outcome = apply_connect(plan)
            assert outcome.reconciled is True, outcome
            assert outcome.lifecycle == 'current', outcome
            after = set(self._imported_ids_in(self.source, self.source_user))
            return {
                'source_ref': ref,
                'imported_ids': sorted(after - before),
                'record_ids': sorted(self.read_store(self.source, self.source_user)['records']),
            }

    def connect_local_claude_on_destination(self) -> Any:
        """Consent an independent destination-native Claude source."""
        from daecore.sync.consent import apply_connect, plan_connect
        from daecore.sync.discovery import persist_native_discovery

        memory = self.destination_claude_root / 'memory'
        memory.mkdir(parents=True, exist_ok=True)
        (memory / 'feedback_rules.md').write_text(
            'Destination Claude history is different from the exporting device.\n',
            encoding='utf-8',
        )
        destination_key = 'imported:claude-code:C--destination-workspace'
        with self.as_destination():
            rows = persist_native_discovery(
                [_claude_source(
                    memory,
                    workspace_id='ws-destination',
                    consent_key=destination_key,
                )],
                complete_scan=True,
                workspace_display={'ws-destination': 'destination'},
            )
            ref = next(row.source_ref for row in rows if row.consent_key == destination_key)
            plan = plan_connect(ref)

            with canonical_mutation():
                return apply_connect(plan)

    def _imported_ids_in(self, home: Path, user: str) -> list[str]:
        return [
            record_id
            for record_id, record in self.read_store(home, user)['records'].items()
            if record_id.startswith('imp_')
        ]

    def connect_local_codex_on_destination(self, *, native_files: dict[str, str] | None = None) -> Any:
        """Consent an independent destination-native Codex source."""
        from daecore.sync.consent import apply_connect, plan_connect
        from daecore.sync.discovery import persist_native_discovery

        memories = self.destination_codex_root / 'memories'
        memories.mkdir(parents=True, exist_ok=True)
        for name, body in (native_files or {
            'memory_summary.md': 'A different Codex memory that exists only on the destination.',
        }).items():
            (memories / name).write_bytes(body.encode('utf-8') + b'\n')
        source = _codex_source(memories)
        with self.as_destination():
            persist_native_discovery([source], complete_scan=True)
            plan = plan_connect('codex')

            with canonical_mutation():
                return apply_connect(plan)

    def seed_destination_disconnected_consent(self) -> None:
        """Write one real current-schema revoked source without creating a mirror."""
        from daecore.sync.consent import apply_disconnect, grant_install_sources, plan_disconnect
        from daecore.sync.discovery import persist_native_discovery

        memories = self.destination_codex_root / 'memories'
        memories.mkdir(parents=True, exist_ok=True)
        (memories / 'memory_summary.md').write_text(
            'A revoked local source whose consent bytes transfer must not change.\n',
            encoding='utf-8',
        )
        source = _codex_source(memories)
        with self.as_destination():
            persist_native_discovery(
                [source],
                complete_scan=True,
            )
            grant_install_sources([source])
            # Revoke through the public disconnect. No mirror was ever built, so
            # its owner's inventory is empty and removal never opens a store.
            with mock.patch(
                'daecore.memory.native_import.native_mirror_record_ids', return_value=(),
            ), mock.patch('daecore.memory.native_import.remove_native_mirror'):
                outcome = apply_disconnect(plan_disconnect('codex'))
            assert outcome.reconciled and outcome.lifecycle == 'disconnected', outcome

    def destination_record_ids(
        self,
        seeded: dict[str, Any],
        *,
        excluded_owned: set[str] | None = None,
    ) -> list[str]:
        """Return the published ids after proving the conversion is complete."""
        from daecore.memory.records.continuity_provenance import CONTINUITY_TRANSFER_SUBTYPE
        from daecore.memory.records.contracts import memory_id
        from daecore.memory.records.coordinates import Origin

        records = self.read_store(self.destination, DESTINATION_USER)['records']
        expected_owned = set(seeded['owned_ids']) - set(excluded_owned or ())
        assert expected_owned.issubset(records)
        assert not set(excluded_owned or ()) & set(records)
        assert not [record for record in records.values() if record.origin is Origin.IMPORTED]
        converted = {
            record.id for record in records.values()
            if record.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE
        }
        assert converted == {
            memory_id(content) for content in seeded['native_contents']
        } - set(seeded['owned_ids'])
        assert not set(seeded['imported_ids']) & set(records)
        return sorted(records)

    def add_native_records(
        self,
        contents: list[str],
        *,
        seeded: dict[str, Any],
        kind: str = 'codex',
        consent_key: str = CODEX_CONSENT_KEY,
        base: datetime | None = None,
    ) -> list[str]:
        """Add native mirror records under an already-consented family.

        The real import path owns discovery and parsing, and the round trip
        proves it end to end. A collapse test needs exact bodies instead, so
        these rows use the exact persisted shape that path writes, each the
        whole of its own note file on the old device, with that file's record
        placing it, so it can be cited.
        """
        from daecore.config import load_config
        from daecore.evidence_identity import EvidenceKind, derive
        from daecore.memory.consent import consent_state
        from daecore.memory.records.contracts import MemoryEventType
        from daecore.memory.records.coordinates import Origin
        from daecore.memory.records.schema import (
            MemoryEvent,
            MemoryRecord,
        )
        from daecore.memory.store import MemoryStore
        from daecore.time_utils import format_time

        at_base = base or datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
        created: list[str] = []
        with self.as_source():
            notes = Path(consent_state()[consent_key]['source_paths'][0])
            notes.mkdir(parents=True, exist_ok=True)
            store = MemoryStore(load_config())
            try:
                records = []
                events = []
                for index, content in enumerate(contents):
                    source_uid = 'native:' + hashlib.sha256(
                        f'{consent_key}\n{index}\n{content}'.encode()
                    ).hexdigest()[:32]
                    record_id = derive(EvidenceKind.IMPORTED, source_uid)
                    at = at_base + timedelta(minutes=index)
                    relative = f'note-{source_uid.removeprefix("native:")[:12]}.md'
                    note = notes / relative
                    note.write_bytes(content.encode('utf-8') + b'\n')
                    path = str(note)
                    records.append(MemoryRecord(
                        id=record_id,
                        content=content,
                        origin=Origin.IMPORTED,
                        origin_subtype=kind,
                        workspace_id=None,
                        evidence={'source_path': path, 'provenance': kind},
                        metadata={
                            '_daecore_provenance': kind,
                            '_daecore_source_path': path,
                            '_daecore_parser_source_path': path,
                            '_daecore_source_kind': kind,
                            '_daecore_source_consent_key': consent_key,
                            '_daecore_source_id': consent_state()[consent_key]['source_id'],
                            '_daecore_source_relative_path': relative,
                            '_daecore_source_uid': source_uid,
                            '_daecore_content_hash': (
                                'sha256:' + hashlib.sha256(note.read_bytes()).hexdigest()
                            ),
                            '_daecore_chunk_hash': (
                                'sha256:' + hashlib.sha256(content.encode('utf-8')).hexdigest()
                            ),
                            '_daecore_imported_at': format_time(at),
                        },
                        created_at=at,
                        updated_at=at,
                    ))
                    events.append(MemoryEvent(
                        record_id=record_id,
                        event_type=MemoryEventType.CREATED,
                        created_at=at,
                        reason='native external memory imported',
                    ))
                    created.append(record_id)
                with canonical_mutation():
                    for record, event in zip(records, events, strict=True):
                        _commit_whole_note(store, record, event)
            finally:
                store.close()
        seeded['native_contents'] = sorted(seeded['native_contents'] + list(contents))
        seeded['imported_ids'] = sorted(seeded['imported_ids'] + created)
        seeded['record_ids'] = sorted(seeded['record_ids'] + created)
        return created

    def resync_native_record(self, record_id: str, content: str) -> None:
        """Rewrite one native record's note file and re-sync the record to it,
        as the importer does when the file changes: same identity, new words."""
        from daecore.config import load_config
        from daecore.memory.records.contracts import (
            MemoryEventType,
            correction_revision_identity,
        )
        from daecore.memory.records.schema import MemoryEvent
        from daecore.memory.store import MemoryStore
        from daecore.time_utils import utc_now

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                record = store.get(record_id)
                assert record is not None
                note = Path(record.metadata['_daecore_source_path'])
                note.write_bytes(content.encode('utf-8') + b'\n')
                record.content = content
                record.correction_revision_identity = correction_revision_identity(record_id, content)
                record.metadata = {
                    **record.metadata,
                    '_daecore_content_hash': 'sha256:' + hashlib.sha256(note.read_bytes()).hexdigest(),
                    '_daecore_chunk_hash': 'sha256:' + hashlib.sha256(content.encode('utf-8')).hexdigest(),
                }
                record.updated_at = max(utc_now(), record.updated_at)
                event = MemoryEvent(
                    record_id=record_id, event_type=MemoryEventType.CREATED,
                    created_at=record.updated_at, reason='native external memory refreshed',
                )
                with canonical_mutation():
                    _commit_whole_note(store, record, event)
            finally:
                store.close()

    def append_source_refresh_events(self, record_id: str, *, count: int) -> int:
        """Replay the ``CREATED`` events a re-synced native mirror accumulates."""
        from daecore.config import load_config
        from daecore.memory.records.contracts import MemoryEventType
        from daecore.memory.records.schema import MemoryEvent
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                record = store.get(record_id)
                assert record is not None
                events = [
                    MemoryEvent(
                        record_id=record_id,
                        event_type=MemoryEventType.CREATED,
                        created_at=record.created_at + timedelta(days=7 * (index + 1)),
                        reason='native external memory refreshed',
                    )
                    for index in range(count)
                ]
                with canonical_mutation():
                    store.database.commit_record_events([record], events)
            finally:
                store.close()
        return count

    def credit_source_deliveries(self, record_id: str, *, days: int = 3) -> int:
        """Serve one owned record on ``days`` distinct days, the way recall does.

        Credited top-rank deliveries on enough distinct days are exactly what
        earns automatic long retention, so this is the only honest way to set
        up a record whose long tier was earned.
        """
        from daecore.config import load_config
        from daecore.memory.records.contracts import MemoryEventType
        from daecore.memory.records.lifecycle import (
            RETURN_RANK_METADATA_KEY,
            materialize_lifecycle,
        )
        from daecore.memory.records.schema import MemoryEvent
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                record = store.get(record_id)
                assert record is not None
                events = [
                    MemoryEvent(
                        record_id=record_id,
                        event_type=MemoryEventType.RETURNED,
                        created_at=record.created_at + timedelta(days=index + 1),
                        reason='recall response written',
                        metadata={
                            'response_id': f'resp-{index}',
                            'incarnation_id': record.incarnation_id,
                            'occurrence_id': f'occ-{index}',
                            RETURN_RANK_METADATA_KEY: 1,
                        },
                    )
                    for index in range(days)
                ]
                history = [
                    *store.subject_events_for_record(record_id), *events,
                ]
                materialize_lifecycle(
                    record, events=history, undone=store.database.undone_effects_for_record(record_id),
                    now=events[-1].created_at,
                )
                with canonical_mutation():
                    store.database.commit_record_events([record], events)
            finally:
                store.close()
        return days

    def stamp_source_event_attribution(
        self,
        record_id: str,
        *,
        client: str,
        model: str,
        session: str,
    ) -> None:
        """Write one state-establishing event with the attribution a real write
        carries: who asked, which model answered, and on which session. An
        exact repeat reaffirms the record."""
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    store.remember(store.get(record_id).content, author=MemoryAuthor(client=client, model=model, session=session))
            finally:
                store.close()

    def skew_source_clock_forward(self, *, ahead: timedelta) -> list[str]:
        """Move every owned record and event on the source into our future.

        A destination cannot tell a genuinely future memory from an exporting device whose
        clock is wrong; what it can tell is how far ahead the whole bundle sits.
        """
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore
        from daecore.time_utils import utc_now
        from tests._helpers.memory_state import set_exact_record_state

        moved: list[str] = []
        with self.as_source():
            store = MemoryStore(load_config())
            try:
                base = utc_now() + ahead
                records = [
                    record for record in store.list_records() if record.is_owned
                ]
                for index, record in enumerate(records):
                    record.created_at = base + timedelta(minutes=index)
                    record.updated_at = record.created_at
                    moved.append(record.id)
                set_exact_record_state(store, records)
            finally:
                store.close()
        return moved

    def append_source_lifecycle_event(self, record_id: str, *, event_type: str) -> None:
        """Write an owned-lifecycle event onto a mirror, which cannot earn one."""
        from daecore.config import load_config
        from daecore.memory.records.contracts import MemoryEventType
        from daecore.memory.records.schema import MemoryEvent
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                record = store.get(record_id)
                assert record is not None
                with canonical_mutation():
                    store.database.commit_record_events([record], [MemoryEvent(
                        record_id=record_id,
                        event_type=MemoryEventType(event_type),
                        created_at=record.updated_at,
                        reason='hand-written event a mirror cannot earn',
                    )])
            finally:
                store.close()

    def retire_on_source(self, record_id: str) -> None:
        """Retire one owned record on the source with no replacement, so it travels as history."""
        from daecore.config import load_config
        from daecore.memory.correction import supersede_record
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    supersede_record(store, record_id, CorrectionRequest(
                        reason='retired on the source', author=MemoryAuthor(client='test-runtime'),
                        expected_revisions=reviewed_revisions(store, record_id),
                    ))
            finally:
                store.close()

    def link_owned_record_to(
        self,
        content: str,
        target_id: str,
        *,
        seeded: dict[str, Any],
    ) -> str:
        """Add one owned record whose durable link names ``target_id``."""
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore
        from tests._helpers.records import make_created_event, make_record

        with self.as_source():
            record = make_record(content, evidence={'related': [target_id]})
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    store.database.commit_record_events(
                        [record], [make_created_event(record.id, at=record.created_at)],
                    )
            finally:
                store.close()
        seeded['owned_ids'] = sorted(seeded['owned_ids'] + [record.id])
        seeded['record_ids'] = sorted(seeded['record_ids'] + [record.id])
        return record.id

    def backup_destination(self, destination_path: Path) -> Path:
        """Take one same-installation checkpoint through the real backup path."""
        from daecore.cli.commands.memory.backup import _run_backup
        from daecore.config import load_config

        with self.as_destination(), cli_operation('memory backup'):
            outcome = _run_backup(load_config(), destination_path, machine=False)
        assert outcome.ok, outcome.detail
        return Path(outcome.destination)

    def restore_destination(self, checkpoint: Path) -> Any:
        """Restore that checkpoint through the real restore path."""
        from daecore.cli.commands.memory.backup import _plan_restore, _run_restore
        from daecore.config import load_config
        from tests._helpers.model_stubs import model_free_release_stack

        with self.as_destination(), model_free_release_stack(), cli_operation('memory restore'):
            config = load_config()
            engine, plan = _plan_restore(config, checkpoint)
            outcome = _run_restore(config, engine, plan, machine=False)
        assert outcome.ok, outcome.detail
        return outcome

    def converted_id(self, content: str) -> str:
        """The owned identity one native body becomes on the destination."""
        from daecore.memory.records.contracts import memory_id

        return memory_id(content)

    def annotate_source_record(
        self,
        record_id: str,
        note: str,
    ) -> dict[str, Any]:
        """Append one operator note to a source record through the real verb."""
        from daecore.config import load_config
        from daecore.memory.annotation_writes import annotate_record
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    return annotate_record(
                        store, record_id, content=note, author=MemoryAuthor(client='test-runtime'),
                        expected_revisions=reviewed_revisions(store, record_id),
                    )
            finally:
                store.close()

    def revise_source_note(
        self,
        record_id: str,
        *,
        note_id: str,
        content: str | None = None,
    ) -> dict[str, Any]:
        """Edit one source note through the real verb, or withdraw it when ``content`` is None."""
        from daecore.config import load_config
        from daecore.memory.annotation_writes import edit_annotation, withdraw_annotation
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    if content is None:
                        return withdraw_annotation(
                            store, record_id, note_id=note_id,
                            expected_revisions=reviewed_revisions(store, record_id),
                        )
                    return edit_annotation(
                        store, record_id, note_id=note_id, content=content,
                        author=MemoryAuthor(client='test-runtime'), expected_revisions=reviewed_revisions(store, record_id),
                    )
            finally:
                store.close()

    def remember_on_source(
        self, content: str, *, citations: tuple[Any, ...] = (), corpus_resolver: Any = None,
    ) -> str:
        """Write one owned record on the source through the ordinary write path.

        ``corpus_resolver`` stands in for the source's serving index when a
        citation names a document.
        """
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    return store.remember(
                        content, citations=citations, corpus_resolver=corpus_resolver,
                    ).record.id
            finally:
                store.close()

    def supersede_on_source(self, record_id: str, replacement: str) -> str:
        """Correct one owned record on the source; returns the winner's identity."""
        from daecore.config import load_config
        from daecore.memory.correction import supersede_record
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    winner = store.remember(replacement).record
                    supersede_record(
                        store, record_id,
                        CorrectionRequest(
                            reason='corrected on the source', author=MemoryAuthor(client='test-runtime'),
                            expected_revisions=reviewed_revisions(store, record_id, winner=winner, winner_created=True),
                        ), replacement=Replacement(winner, created=True, activate=True),
                    )
                    return winner.id
            finally:
                store.close()

    def hold_source_record(self, record_id: str) -> None:
        """Quarantine one source record the way payload validation would."""
        with self.as_source():
            self._hold_record(record_id)

    def hold_destination_record(self, record_id: str) -> None:
        """Quarantine one destination record the way payload validation would."""
        with self.as_destination():
            self._hold_record(record_id)

    @staticmethod
    def _hold_record(record_id: str) -> None:
        from daecore.config import load_config
        from daecore.memory.canonical.record_holds import (
            PayloadFailure,
            create_hold,
            runtime_identity,
        )
        from daecore.memory.store import MemoryStore
        from daecore.schema_versions import MEMORY_SCHEMA_VERSION

        store = MemoryStore(load_config())
        try:
            with canonical_mutation():
                conn = store.database._connection()
                conn.execute('BEGIN IMMEDIATE')
                created = create_hold(
                    conn,
                    record_id=record_id,
                    raw_payload={'id': record_id},
                    failure=PayloadFailure('test-hold', MEMORY_SCHEMA_VERSION),
                    current_runtime_identity=runtime_identity(),
                )
                conn.commit()
                assert created
        finally:
            store.close()

    def corrupt_source_record(self, record_id: str) -> None:
        """Damage one stored payload the way a torn write would."""
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore

        with self.as_source():
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    conn = store.database._connection()
                    conn.execute('BEGIN IMMEDIATE')
                    conn.execute(
                        'UPDATE records SET payload = ? WHERE id = ?',
                        (f'{{"id": "{record_id}", "body": ', record_id),
                    )
                    conn.commit()
            finally:
                store.close()

    def seed_destination_corpus_delivery(self) -> None:
        """Settle one corpus-only recall delivery: retrieval history without any memory record."""
        from datetime import UTC, datetime

        from daecore.config import load_config
        from daecore.memory.store import MemoryStore

        now = datetime.now(UTC).isoformat(timespec='seconds')
        with self.as_destination():
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    outcome = store.database.commit_return(
                        response_id='receipt-corpus-only',
                        committed_at=now,
                        occurrence={
                            'occurrence_id': 'occ-corpus-only',
                            'created_at': now,
                            'schema_version': 1,
                        },
                        links=[{
                            'memory_id': 'corp_' + 'a1' * 32,
                            'kind': 'source_projection',
                            'final_rank': 1,
                        }],
                        records=[],
                        events=[],
                    )
                assert outcome == 'committed', outcome
            finally:
                store.close()

    def set_source_family_lifecycle(self, lifecycle: str) -> None:
        from daecore.memory.consent import CONSENT_FILENAME

        path = self.source / CONSENT_FILENAME
        document = json.loads(path.read_text(encoding='utf-8'))
        for entry in document['sources']:
            entry['lifecycle'] = lifecycle
            entry['enabled'] = lifecycle in {'current', 'pending'}
            if lifecycle == 'disconnected':
                entry['disconnected_at'] = '2026-08-31T00:00:00Z'
                entry['imported_count'] = 0
        path.write_text(json.dumps(document, indent=2), encoding='utf-8')

    def seed_destination_record(self, content: str = 'A record the destination already holds.') -> str:
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore
        from tests._helpers.records import make_created_event, make_record

        with self.as_destination():
            record = make_record(content)
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    store.database.commit_record_events(
                        [record], [make_created_event(record.id, at=record.created_at)],
                    )
            finally:
                store.close()
        return record.id

    def destination_master(self) -> bytes:
        from daecore.config import load_config
        from daecore.security.key_material import bootstrap_master

        with self.as_destination():
            return bytes(bootstrap_master(config=load_config(), home=self.destination).key)

    def destination_memory_faults(self) -> dict[str, int]:
        """The fault counts Doctor's Memory links check reports for the destination's store.

        ``consistency_faults`` totals every fault, the reference-index ones included.
        """
        from tests._helpers.assurance import memory_faults

        return memory_faults(self.destination, self.destination_master())

    def seal_destination_erasure(self, record_id: str, incarnation_id: str, *, succession=None) -> int:
        """Record a completed permanent erasure of one identity on the destination."""
        from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope
        from tests._helpers.erasure import seal_erasure

        master = self.destination_master()
        with self.as_destination(), operation_scope(
            'daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER,
        ):
            with ErasureAuthority.open(self.destination, master_key=master, create=True) as authority:
                return seal_erasure(
                    authority,
                    [ErasureTarget(record_id, incarnation_id)],
                    request_id='fg_' + hashlib.sha256(record_id.encode()).hexdigest()[:32],
                    at=datetime.now(tz=UTC),
                    successions={record_id: succession} if succession is not None else None,
                )

    def schedule_source_forget(self, record_id: str) -> str:
        """Order one owned record erased on the source, with the ordinary grace delay."""
        from daecore.config import load_config
        from daecore.memory.forget import plan_forget, schedule_forget
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope

        with self.as_source(), operation_scope('daecore.cli.forget.schedule', initiator=Initiator.CLI):
            config = load_config()
            request = schedule_forget(config, plan_forget(config, reference=record_id))
            return request.request_id

    def sweep_source_forgets(self) -> list[str]:
        """Run the due-erasure sweep on the source as if the grace delay had passed."""
        from daecore.config import load_config
        from daecore.memory.forget import FORGET_DELAY, execute_due_forgets
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope

        with self.as_source(), operation_scope(
            'daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER,
        ):
            executed = execute_due_forgets(
                load_config(), now=datetime.now(tz=UTC) + FORGET_DELAY + timedelta(minutes=1),
            )
            return [item.request_id for item in executed]

    def seal_source_erasure(self, record_id: str, incarnation_id: str) -> int:
        """Seal a permanent erasure marker on the source without applying it to the store."""
        from daecore.config import load_config
        from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope
        from daecore.security.key_material import bootstrap_master
        from tests._helpers.erasure import seal_erasure

        with self.as_source(), operation_scope(
            'daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER,
        ):
            master = bytes(bootstrap_master(config=load_config(), home=self.source).key)
            with ErasureAuthority.open(self.source, master_key=master, create=True) as authority:
                return seal_erasure(
                    authority,
                    [ErasureTarget(record_id, incarnation_id)],
                    request_id='fg_' + hashlib.sha256(record_id.encode()).hexdigest()[:32],
                    at=datetime.now(tz=UTC),
                )

    def converge_source_erasure(self) -> None:
        """Open the source store the ordinary way so sealed markers are applied."""
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope

        with self.as_source(), operation_scope(
            'daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER,
        ):
            MemoryStore(load_config()).close()

    def prepare_destination(self) -> None:
        """Register a workspace with a document that has never been indexed."""
        from daecore.workspace.registry import WorkspaceEntry, register_workspace
        from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry

        docs = self.workspace / 'docs'
        docs.mkdir(parents=True, exist_ok=True)
        (docs / 'guide.md').write_text('# Guide\n\nA destination corpus document.\n', encoding='utf-8')
        with self.as_destination():
            register_workspace(
                WorkspaceEntry(
                    workspace_id='ws-destination',
                    display_name='destination',
                    root_path=str(self.workspace),
                    added_at='2026-08-31T00:00:00Z',
                )
            )
            sync_authority_with_registry({'ws-destination': docs_source_stanza('ws-destination')})

    # -- running -----------------------------------------------------------

    def import_child(self, path, code, *, crash_at=None):
        """Run an independent destination interpreter, supplying its code only over stdin."""
        env = self.env_for(self.destination, DESTINATION_USER)
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT), env['PYTHONPATH']])
        if crash_at:
            env['DAECORE_CRASHPOINT'] = f'drill:{crash_at}'
        return subprocess.run([sys.executable, str(IMPORT_SCRIPT), str(path)], input=code.reveal() + '\n',
                              text=True, capture_output=True, cwd=ROOT, env=env, timeout=300)

    @contextlib.contextmanager
    def receiving(self, *, embedding_value=0.1) -> Iterator[Any]:
        """Destination environment plus the model-free index build stack."""
        from tests._helpers.embedders import FakeEmbedder
        from tests._helpers.model_stubs import model_free_release_stack

        with self.as_destination(), model_free_release_stack(embedder=FakeEmbedder(dim=768, value=embedding_value)):
            from daecore.config import load_config

            yield load_config()

    def export(self, *, approve=lambda preview: True, **options):
        from daecore.config import load_config
        from daecore.transfer.export import export_memories
        from daecore.transfer.export_file import KdfCost

        codes = []
        options.setdefault('kdf_cost', KdfCost(memory_kib=64, iterations=1, lanes=1))
        with self.as_source(), cli_operation('memory export'):
            exported = export_memories(load_config(), folder=self.exchange, approve=approve,
                                       show_code=lambda code, _: codes.append(code), **options)
        return exported, next(iter(codes), None)

    def import_file(self, path, code, *, approve=lambda preview: True, **options):
        from daecore.transfer.import_flow import import_memories

        options.setdefault('enter_code', lambda *_: code.reveal())
        with self.receiving() as config, cli_operation('memory import'):
            return import_memories(config, file=path, approve=approve, **options)

    def move(self, *, approve=lambda preview: True):
        exported, code = self.export()
        added = self.import_file(exported.path, code, approve=approve) if exported.ok else None
        return exported, added

    def capture_snapshot(self, export_id, created_at):
        from daecore.config import load_config
        from daecore.operation_files import WorkArea
        from daecore.security.key_material import derive_transfer_key, resolve_master
        from daecore.transfer.export_payload import ExportManifest
        from daecore.transfer.snapshot import capture_source_snapshot

        with self.as_source(), cli_operation('memory export'):
            config = load_config()
            key = bytes(resolve_master(config=config, home=self.source).key)
            with WorkArea(self.source).allocate('export', reason='snapshot comparison') as work:
                snapshot = capture_source_snapshot(config, export_id=export_id, created_at=created_at,
                                                   staging_path=work.payload, transfer_key=derive_transfer_key(key),
                                                   master_key=key)
                with contextlib.closing(snapshot.staging):
                    return ExportManifest.for_snapshot(snapshot, device_label='Source'), list(snapshot.member_lines())

    # -- inspection --------------------------------------------------------

    def read_store(self, home: Path, user: str) -> dict[str, Any]:
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore, StoreNotProvisionedError

        with mock.patch.dict(os.environ, self.env_for(home, user)):
            try:
                store = MemoryStore(load_config(), create=False, recovery_ro=True)
            except StoreNotProvisionedError:
                return {'provisioned': False, 'records': {}, 'events': 0}
            records: dict[str, Any] = {}
            events: list[Any] = []
            meta: dict[str, Any] = {}
            try:
                for kind, item in store.database.iter_transfer_snapshot():
                    if kind == 'meta':
                        meta = item
                    elif kind == 'record':
                        records[item.id] = item
                    elif kind == 'event':
                        events.append(item)
                revisions = {record_id: store.observe(record_id).memory_revision for record_id in records}
            finally:
                store.close()
        return {
            'provisioned': True,
            'records': records,
            'event_list': events,
            'memory_revisions': revisions,
            'events': meta.get('event_count'),
        }

    def ledger_bytes(self, home: Path) -> bytes | None:
        """The native-source consent file exactly as it sits on disk."""
        from daecore.memory.consent import CONSENT_FILENAME

        path = home / CONSENT_FILENAME
        return path.read_bytes() if path.is_file() else None

    def index_memory_ids(self, home: Path, user: str) -> set[str]:
        from daecore.config import load_config
        from daecore.security.key_material import derive_index_key, resolve_master
        from daecore.storage.index.connections import open_db_readonly
        from daecore.storage.index.pointer import resolve_index_path

        with mock.patch.dict(os.environ, self.env_for(home, user)):
            config = load_config()
            master = resolve_master(config=config, home=home)
            conn = open_db_readonly(
                resolve_index_path(Path(config.index_path)),
                encryption_key=derive_index_key(bytes(master.key)),
                allow_wal=True,
            )
            try:
                return {
                    str(row[0])
                    for row in conn.execute(
                        'SELECT memory_id FROM chunks WHERE memory_id IS NOT NULL'
                    ).fetchall()
                }
            finally:
                conn.close()

    def maintenance_status(self) -> Any:
        from daecore.daemon.maintenance.status import read_maintenance_status

        with self.as_destination():
            return read_maintenance_status()

    def pending_imports(self) -> list[Path]:
        from daecore.paths import import_state_paths

        return import_state_paths(self.destination)

    def source_staging_paths(self) -> list[Path]:
        return sorted((self.source / 'work').glob('export-*'))

    @staticmethod
    def store_sha256(home: Path) -> str:
        return hashlib.sha256((home / 'projects' / 'default' / 'store.enc').read_bytes()).hexdigest()

    def files_containing(self, needle: bytes, *, under: Path | None = None) -> list[Path]:
        """Every file under ``under`` (default: the test root) carrying ``needle``."""
        found: list[Path] = []
        for path in (under or self.root).rglob('*'):
            if path.is_file():
                try:
                    if needle in path.read_bytes():
                        found.append(path)
                except OSError:
                    continue
        return found


def _commit_whole_note(store, record, event) -> None:
    """Write a native record that is the whole of its note file, with the file record placing it there; any other
    memory the file held waits for withdrawal, as a sync leaves it."""
    from types import SimpleNamespace

    source_id = record.metadata['_daecore_source_id']
    relative = record.metadata['_daecore_source_relative_path']
    note = Path(record.metadata['_daecore_source_path']).read_bytes()
    before = store.database.read_imported_file(source_id, relative)
    others = sorted({*(member.record_id for member in (before.members if before else ())),
                     *(before.awaiting if before else ())} - {record.id})
    words = record.content.encode('utf-8')
    store.database.commit_native_file(
        [record], [event], source_id=source_id, path=relative, digest=hashlib.sha256(note).hexdigest(),
        imported_at=record.updated_at.timestamp(),
        members=[SimpleNamespace(record_id=record.id, incarnation_id=record.incarnation_id,
                                 passage_digest=hashlib.sha256(words).hexdigest(), words_start=0,
                                 words_end=len(words))],
        awaiting=others)


def _codex_source(memories: Path):
    from types import SimpleNamespace

    return SimpleNamespace(
        kind='codex',
        consent_key=CODEX_CONSENT_KEY,
        workspace_id=None,
        path=memories,
        files=(),
        segment_key='',
        readable=True,
        scan_complete=True,
    )


def _claude_source(
    memory: Path,
    *,
    workspace_id: str,
    consent_key: str = CLAUDE_CONSENT_KEY,
):
    from types import SimpleNamespace

    return SimpleNamespace(
        kind='claude-code',
        consent_key=consent_key,
        workspace_id=workspace_id,
        path=memory,
        files=(),
        segment_key='',
        readable=True,
        scan_complete=True,
    )
