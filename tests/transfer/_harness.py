"""Two isolated installations with distinct key custody, in one test.

The source and destination homes live under one ``tmp_path``. Each is
addressed by switching ``DAECORE_HOME`` and the machine-key username, so the
development master derived for one home can never open the other. The source
side of a transfer runs in a separate interpreter through
``_sender_process.py``; the destination side runs in the test process so its
approvals and progress can be observed directly. Crash drills run the
destination in its own interpreter through ``_receiver_process.py``.

Imported memory is produced by the real native import over a Codex memory
directory. Transfer re-keys that mirror as historical evidence, so a
different native source on the destination can coexist without overwriting
the old machine's records.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
SENDER_SCRIPT = Path(__file__).with_name('_sender_process.py')
RECEIVER_SCRIPT = Path(__file__).with_name('_receiver_process.py')

SOURCE_USER = 'transfer-source-operator'
DESTINATION_USER = 'transfer-destination-operator'

OWNED_CONTENTS = (
    'The launcher distinguishes startup readiness from maintenance readiness.',
    'Never verify an index rebuild with an exit code; read one record back.',
    'Local custody is one coherent system across backup, restore, and relocate.',
)
IMPORTED_CONTENT = 'An imported native note that must keep its imp_ identity.'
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
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import _cli_types
    from daecore.operations.runtime import operation_scope

    (operation_type,) = _cli_types(path)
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

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.source = tmp_path / 'source-home'
        self.destination = tmp_path / 'destination-home'
        self.receive_file = tmp_path / 'exchange' / 'receive.json'
        self.source_codex_root = tmp_path / 'source-codex-native'
        self.destination_codex_root = tmp_path / 'destination-codex-native'
        self.source_claude_root = tmp_path / 'source-claude-native'
        self.destination_claude_root = tmp_path / 'destination-claude-native'
        self.workspace = tmp_path / 'workspace'
        self.receive_file.parent.mkdir(parents=True, exist_ok=True)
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
        with mock.patch.dict(os.environ, self.env_for(self.source, SOURCE_USER)):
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
    ) -> dict[str, Any]:
        """Populate the source with owned memory, history, and imported memory."""
        from daecore.config import load_config
        from daecore.memory.schema import (
            MemoryEdge,
            MemoryEdgeType,
            MemoryEvent,
            MemoryEventType,
            TierMode,
            memory_edge_id,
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
                    tier_mode=TierMode.PINNED_LONG,
                    created_at=base + timedelta(minutes=index),
                    updated_at=base + timedelta(minutes=index),
                    observed_at=base + timedelta(minutes=index),
                )
                for index, content in enumerate(contents)
            ]
            events = [make_created_event(record.id, at=record.created_at) for record in records]
            edges: dict[str, MemoryEdge] = {}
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
                edge = MemoryEdge(
                    id=memory_edge_id(records[0].id, records[1].id, MemoryEdgeType.COACTIVATED),
                    source_id=records[0].id,
                    target_id=records[1].id,
                    edge_type=MemoryEdgeType.COACTIVATED,
                    weight=1.0,
                    activation_count=1,
                    created_at=base + timedelta(hours=2),
                    updated_at=base + timedelta(hours=2),
                    metadata={},
                )
                edges[edge.id] = edge
            config = load_config()
            store = MemoryStore(config)
            try:
                with canonical_mutation():
                    store.backend.commit_record_events(records, events, edges=edges or None)
            finally:
                store.close()
            imported_ids: list[str] = []
            if imported:
                imported_ids = self._import_codex_source()
        source_records = self.read_store(self.source, SOURCE_USER)['records']
        return {
            'owned_ids': sorted(record.id for record in records),
            'imported_ids': sorted(imported_ids),
            'record_ids': sorted([record.id for record in records] + imported_ids),
            'events': len(events) + len(imported_ids),
            'edges': len(edges),
            'families': 1 if imported else 0,
            'records': records,
            'imported_semantics': sorted(
                (source_records[record_id].content, source_records[record_id].incarnation_id)
                for record_id in imported_ids
            ),
        }

    def _import_codex_source(self) -> list[str]:
        """Connect and mirror one Codex memory directory through the real path."""
        from daecore.config import load_config
        from daecore.memory.native_import import (
            consent_state,
            import_native_memory_sources,
        )
        from daecore.sync.consent import apply_connect, plan_connect
        from daecore.sync.discovery import persist_native_discovery

        memories = self.source_codex_root / 'memories'
        memories.mkdir(parents=True, exist_ok=True)
        (memories / 'memory_summary.md').write_text(IMPORTED_CONTENT + '\n', encoding='utf-8')
        source = _codex_source(memories)
        persist_native_discovery([source], complete_scan=True, existing_consent=consent_state())
        plan = plan_connect('codex')

        def _import(sources):
            return import_native_memory_sources(load_config(), sources, classifier=None)

        with canonical_mutation(), mock.patch('daecore.sync.consent._import_sources', side_effect=_import):
            outcome = apply_connect(plan)
        assert outcome.reconciled is True, outcome
        assert outcome.lifecycle == 'current', outcome
        return sorted(self._imported_ids_in(self.source, SOURCE_USER))

    def add_claude_family(self) -> dict[str, Any]:
        """Connect one workspace-scoped Claude family on the source through the real path."""
        from daecore.config import load_config
        from daecore.memory.native_import import consent_state, import_native_memory_sources
        from daecore.sync.consent import apply_connect, plan_connect
        from daecore.sync.discovery import persist_native_discovery
        from daecore.sync.identity import mint_native_source_ref
        from daecore.workspace.registry import WorkspaceEntry, register_workspace
        from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry

        memory = self.source_claude_root / 'memory'
        memory.mkdir(parents=True, exist_ok=True)
        (memory / 'feedback_rules.md').write_text(CLAUDE_CONTENT + '\n', encoding='utf-8')
        workspace = self.root / 'source-workspace'
        (workspace / 'docs').mkdir(parents=True, exist_ok=True)
        (workspace / 'docs' / 'guide.md').write_text('# Guide\n\nA source corpus document.\n', encoding='utf-8')
        with self.as_source():
            before = set(self._imported_ids_in(self.source, SOURCE_USER))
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
            persist_native_discovery(
                [source],
                complete_scan=True,
                workspace_display={'ws-source': 'demo'},
                existing_consent=consent_state(),
            )
            ref = mint_native_source_ref(
                kind='claude-code',
                consent_key=CLAUDE_CONSENT_KEY,
                workspace_display='demo',
                workspace_id='ws-source',
            )
            plan = plan_connect(ref)

            def _import(sources):
                return import_native_memory_sources(load_config(), sources, classifier=None)

            with canonical_mutation(), mock.patch('daecore.sync.consent._import_sources', side_effect=_import):
                outcome = apply_connect(plan)
            assert outcome.reconciled is True, outcome
            assert outcome.lifecycle == 'current', outcome
            after = set(self._imported_ids_in(self.source, SOURCE_USER))
            return {
                'source_ref': ref,
                'imported_ids': sorted(after - before),
                'record_ids': sorted(self.read_store(self.source, SOURCE_USER)['records']),
            }

    def connect_local_claude_on_destination(self) -> Any:
        """Consent an independent destination-native Claude source."""
        from daecore.config import load_config
        from daecore.memory.native_import import consent_state, import_native_memory_sources
        from daecore.sync.consent import apply_connect, plan_connect
        from daecore.sync.discovery import persist_native_discovery

        memory = self.destination_claude_root / 'memory'
        memory.mkdir(parents=True, exist_ok=True)
        (memory / 'feedback_rules.md').write_text(
            'Destination Claude history is different from the source machine.\n',
            encoding='utf-8',
        )
        destination_key = 'imported:claude-code:C--destination-workspace'
        with self.as_destination():
            persist_native_discovery(
                [_claude_source(
                    memory,
                    workspace_id='ws-destination',
                    consent_key=destination_key,
                )],
                complete_scan=True,
                workspace_display={'ws-destination': 'destination'},
                existing_consent=consent_state(),
            )
            from daecore.sync.identity import mint_native_source_ref

            ref = mint_native_source_ref(
                kind='claude-code',
                consent_key=destination_key,
                workspace_display='destination',
                workspace_id='ws-destination',
            )
            plan = plan_connect(ref)

            def _import(sources):
                return import_native_memory_sources(load_config(), sources, classifier=None)

            with canonical_mutation(), mock.patch('daecore.sync.consent._import_sources', side_effect=_import):
                return apply_connect(plan)

    def _imported_ids_in(self, home: Path, user: str) -> list[str]:
        return [
            record_id
            for record_id, record in self.read_store(home, user)['records'].items()
            if record_id.startswith('imp_')
        ]

    def connect_local_codex_on_destination(self) -> Any:
        """Consent an independent destination-native Codex source."""
        from daecore.config import load_config
        from daecore.memory.native_import import consent_state, import_native_memory_sources
        from daecore.sync.consent import apply_connect, plan_connect
        from daecore.sync.discovery import persist_native_discovery

        memories = self.destination_codex_root / 'memories'
        memories.mkdir(parents=True, exist_ok=True)
        (memories / 'memory_summary.md').write_text(
            'A different Codex memory that exists only on the destination.\n',
            encoding='utf-8',
        )
        source = _codex_source(memories)
        with self.as_destination():
            persist_native_discovery([source], complete_scan=True, existing_consent=consent_state())
            plan = plan_connect('codex')

            def _import(sources):
                return import_native_memory_sources(load_config(), sources, classifier=None)

            with canonical_mutation(), mock.patch('daecore.sync.consent._import_sources', side_effect=_import):
                return apply_connect(plan)

    def disconnect_history_on_destination(self, *, discovered: bool) -> Any:
        """Disconnect transferred Codex history without touching a local source."""
        from daecore.memory.native_import import consent_state
        from daecore.sync.consent import apply_disconnect, plan_disconnect
        from daecore.sync.discovery import persist_native_discovery

        with self.as_destination():
            if discovered:
                memories = self.destination_codex_root / 'memories'
                memories.mkdir(parents=True, exist_ok=True)
                (memories / 'memory_summary.md').write_text(
                    'A different destination-native Codex memory.\n',
                    encoding='utf-8',
                )
                source = _codex_source(memories)
                persist_native_discovery([source], complete_scan=True, existing_consent=consent_state())
            history = next(
                entry for key, entry in consent_state().items()
                if key.startswith('transferred:codex:')
            )
            plan = plan_disconnect(history['source_ref'])
            with canonical_mutation():
                return apply_disconnect(plan)

    def destination_record_ids(
        self,
        seeded: dict[str, Any],
        *,
        excluded_owned: set[str] | None = None,
    ) -> list[str]:
        """Return the transferred ids after proving semantic source parity."""
        from daecore.memory.coordinates import Origin

        records = self.read_store(self.destination, DESTINATION_USER)['records']
        expected_owned = set(seeded['owned_ids']) - set(excluded_owned or ())
        assert expected_owned.issubset(records)
        assert not set(excluded_owned or ()) & set(records)
        imported = [record for record in records.values() if record.origin is Origin.IMPORTED]
        assert sorted(
            (record.content, record.incarnation_id) for record in imported
        ) == seeded['imported_semantics']
        assert not set(seeded['imported_ids']) & {record.id for record in imported}
        return sorted(records)

    def mutate_source(self, content: str = 'A record written after the snapshot was bound.') -> str:
        from daecore.config import load_config
        from daecore.memory.schema import TierMode
        from daecore.memory.store import MemoryStore
        from tests._helpers.records import make_created_event, make_record

        with self.as_source():
            record = make_record(content, tier_mode=TierMode.PINNED_LONG)
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    store.backend.commit_record_events(
                        [record], [make_created_event(record.id, at=record.created_at)],
                    )
            finally:
                store.close()
        return record.id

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
        from daecore.memory.record_holds import PayloadFailure, create_hold, runtime_identity
        from daecore.memory.store import MemoryStore
        from daecore.schema_versions import MEMORY_SCHEMA_VERSION

        store = MemoryStore(load_config())
        try:
            with canonical_mutation():
                conn = store.backend._connection()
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
                    conn = store.backend._connection()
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
                    outcome = store.backend.commit_delivery_settlement(
                        receipt_id='receipt-corpus-only',
                        committed_at=now,
                        occurrence={
                            'occurrence_id': 'occ-corpus-only',
                            'query': 'where is the launcher documented',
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
        from daecore.memory.native_import import CONSENT_FILENAME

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
        from daecore.memory.schema import TierMode
        from daecore.memory.store import MemoryStore
        from tests._helpers.records import make_created_event, make_record

        with self.as_destination():
            record = make_record(content, tier_mode=TierMode.PINNED_LONG)
            store = MemoryStore(load_config())
            try:
                with canonical_mutation():
                    store.backend.commit_record_events(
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

    def seal_destination_erasure(self, record_id: str, incarnation_id: str) -> int:
        """Record a completed permanent erasure of one identity on the destination."""
        from daecore.memory.erasure_ledger import ErasureAuthority, ErasureTarget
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
        from daecore.memory.erasure_ledger import ErasureAuthority, ErasureTarget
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
        """Register one workspace so the destination can rebuild its index."""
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

    def start_sender(self, receive_file: Path, *, decision: str = 'approve') -> subprocess.Popen:
        return subprocess.Popen(
            [sys.executable, str(SENDER_SCRIPT), str(receive_file), decision],
            env=self.env_for(self.source, SOURCE_USER),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(ROOT),
        )

    @staticmethod
    def finish_sender(process: subprocess.Popen, *, timeout: float = 300.0) -> dict[str, Any]:
        stdout, stderr = process.communicate(timeout=timeout)
        text = stdout.decode('utf-8', errors='replace').strip()
        lines = text.splitlines()
        if not lines:
            raise AssertionError(f'sender produced no outcome; stderr={stderr.decode(errors="replace")}')
        outcome = json.loads(lines[-1])
        outcome['_stderr'] = stderr.decode('utf-8', errors='replace')
        outcome['_returncode'] = process.returncode
        return outcome

    def start_receiver_process(self, *, crash_at: str | None = None) -> subprocess.Popen:
        env = self.env_for(self.destination, DESTINATION_USER)
        # The receiver script imports the repository test helpers as well as
        # the package under test, so it needs both on its path.
        env['PYTHONPATH'] = os.pathsep.join([env['PYTHONPATH'], str(ROOT)])
        if crash_at:
            env['DAECORE_CRASHPOINT'] = f'drill:{crash_at}'
        return subprocess.Popen(
            [sys.executable, str(RECEIVER_SCRIPT), str(self.receive_file)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(ROOT),
        )

    def wait_for_receive_file(self, *, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.receive_file.is_file() and self.receive_file.stat().st_size > 0:
                return
            time.sleep(0.05)
        raise AssertionError('the receiver never published its receive file')

    def wait_for_listening(self, *, timeout: float = 60.0) -> str:
        """Block until the receiver's private state records the listening phase.

        The receive file is published a moment before the encrypted state
        commits, so a test that kills a listening receiver must wait for the
        state, not merely for the file, or it kills the process mid-create.
        """
        from daecore.security.key_material import derive_transfer_key
        from daecore.transfer.request import (
            PHASE_LISTENING,
            ReceiveRequestState,
            find_request_states,
        )

        key = derive_transfer_key(self.destination_master())
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for request_id in find_request_states(self.destination):
                try:
                    state = ReceiveRequestState.open(self.destination, key, request_id)
                except Exception:  # noqa: BLE001 - the state is still being created
                    continue
                try:
                    if state.phase == PHASE_LISTENING:
                        return request_id
                finally:
                    state.close()
            time.sleep(0.05)
        raise AssertionError('the receiver never recorded a listening request')

    @contextlib.contextmanager
    def receiving(self) -> Iterator[Any]:
        """Destination environment plus the model-free index build stack."""
        from tests._helpers.model_stubs import model_free_release_stack

        with self.as_destination(), model_free_release_stack():
            from daecore.config import load_config

            yield load_config()

    def receive(
        self,
        *,
        approve: bool = True,
        decision: str = 'approve',
        listen_host: str = '127.0.0.1',
        listen_port: int | None = None,
        on_ready=None,
        on_approval=None,
        start_sender: bool = True,
    ):
        """Run one receiver with a sender racing it. Returns (outcome, sender outcome)."""
        from daecore.transfer import receive_continuity

        sender: dict[str, Any] = {}

        def _launch(request, path, resumed):
            if on_ready is not None:
                on_ready(request, path, resumed)
            if start_sender:
                sender['process'] = self.start_sender(path, decision=decision)

        def _approve(presentation):
            if on_approval is not None:
                on_approval(presentation)
            return approve

        with self.receiving() as config, cli_operation('store import'):
            outcome = receive_continuity(
                config,
                receive_file=self.receive_file,
                listen_host=listen_host,
                listen_port=listen_port,
                approve_transfer=_approve,
                on_request_ready=_launch,
                progress=lambda stage, detail: print(f'[destination:{stage}] {detail}', file=sys.stderr),
            )
        sent = self.finish_sender(sender['process']) if 'process' in sender else None
        return outcome, sent

    # -- protocol driver ---------------------------------------------------

    def capture_snapshot(self, request) -> tuple[Any, list[bytes]]:
        """Stage the source's snapshot for a hand-driven client. Returns (manifest, chunk bodies)."""
        from daecore.config import load_config
        from daecore.security.key_material import derive_transfer_key, resolve_master
        from daecore.transfer.snapshot import capture_source_snapshot

        with self.as_source():
            config = load_config()
            master = resolve_master(config=config, home=self.source)
            staging = self.root / 'rogue-staging.enc'
            snapshot = capture_source_snapshot(
                config,
                request=request,
                staging_path=staging,
                transfer_key=derive_transfer_key(bytes(master.key)),
            )
            try:
                bodies = [body for _index, body in snapshot.staging.iter_chunks(0)]
            finally:
                snapshot.staging.remove()
        return snapshot.manifest, bodies

    # -- inspection --------------------------------------------------------

    def read_store(self, home: Path, user: str) -> dict[str, Any]:
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore, StoreNotProvisionedError

        with mock.patch.dict(os.environ, self.env_for(home, user)):
            try:
                store = MemoryStore(load_config(), create=False, recovery_ro=True)
            except StoreNotProvisionedError:
                return {'provisioned': False, 'records': {}, 'events': 0, 'edges': 0}
            records: dict[str, Any] = {}
            events: list[Any] = []
            meta: dict[str, Any] = {}
            try:
                for kind, item in store.backend.iter_transfer_snapshot():
                    if kind == 'meta':
                        meta = item
                    elif kind == 'record':
                        records[item.id] = item
                    elif kind == 'event':
                        events.append(item)
            finally:
                store.close()
        return {
            'provisioned': True,
            'records': records,
            'event_list': events,
            'events': meta.get('event_count'),
            'edges': meta.get('edge_count'),
        }

    def read_ledger(self, home: Path) -> dict[str, dict[str, Any]]:
        from daecore.memory.native_import import CONSENT_FILENAME

        path = home / CONSENT_FILENAME
        if not path.is_file():
            return {}
        document = json.loads(path.read_text(encoding='utf-8'))
        return {entry['consent_key']: entry for entry in document['sources']}

    def index_memory_ids(self, home: Path, user: str) -> set[str]:
        from daecore.config import load_config
        from daecore.security.key_material import derive_index_key, resolve_master
        from daecore.storage.connections import open_db_readonly
        from daecore.storage.index_generations import resolve_index_path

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

    def pending_requests(self) -> list[str]:
        from daecore.transfer.request import find_request_states

        return find_request_states(self.destination)

    @staticmethod
    def store_sha256(home: Path) -> str:
        return hashlib.sha256((home / 'projects' / 'default' / 'store.enc').read_bytes()).hexdigest()

    def files_containing(self, needle: bytes) -> list[Path]:
        """Every file under the test root whose bytes carry ``needle``."""
        found: list[Path] = []
        for path in self.root.rglob('*'):
            if path.is_file():
                try:
                    if needle in path.read_bytes():
                        found.append(path)
                except OSError:
                    continue
        return found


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


class ProtocolClient:
    """A hand-driven source that can misbehave on purpose."""

    def __init__(self, request, manifest, bodies: list[bytes]) -> None:
        self.request = request
        self.manifest = manifest
        self.bodies = bodies
        self.tls = None
        self.session_tag = 'ab' * 32

    def connect(self) -> dict[str, Any]:
        from daecore.transfer.request import certificate_pem
        from daecore.transfer.wire import client_context, read_frame, write_frame

        raw = socket.create_connection(
            (self.request.endpoint.host, self.request.endpoint.port), timeout=30.0,
        )
        self.tls = client_context(certificate_pem(self.request.certificate_der)).wrap_socket(
            raw, server_hostname=None,
        )
        self.tls.settimeout(30.0)
        write_frame(
            self.tls, 'hello', self.request.request_id,
            session_tag=self.session_tag,
            recipient_fingerprint=self.request.recipient_fingerprint,
        )
        return read_frame(self.tls, request_id=self.request.request_id, allowed=frozenset({'welcome', 'refuse'}))

    def send_manifest(self, manifest=None) -> dict[str, Any]:
        from daecore.transfer.wire import read_frame, write_frame

        write_frame(
            self.tls, 'manifest', self.request.request_id,
            manifest=(manifest or self.manifest).as_dict(),
        )
        return read_frame(self.tls, request_id=self.request.request_id, allowed=frozenset({'accept', 'refuse'}))

    def send_chunk(self, index: int, body: bytes | None = None) -> None:
        from daecore.transfer.wire import write_chunk

        write_chunk(self.tls, self.request.request_id, index, self.bodies[index] if body is None else body)

    def send_raw_chunk_frame(self, index: int, body: bytes, sha256: str) -> None:
        from daecore.transfer.wire import write_all, write_frame

        write_frame(self.tls, 'chunk', self.request.request_id, index=index, bytes=len(body), sha256=sha256)
        write_all(self.tls, body)

    def read(self, allowed: set[str]) -> dict[str, Any]:
        from daecore.transfer.wire import read_frame

        return read_frame(self.tls, request_id=self.request.request_id, allowed=frozenset(allowed))

    def complete(self) -> dict[str, Any]:
        from daecore.transfer.wire import write_frame

        write_frame(
            self.tls, 'complete', self.request.request_id,
            chunk_count=self.manifest.chunk_count,
            total_bytes=self.manifest.total_bytes,
            payload_sha256=self.manifest.payload_sha256,
            manifest_digest=self.manifest.digest(),
        )
        return self.read({'receipt', 'refuse'})

    def close(self) -> None:
        if self.tls is not None:
            try:
                self.tls.close()
            except OSError:
                pass
            self.tls = None


__all__ = [
    'CODEX_CONSENT_KEY',
    'DESTINATION_USER',
    'IMPORTED_CONTENT',
    'OWNED_CONTENTS',
    'SOURCE_USER',
    'ProtocolClient',
    'TransferHomes',
    'canonical_mutation',
    'free_port',
]
