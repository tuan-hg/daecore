from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from tests._helpers.checkpoints import seed_governed_state, write_empty_managed_checkpoint
from tests._helpers.memory_store import store_config
from tests._helpers.processes import PROCESS_START

pytestmark = pytest.mark.usefixtures("canonical_store_authority")

MASTER_KEY = b"c" * 32


def test_publication_refuses_a_destination_that_already_exists(tmp_path) -> None:
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    now = datetime(2026, 8, 14, tzinfo=UTC)
    target = tmp_path / "checkpoint"
    stage = tmp_path / ".checkpoint.stage-test"
    write_empty_managed_checkpoint(target, "old", now, "a" * 64)
    write_empty_managed_checkpoint(stage, "new", now, "b" * 64)

    with pytest.raises(CheckpointError, match="already exists"):
        CanonicalCheckpointEngine._publish(stage, target)

    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["checkpoint_id"] == "old"
    assert stage.is_dir()


def test_publication_refuses_a_destination_claimed_after_planning(tmp_path) -> None:
    """A name that appears between planning and publication still refuses."""
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    now = datetime(2026, 8, 14, tzinfo=UTC)
    target = tmp_path / "checkpoint"
    stage = tmp_path / ".checkpoint.stage-test"
    write_empty_managed_checkpoint(stage, "new", now, "b" * 64)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("claimed by something else", encoding="utf-8")

    with pytest.raises(CheckpointError, match="already exists"):
        CanonicalCheckpointEngine._publish(stage, target)

    assert target.read_text(encoding="utf-8") == "claimed by something else"


def _record(record_label: str):
    from daecore.memory.records.contracts import memory_id
    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.schema import (
        MemoryRecord,
    )
    now = datetime(2026, 8, 14, tzinfo=UTC)
    content = f"checkpoint content {record_label}"
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        origin=Origin.AUTHORED,
        origin_subtype="test",
        workspace_id="ws-checkpoint",
        created_at=now,
        updated_at=now,
    )


def _seed_project(home, record_id: str = "memory-1"):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security.key_material import derive_project_key
    from tests._helpers.records import commit_test_records

    database = CanonicalDatabase(
        home / "projects" / "ws-checkpoint",
        derive_project_key(MASTER_KEY, "ws-checkpoint"),
    )
    commit_test_records(database, [_record(record_id)])
    return database


@pytest.mark.parametrize('phase', ['applicability', 'copy', 'source', 'stage', 'verification'])
def test_checkpoint_verification_does_not_block_a_memory_write(tmp_path, monkeypatch, phase):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from threading import Event

    from daecore.backup.checkpoint import engine as checkpoint_engine
    from daecore.backup.checkpoint import inspection
    from daecore.backup.checkpoint import verify as checkpoint_verify
    from daecore.memory.store import MemoryStore
    from daecore.security.key_material import derive_project_key

    repo = tmp_path / 'repo'
    home = repo / '.daecore'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    store = MemoryStore(store_config(repo), encryption_key=derive_project_key(MASTER_KEY, 'default'))
    entered, resume = Event(), Event()
    engine = checkpoint_engine.CanonicalCheckpointEngine(home, MASTER_KEY)
    owner, name = {
        'applicability': (inspection, 'inspect_source'),
        'copy': (checkpoint_engine.EncryptedStoreSnapshot, 'backup_to'),
        'source': (inspection, 'inspect_source'),
        'stage': (type(engine), '_build_stage'),
        'verification': (checkpoint_verify, 'load_manifest'),
    }[phase]
    verify = getattr(owner, name)

    def held_verification(*args, **kwargs):
        entered.set()
        assert resume.wait(15), 'the test did not release checkpoint verification'
        return verify(*args, **kwargs)

    def remember(content):
        return store.remember(
            content,
        )

    try:
        remember('Before the checkpoint snapshot.')
        if phase != 'applicability':
            assert engine.refresh_applicability()
        monkeypatch.setattr(owner, name, held_verification)
        with ThreadPoolExecutor(max_workers=1) as workers:
            checkpoint = workers.submit(
                copy_context().run, engine.maybe_create_managed, idle=True,
            )
            try:
                assert entered.wait(10), 'checkpoint did not reach independent verification'
                remember('Written while the private snapshot is being verified.')
            finally:
                resume.set()
                result = checkpoint.result(timeout=10)
        assert result.record_count == (2 if phase == 'applicability' else 1)
        assert len(store.list_records()) == 2
    finally:
        resume.set()
        store.close()


def test_competing_managed_checkpoints_publish_only_one_snapshot(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from contextvars import copy_context
    from threading import Event

    from daecore.backup.checkpoint import engine as checkpoint_engine
    from daecore.backup.checkpoint import verify as checkpoint_verify

    home = tmp_path / 'home'
    seed_governed_state(home)
    _seed_project(home).close()
    now = datetime(2026, 10, 5, tzinfo=UTC)
    first = checkpoint_engine.CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: now)
    second = checkpoint_engine.CanonicalCheckpointEngine(
        home, MASTER_KEY, clock=lambda: now + timedelta(seconds=1),
    )
    assert first.refresh_applicability()
    ready, resume = Event(), Event()
    access = checkpoint_verify.checkpoint_access

    @contextmanager
    def concurrent_verification(checkpoint):
        with access(checkpoint):
            yield
        manifest, _digest = checkpoint_verify.load_manifest(checkpoint)
        if manifest['checkpoint_id'].startswith('cp-20261005T000000000000Z-'):
            ready.set()
            assert resume.wait(15)

    monkeypatch.setattr(checkpoint_verify, 'checkpoint_access', concurrent_verification)
    with ThreadPoolExecutor(max_workers=2) as workers:
        older = workers.submit(copy_context().run, first.maybe_create_managed, idle=True)
        try:
            assert ready.wait(10)
            newer = second.maybe_create_managed(idle=True)
            assert newer is not None
        finally:
            resume.set()
        assert older.result(timeout=10) is None
    assert [item.checkpoint_id for item in first.managed_inventory()] == [newer.checkpoint_id]
    assert not list((home / 'work').glob('*/payload'))


def test_failed_private_verification_cleans_up_without_publication(tmp_path, monkeypatch):
    from daecore.backup.checkpoint import engine as checkpoint_engine
    from daecore.backup.checkpoint import verify as checkpoint_verify
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.storage.meta_store import open_meta_store

    home, target = tmp_path / 'home', tmp_path / 'checkpoint'
    seed_governed_state(home)
    _seed_project(home).close()
    engine = checkpoint_engine.CanonicalCheckpointEngine(home, MASTER_KEY)

    def unreadable_snapshot(*args, **kwargs):
        assert kwargs['mode'] == 'snapshot-ro'
        raise OSError('private snapshot is unreadable')

    with monkeypatch.context() as failure:
        failure.setattr(checkpoint_verify, 'open_encrypted_db', unreadable_snapshot)
        with pytest.raises(CheckpointError, match='private snapshot is unreadable') as caught:
            engine.create_explicit(target)
    assert caught.value.failure_recorded is True
    assert not target.exists()
    assert not list((home / 'work').glob('*/payload'))
    meta = open_meta_store(home, MASTER_KEY)
    try:
        assert [row['state'] for row in meta.assurance_ledger().recovery_states()] == ['failed']
    finally:
        meta.close()
    assert engine.create_explicit(target).record_count == 1


def test_project_identity_and_counts_use_one_snapshot_during_a_concurrent_commit(tmp_path, monkeypatch):
    from daecore.backup.checkpoint import inspection
    from daecore.memory.canonical import store_schema as encrypted_schema
    from tests._helpers.records import commit_test_records

    writer = _seed_project(tmp_path)
    try:
        before = inspection.inspect_project(writer.store_path, 'ws-checkpoint', MASTER_KEY)
        read = encrypted_schema.read_encrypted_store_identity
        commits = []

        def commit_after_identity(conn):
            identity = read(conn)
            if not commits:
                commit_test_records(writer, [_record('concurrent')])
                commits.append(True)
            return identity

        monkeypatch.setattr(encrypted_schema, 'read_encrypted_store_identity', commit_after_identity)
        during = inspection.inspect_project(writer.store_path, 'ws-checkpoint', MASTER_KEY)
        assert commits and during == before
        after = inspection.inspect_project(writer.store_path, 'ws-checkpoint', MASTER_KEY)
        assert after.record_count == before.record_count + 1
        assert after.canonical_row_count > before.canonical_row_count
        assert after.semantic_sha256 != before.semantic_sha256
    finally:
        writer.close()


def test_explicit_empty_checkpoint_binds_identity_without_provisioning_a_store(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import verify_checkpoint

    home = tmp_path / "absent-home"
    target = tmp_path / "empty-checkpoint"
    result = CanonicalCheckpointEngine(home, MASTER_KEY).create_explicit(target)

    files = sorted(
        path.relative_to(home).as_posix()
        for path in home.rglob('*')
        if path.is_file()
    )
    assert files == [
        '.keystore/home-id.json', '.store-access.lock', 'work/.allocation.lock',
        'work/.publication.lock',
    ]
    assert result.empty is True
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "daecore_canonical_checkpoint"
    assert manifest["canonical"]["meta"]["included"] is False
    assert manifest["canonical"]["projects"] == []
    assert sorted(
        path.relative_to(target).as_posix()
        for path in target.rglob('*')
        if path.is_file()
    ) == [
        "identity/home-id.json",
        "manifest.json",
        "manifest.sha256",
    ]

    verification = verify_checkpoint(target, home=home, master_key=MASTER_KEY)
    assert verification.empty is True
    assert verification.index_rebuild_plannable is True
    assert verification.scratch_removed is True


def test_a_staged_checkpoint_file_is_private_from_the_moment_it_exists(tmp_path, monkeypatch) -> None:
    """Written and then restricted would leave a window in which others could read it."""
    from daecore import private_files
    from daecore.backup.checkpoint.contracts import MANIFEST_DIGEST_NAME, MANIFEST_NAME
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.storage.meta_store import open_meta_store

    home = tmp_path / "home"
    open_meta_store(home, MASTER_KEY).close()
    created = []
    real_open = private_files.open_private

    def recording_open(path, **options):
        created.append(path.name)
        return real_open(path, **options)

    monkeypatch.setattr(private_files, "open_private", recording_open)

    result = CanonicalCheckpointEngine(home, MASTER_KEY).create_explicit(tmp_path / "checkpoint")

    assert {MANIFEST_NAME, MANIFEST_DIGEST_NAME} <= set(created)
    assert {path.name for path in result.path.iterdir()} >= {MANIFEST_NAME, MANIFEST_DIGEST_NAME}


def test_provisioned_empty_stores_remain_non_applicable_but_are_restorable(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import verify_checkpoint
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security.key_material import derive_project_key
    from daecore.storage.meta_store import open_meta_store

    home = tmp_path / "home"
    meta = open_meta_store(home, MASTER_KEY)
    meta.assurance_ledger().verify_integrity()
    meta.close()
    project = CanonicalDatabase(
        home / "projects" / "ws-checkpoint",
        derive_project_key(MASTER_KEY, "ws-checkpoint"),
    )
    project.read_identity_snapshot()
    project.close()

    engine = CanonicalCheckpointEngine(home, MASTER_KEY)
    assert engine.refresh_applicability() is False
    result = engine.create_explicit(tmp_path / "empty-provisioned")

    assert result.empty is True
    assert result.meta_included is True
    assert result.project_count == 1
    assert verify_checkpoint(
        result.path, home=home, master_key=MASTER_KEY
    ).empty is True


def test_first_governed_state_without_memory_sets_latch_and_managed_checkpoint(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / "home"
    seed_governed_state(home)
    engine = CanonicalCheckpointEngine(home, MASTER_KEY)

    assert engine.refresh_applicability() is True
    result = engine.maybe_create_managed(idle=True)

    assert result is not None
    assert result.record_count == 0
    assert result.empty is False


def test_checkpoint_captures_only_canonical_encrypted_state_and_key_envelopes(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import verify_checkpoint

    home = tmp_path / "home"
    home.mkdir()
    seed_governed_state(home)
    database = _seed_project(home)
    database.close()
    keystore = home / ".keystore"
    keystore.mkdir()
    (keystore / "operator.sealed").write_bytes(b"sealed-envelope")
    (keystore / "home-id.json").write_text(
        '{"version":1,"home_id":"0123456789abcdef0123456789abcdef"}\n',
        encoding="utf-8",
    )
    (keystore / "foreign.txt").write_text("do not copy", encoding="utf-8")
    for relative in (
        "index.db",
        "events.jsonl",
        "models/model.bin",
        "corpus/source.md",
        "scratch/transient.bin",
    ):
        path = home / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"derived-or-source")

    target = tmp_path / "checkpoint"
    result = CanonicalCheckpointEngine(home, MASTER_KEY).create_explicit(target)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))

    assert result.empty is False
    assert manifest["canonical"]["meta"]["included"] is True
    assert manifest["canonical"]["projects"][0]["record_count"] == 1
    assert (target / "canonical" / "meta.enc").is_file()
    assert (
        target / "canonical" / "projects" / "ws-checkpoint" / "store.enc"
    ).is_file()
    assert (target / "key-envelopes" / "operator.sealed").read_bytes() == b"sealed-envelope"
    assert (target / "identity" / "home-id.json").is_file()
    assert not (target / "key-envelopes" / "foreign.txt").exists()
    copied_names = {path.name for path in target.rglob("*") if path.is_file()}
    assert copied_names.isdisjoint(
        {"index.db", "events.jsonl", "model.bin", "source.md", "transient.bin"}
    )

    verification = verify_checkpoint(target, home=home, master_key=MASTER_KEY)
    assert verification.project_count == 1
    assert verification.record_count == 1
    assert verification.index_rebuild_plannable is True
    assert verification.scratch_removed is True


def test_recovery_applicability_latches_after_first_restorable_state(tmp_path) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.storage.meta_store import open_meta_store

    home = tmp_path / "home"
    seed_governed_state(home)
    database = _seed_project(home)
    engine = CanonicalCheckpointEngine(home, MASTER_KEY)

    assert engine.refresh_applicability() is True
    conn = database._connection()  # noqa: SLF001 - exact zero-record fixture
    conn.execute("DELETE FROM records")
    conn.commit()
    database.close()

    assert CanonicalCheckpointEngine(home, MASTER_KEY).refresh_applicability() is True
    meta = open_meta_store(home, MASTER_KEY)
    try:
        policy = meta.assurance_ledger().recovery_policy()
        assert policy is not None
        assert policy["state"] == "applicable"
    finally:
        meta.close()


def test_latched_recovery_applicability_avoids_full_store_inspection(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint import inspection
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / "home"
    seed_governed_state(home)
    _seed_project(home).close()
    engine = CanonicalCheckpointEngine(home, MASTER_KEY)
    assert engine.refresh_applicability() is True

    monkeypatch.setattr(
        inspection,
        "inspect_source",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("latched applicability must not rescan canonical stores")
        ),
    )

    assert engine.refresh_applicability() is True


def test_managed_checkpoint_requires_change_idle_and_six_hour_boundary(tmp_path) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / "home"
    seed_governed_state(home)
    database = _seed_project(home)
    database.close()
    current = [datetime(2026, 1, 1, tzinfo=UTC)]
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: current[0])

    assert engine.maybe_create_managed(idle=False) is None
    first = engine.maybe_create_managed(idle=True)
    assert first is not None

    current[0] += timedelta(hours=6)
    assert engine.maybe_create_managed(idle=True) is None

    database = _seed_project(home, "memory-2")
    database.close()
    second = engine.maybe_create_managed(idle=True)
    assert second is not None
    assert second.checkpoint_id != first.checkpoint_id


def test_unchanged_overdue_state_is_inspected_once_until_a_write(tmp_path, monkeypatch) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / "home"
    seed_governed_state(home)
    database = _seed_project(home)
    database.close()
    current = [datetime(2026, 1, 1, tzinfo=UTC)]
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: current[0])
    assert engine.maybe_create_managed(idle=True) is not None
    captures = []
    capture = engine._source_snapshot
    monkeypatch.setattr(engine, '_source_snapshot', lambda: captures.append(current[0]) or capture())

    current[0] += timedelta(hours=7)
    for _poll in range(5):
        assert engine.maybe_create_managed(idle=True) is None
        current[0] += timedelta(minutes=1)
    assert len(captures) == 1, 'an unchanged store is copied and inspected once, not on every poll'

    database = _seed_project(home, "memory-2")
    database.close()
    assert engine.maybe_create_managed(idle=True) is not None
    assert len(captures) == 2


def test_a_lost_checkpoint_is_replaced_while_the_store_is_unchanged(tmp_path) -> None:
    import shutil

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / "home"
    seed_governed_state(home)
    _seed_project(home).close()
    current = [datetime(2026, 1, 1, tzinfo=UTC)]
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: current[0])
    assert engine.maybe_create_managed(idle=True) is not None
    current[0] += timedelta(hours=7)
    assert engine.maybe_create_managed(idle=True) is None, 'unchanged state needs no new copy'
    for checkpoint in [path for path in engine.managed_root.iterdir() if path.is_dir()]:
        shutil.rmtree(checkpoint)
    current[0] += timedelta(minutes=1)
    assert engine.maybe_create_managed(idle=True) is not None, 'nothing protects the unchanged store any more'


def test_schema_cut_replaces_unrestorable_checkpoint_inside_six_hours(tmp_path) -> None:
    from daecore.backup.checkpoint.contracts import canonical_json_bytes
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION

    home = tmp_path / "home"
    seed_governed_state(home)
    _seed_project(home).close()
    current = [datetime(2026, 1, 1, tzinfo=UTC)]
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: current[0])
    first = engine.maybe_create_managed(idle=True)
    assert first is not None

    # Model a checkpoint honestly created by the immediately preceding
    # runtime. Its signed manifest remains valid, but this runtime cannot open
    # the encrypted project store it declares.
    manifest_path = first.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["canonical"]["projects"][0]["schema_version"] = str(
        ENCRYPTED_SCHEMA_VERSION - 1
    )
    from daecore.backup.checkpoint.contracts import manifest_authentication

    manifest['authentication'] = manifest_authentication(manifest, MASTER_KEY)
    body = canonical_json_bytes(manifest)
    manifest_path.write_bytes(body)
    (first.path / "manifest.sha256").write_text(
        hashlib.sha256(body).hexdigest() + "\n",
        encoding="ascii",
    )

    retained, = engine.artifact_census().artifacts
    assert retained.compatibility == 'incompatible'
    assert retained.verification.state == 'metadata'
    assert retained.cleanup == 'retained' and retained.blockers

    current[0] += timedelta(hours=1)
    _seed_project(home, "memory-after-schema-cut").close()
    replacement = engine.maybe_create_managed(idle=True)

    assert replacement is not None
    assert replacement.checkpoint_id != first.checkpoint_id
    replacement_manifest = json.loads(
        (replacement.path / "manifest.json").read_text(encoding="utf-8")
    )
    assert replacement_manifest["canonical"]["projects"][0]["schema_version"] == str(
        ENCRYPTED_SCHEMA_VERSION
    )


def test_heartbeat_anchor_does_not_force_an_unchanged_full_checkpoint(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.assurance import ledger as ledger_module
    from daecore.assurance.events import AssuranceEventType
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.storage.meta_store import open_meta_store

    home = tmp_path / "home"
    seed_governed_state(home)
    _seed_project(home).close()
    observation = {
        "health_id": "runtime.configuration.health",
        "provider_id": "runtime.configuration.provider",
        "provider_version": "1",
        "verdict": "pass",
        "evidence_digest": "d" * 64,
        "observed_at": "2026-01-01T00:00:00Z",
    }
    store = open_meta_store(home, MASTER_KEY)
    try:
        store.assurance_ledger().append(
            AssuranceEventType.OBSERVATION_RECORDED,
            observation,
            correlation_id="initial-observation",
            timestamp="2026-01-01T00:00:00Z",
        )
    finally:
        store.close()

    current = [datetime(2026, 1, 1, tzinfo=UTC)]
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: current[0])
    assert engine.maybe_create_managed(idle=True) is not None

    monkeypatch.setattr(ledger_module, "MAX_HEARTBEAT_JOURNAL_ROWS", 1)
    store = open_meta_store(home, MASTER_KEY)
    try:
        receipt = store.assurance_ledger().record_heartbeat(
            {**observation, "observed_at": "2026-01-01T00:01:00Z"},
            timestamp="2026-01-01T00:01:00Z",
        )
        assert receipt.anchor_event is not None
        assert (
            receipt.anchor_event.event_type
            is AssuranceEventType.OBSERVATION_SEALED
        )
        # Neither does coming back from a gap with nothing changed, such as a restart.
        store.assurance_ledger().append(
            AssuranceEventType.MONITOR_RESUMED,
            {
                "window_started_at": "2026-01-01T00:01:00Z",
                "window_ended_at": "2026-01-01T05:00:00Z",
                "health_ids": [observation["health_id"]],
            },
            correlation_id="resumed",
        )
    finally:
        store.close()

    current[0] += timedelta(hours=6)
    assert engine.maybe_create_managed(idle=True) is None


def test_the_backup_an_update_makes_first_leaves_the_store_readable_by_the_version_it_replaces(tmp_path) -> None:
    """The new version makes it, and a failed update then hands the store back to the old one."""
    from daecore.assurance.events import AssuranceEventType
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import verify_checkpoint
    from daecore.storage.meta_store import open_meta_store

    home = tmp_path / "home"
    seed_governed_state(home)
    _seed_project(home).close()
    observation = {
        "health_id": "runtime.configuration.health",
        "provider_id": "runtime.configuration.provider",
        "provider_version": "1",
        "verdict": "pass",
        "evidence_digest": "d" * 64,
    }

    def version(store, write=False):
        connection = store._connection()
        key = "key='encrypted_meta_schema_version'"
        if write:
            connection.execute(f"UPDATE daecore_meta SET value='5' WHERE {key}")
            connection.commit()
        return connection.execute(f"SELECT value FROM daecore_meta WHERE {key}").fetchone()[0]

    store = open_meta_store(home, MASTER_KEY)
    try:
        ledger = store.assurance_ledger()
        ledger.append(AssuranceEventType.OBSERVATION_RECORDED, observation, correlation_id="first",
                      timestamp="2026-01-01T00:00:00Z")
        ledger.record_heartbeat(observation, timestamp="2026-01-01T00:01:00Z")
        version(store, write=True)
        written = len(ledger.events())
    finally:
        store.close()

    engine = CanonicalCheckpointEngine(home, MASTER_KEY)
    made = engine.ensure_pre_mutation()

    store = open_meta_store(home, MASTER_KEY)
    try:
        assert len(store.assurance_ledger().events()) > written
        assert version(store) == "5"
    finally:
        store.close()
    manifest = json.loads((made.path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["canonical"]["meta"]["schema_version"] == "5"
    verify_checkpoint(made.path, master_key=MASTER_KEY)
    listed, = engine.artifact_census().artifacts
    assert listed.compatibility == "supported"


def test_checkpoint_creation_survives_a_ledger_heartbeat_anchor(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.assurance import ledger as ledger_module
    from daecore.assurance.events import AssuranceEventType
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import verify_checkpoint
    from daecore.storage.meta_store import open_meta_store

    home = tmp_path / "home"
    seed_governed_state(home)
    _seed_project(home).close()
    observation = {
        "health_id": "runtime.configuration.health",
        "provider_id": "runtime.configuration.provider",
        "provider_version": "1",
        "verdict": "pass",
        "evidence_digest": "d" * 64,
        "observed_at": "2026-01-01T00:00:00Z",
    }
    monkeypatch.setattr(ledger_module, "MAX_HEARTBEAT_JOURNAL_ROWS", 1)
    store = open_meta_store(home, MASTER_KEY)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            observation,
            correlation_id="initial-observation",
            timestamp="2026-01-01T00:00:00Z",
        )
        receipt = ledger.record_heartbeat(
            {**observation, "observed_at": "2026-01-01T00:01:00Z"},
            timestamp="2026-01-01T00:01:00Z",
        )
        assert receipt.anchor_event is not None
        assert (
            receipt.anchor_event.event_type
            is AssuranceEventType.OBSERVATION_SEALED
        )
    finally:
        store.close()

    target = tmp_path / "checkpoint"
    result = CanonicalCheckpointEngine(home, MASTER_KEY).create_explicit(target)

    assert result.empty is False
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["canonical"]["meta"]["included"] is True
    verification = verify_checkpoint(target, home=home, master_key=MASTER_KEY)
    assert verification.scratch_removed is True


def test_managed_checkpoint_identity_is_minted_exactly_once(tmp_path) -> None:
    from daecore.backup.checkpoint.contracts import parse_timestamp
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / "home"
    seed_governed_state(home)
    _seed_project(home).close()
    base = datetime(2026, 1, 1, tzinfo=UTC)
    ticks = iter(range(10_000))
    engine = CanonicalCheckpointEngine(
        home,
        MASTER_KEY,
        clock=lambda: base + timedelta(seconds=next(ticks)),
    )

    result = engine.maybe_create_managed(idle=True)

    assert result is not None
    manifest = json.loads((result.path / "manifest.json").read_text(encoding="utf-8"))
    assert result.path.name == result.checkpoint_id
    assert manifest["checkpoint_id"] == result.checkpoint_id
    prefix, compact, digest12, suffix = result.checkpoint_id.split("-")
    assert (prefix, suffix) == ("cp", "m")
    assert digest12 == manifest["source_digest"][:12]
    created_at = parse_timestamp(manifest["created_at"], field="created_at")
    assert created_at.strftime("%Y%m%dT%H%M%S%fZ") == compact


def test_failed_source_snapshot_never_rotates_verified_managed_checkpoint(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint import engine as checkpoint_engine
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / "home"
    seed_governed_state(home)
    database = _seed_project(home)
    database.close()
    current = [datetime(2026, 1, 1, tzinfo=UTC)]
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: current[0])
    first = engine.maybe_create_managed(idle=True)
    assert first is not None

    current[0] += timedelta(hours=6)
    database = _seed_project(home, "memory-2")
    database.close()
    monkeypatch.setattr(
        checkpoint_engine,
        "backup_encrypted_store",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(CheckpointError("corrupt source")),
    )
    with pytest.raises(CheckpointError, match="corrupt source"):
        engine.maybe_create_managed(idle=True)

    inventory = engine.managed_inventory()
    assert [item.checkpoint_id for item in inventory] == [first.checkpoint_id]
    assert inventory[0].path.is_dir()


def test_pre_mutation_checkpoint_keeps_expiry(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / "home"
    seed_governed_state(home)
    database = _seed_project(home)
    database.close()
    current = datetime(2026, 1, 1, tzinfo=UTC)
    expiry = current + timedelta(days=30)
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: current)

    result = engine.ensure_pre_mutation(expires_at=expiry)
    assert result is not None
    manifest = json.loads((result.path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["trigger"] == "pre-mutation"
    assert manifest["expires_at"] == "2026-01-31T00:00:00Z"



def test_verifier_rejects_an_undeclared_derived_file(tmp_path) -> None:
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import verify_checkpoint

    target = tmp_path / "checkpoint"
    CanonicalCheckpointEngine(tmp_path / "home", MASTER_KEY).create_explicit(target)
    (target / "index.db").write_bytes(b"derived")

    with pytest.raises(CheckpointError, match="sealed manifest"):
        verify_checkpoint(target, master_key=MASTER_KEY)


def test_prune_failure_preserves_the_ring_and_leaves_retryable_disposal(
    tmp_path,
    monkeypatch,
) -> None:
    from pathlib import Path

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.operation_files import WorkArea

    now = datetime(2026, 8, 14, tzinfo=UTC)
    managed_root = tmp_path / "managed"
    for index, age in enumerate((0, 2, 8, 40, 70)):
        checkpoint_id = f"cp-{index}"
        write_empty_managed_checkpoint(
            managed_root / checkpoint_id,
            checkpoint_id,
            now - timedelta(days=age),
            f"{index + 1:064x}",
        )
    engine = CanonicalCheckpointEngine(
        tmp_path / "home",
        MASTER_KEY,
        managed_root=managed_root,
    )
    before = {item.checkpoint_id: item.manifest_digest for item in engine.managed_inventory()}
    original_unlink = Path.unlink

    def refuse_payload(path, *args, **kwargs):
        if path.name == 'manifest.json' and 'payload' in path.parts:
            raise PermissionError('injected prune failure')
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(Path, 'unlink', refuse_payload)
        outcomes = engine._prune_managed(now=now)
    assert outcomes and {item.status for item in outcomes} == {'failed'}
    retained = engine.managed_inventory()
    assert len(retained) == 3
    assert all(item.manifest_digest == before[item.checkpoint_id] for item in retained)
    assert {item.checkpoint_id for item in retained} == {'cp-0', 'cp-1', 'cp-2'}
    assert all(item.path.exists() for item in outcomes)
    removed = WorkArea(engine.home).collect()
    assert {item.status for item in removed} == {'removed'}
    assert all(not item.path.exists() for item in outcomes)
    assert retained == engine.managed_inventory()


def test_managed_retention_never_adopts_an_explicit_copy(tmp_path):
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    engine = CanonicalCheckpointEngine(tmp_path / 'home', MASTER_KEY)
    explicit = engine.managed_root / 'manual-copy'
    engine.create_explicit(explicit)
    before = (explicit / 'manifest.sha256').read_bytes()
    assert engine.managed_inventory() == ()
    outcomes = engine._prune_managed(now=datetime.now(UTC))
    assert [(item.path, item.status) for item in outcomes] == [(explicit, 'retained')]
    assert (explicit / 'manifest.sha256').read_bytes() == before


def test_an_actual_verifier_blocks_retention_until_its_last_read(tmp_path):
    import os
    import subprocess
    import sys

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    now = datetime(2026, 8, 14, tzinfo=UTC)
    engine = CanonicalCheckpointEngine(tmp_path / 'home', MASTER_KEY)
    for index, age in enumerate((0, 2, 8, 40, 70)):
        checkpoint_id = f'cp-{index}'
        write_empty_managed_checkpoint(
            engine.managed_root / checkpoint_id, checkpoint_id,
            now - timedelta(days=age), f'{index + 1:064x}',
        )
    before = {item.path: item.manifest_digest for item in engine.managed_inventory()}
    code = '''
import sys
from daecore.backup.checkpoint import verify
original = verify._copy_to_scratch
def pause(*args, **kwargs):
    print('reading', flush=True)
    input()
    return original(*args, **kwargs)
verify._copy_to_scratch = pause
assert verify.verify_checkpoint(sys.argv[1], master_key=b'c' * 32).scratch_removed
'''
    child = subprocess.Popen(
        [sys.executable, '-c', PROCESS_START + code, str(engine.managed_root / 'cp-4')],
        env=os.environ.copy(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline().strip() == 'reading'
        outcomes = engine._prune_managed(now=now)
        assert [outcome.status for outcome in outcomes] == ['removed', 'deferred']
        assert not (engine.managed_root / 'cp-3').exists()
        assert all(path.exists() for path in before if path.name != 'cp-3')
        out, err = child.communicate('\n', timeout=20)
        assert child.returncode == 0, out + err
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
    assert {outcome.status for outcome in engine._prune_managed(now=now)} == {'removed'}
    assert not (engine.managed_root / 'cp-4').exists()
    assert all(item.manifest_digest == before[item.path] for item in engine.managed_inventory())


def test_a_nested_reader_cannot_upgrade_to_checkpoint_removal(tmp_path):
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import checkpoint_access

    now = datetime(2026, 8, 14, tzinfo=UTC)
    engine = CanonicalCheckpointEngine(tmp_path / 'home', MASTER_KEY)
    for index, age in enumerate((0, 2, 8, 40, 70)):
        checkpoint_id = f'cp-{index}'
        write_empty_managed_checkpoint(
            engine.managed_root / checkpoint_id, checkpoint_id,
            now - timedelta(days=age), f'{index + 1:064x}',
        )
    candidate = engine.managed_root / 'cp-4'
    with checkpoint_access(candidate):
        results = engine._prune_managed(now=now)
        assert [item.status for item in results] == ['removed', 'deferred']
        assert not (engine.managed_root / 'cp-3').exists()
        assert candidate.exists()


def test_rollback_work_pins_the_exact_checkpoint_until_its_release(tmp_path):
    from daecore.backup.checkpoint.contracts import checkpoint_reference
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.operation_files import WorkArea

    home = tmp_path / 'home'
    seed_governed_state(home)
    now = [datetime(2026, 1, 6, tzinfo=UTC)]
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: now[0])

    def capture():
        now[0] += timedelta(hours=1)
        result = engine.ensure_pre_mutation()
        assert result is not None
        return result

    capture()  # The oldest in the week and month remains an ordinary ring anchor.
    pinned = capture()
    with WorkArea(home).allocate('transfer-rollback', reason='publication before cutover') as work:
        work.retain('resumable', reason='publication may need its preimage',
                    reference=checkpoint_reference(pinned.checkpoint_id, pinned.manifest_digest))
        unpinned = capture()
        capture()
        capture()
        assert pinned.path.is_dir()
        assert not unpinned.path.exists()
        work.release()
    capture()
    assert not pinned.path.exists()
