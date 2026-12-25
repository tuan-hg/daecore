"""Exercise a fenced import on a populated installation in a real child process."""
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

from daecore.backup.checkpoint.inspection import inspect_project
from daecore.config import load_config
from daecore.retrieval.rebuild import rebuild_index
from daecore.security.key_material import derive_index_key, derive_project_key
from daecore.storage.database import open_encrypted_db
from daecore.storage.index import diagnostics
from daecore.storage.index.connections import open_db_readonly, snapshot_index_copy
from daecore.storage.index.generations import candidates, lease, publication, retention
from daecore.storage.index.payloads import read_text_payloads, reference_batches, verify_payloads
from daecore.storage.index.pointer import generation_activation_marker, pointer_path
from daecore.storage.index.shared_generations import collect_shared_storage
from daecore.testing.crashpoints import CRASH_EXIT_CODE
from daecore.transfer.completion import result_path
from daecore.transfer.contracts import PUBLICATION_OPERATION_TYPE
from daecore.workspace.registry import load_registry
from tests._helpers.operation_authority import offline_store_operation
from tests.transfer._harness import DESTINATION_USER, ROOT, SOURCE_USER

BEFORE_RETENTION = ('import-rollback-manifest-sealed', 'import-initial-projection-image-sealed')
BEFORE = (*BEFORE_RETENTION, 'import-checkpoint-pinned', 'transfer-published-pre-index', 'search-text-catalog-committed', 'import-index-descriptor-committed',
          'import-projection-acknowledged', 'import-private-generation-verified', 'import-pointer-activated',
          'transfer-verified-pre-seal', 'interrupted-rollback', 'disk-full')
SEALED = ('transfer-sealed-pre-reopen', 'maintenance-selected-before-reopen')
REOPENED = ('maintenance-completed-before-work-release', 'import-reopened-pre-result',
            'transfer-reopened-pre-consume', 'maintenance-reopened')


def read_file(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def database_state(db, *, catalog=False):
    # Recreating rows without a trigger or an inverse index changes future
    # writes. Physical B-tree root page numbers can move during collection.
    schema = list(map(tuple, db.execute(
        'SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name',
    )))
    return {'sqlite_schema': schema, **{
        name: rows(db, name, catalog=catalog) for kind, name, _, _ in schema if kind == 'table'
    }}


def rows(db, table, *, catalog=False):
    name = '"' + table.replace('"', '""') + '"'
    # Chunk/vector joins use the descriptor rowid even when SELECT * omits it.
    without_rowid, = db.execute(
        "SELECT wr FROM pragma_table_list WHERE schema='main' AND name=?", (table,),
    ).fetchone()
    columns = '*' if without_rowid else '_rowid_, *'
    # Search exposes search_text_id (the digest). AUTOINCREMENT prevents atom
    # number reuse. Only existing atom mappings are observable to search.
    where = " WHERE name <> 'text_atoms'" if catalog and table == 'sqlite_sequence' else ''
    return sorted((tuple(hashlib.sha256(v).digest() if isinstance(v, bytes) else v for v in row)
                   for row in db.execute(f'SELECT {columns} FROM {name}{where}')), key=repr)


def observed(homes):
    """Compare committed state. Deliberate repair of corrupt shared bytes is never undone."""
    with homes.as_destination():
        key = homes.destination_master()
        store = homes.destination / 'projects/default/store.enc'
        canonical = inspect_project(store, 'default', key)
        base = Path(load_config().index_path)
        with closing(open_encrypted_db(store, derive_project_key(key, 'default'), mode='recovery-ro')) as db:
            sequences = rows(db, 'sqlite_sequence')
            history = list(map(tuple, db.execute('SELECT rowid,event_id FROM events ORDER BY rowid')))
            outbox = rows(db, 'projection_outbox')
            projects = rows(db, 'workspace_aliases')
        directory = diagnostics.record_directory(base)
        result = dict(store=canonical.whole_sha256, sequences=sequences, history=history, outbox=outbox, projects=projects,
                      pointer=read_file(pointer_path(base)), activation=read_file(generation_activation_marker(base)),
                      diagnostics={p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()},
                      descriptors={}, catalogs={},
                      root_controls={directory.name: {p.name: p.read_bytes() for p in directory.iterdir()}
                                     for directory in base.parent.glob(base.name + '.objects-*.enc.roots')})
        for generation in [*(p for _, p in retention.numeric_generations(base)), base]:
            if generation.is_file():
                with closing(open_db_readonly(generation, allow_wal=True)) as db:
                    result['descriptors'][generation.name] = database_state(db)
        for path in base.parent.glob(base.name + '.objects-*.enc'):
            with closing(open_encrypted_db(path, derive_index_key(key), mode='recovery-ro')) as db:
                result['catalogs'][path.name] = database_state(db, catalog=True)
                identity, = db.execute('SELECT identity FROM catalog_identity').fetchone()
                for root, locator in db.execute('SELECT root,path FROM root_files'):
                    descriptor = path.parent / locator
                    assert descriptor.is_file(), (root, locator)
                    with closing(open_db_readonly(descriptor, allow_wal=True)) as index:
                        relative, actual, owner = index.execute('SELECT catalog,catalog_identity,root FROM shared_payloads').fetchone()
                    assert ((descriptor.parent / relative).resolve(), actual, owner) == (path.resolve(), identity, root)
        return result


def drain_and_read(base, key):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        deadline = time.monotonic() + 30
        results = []
        while (remaining := deadline - time.monotonic()) > 0:
            results = list(collect_shared_storage(base, seconds=min(5, remaining)))
            assert results and all(item.status != 'failed' for item in results), results
            if any(item.status == 'deferred' for item in results):
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))
                continue
            pending = 0
            for path in base.parent.glob(base.name + '.objects-*.enc'):
                with closing(open_encrypted_db(path, key, mode='recovery-ro')) as db:
                    pending += db.execute('SELECT count(*) FROM root_objects WHERE pending=1').fetchone()[0]
                    pending += db.execute('SELECT count(*) FROM roots WHERE retired=1').fetchone()[0]
            if not pending and not any(item.entries_removed for item in results):
                break
        else:
            pytest.fail(f'shared retrieval cleanup did not drain within 30 seconds: {results!r}')
    for _, path in retention.numeric_generations(base):
        with closing(open_db_readonly(path, allow_wal=True)) as reader:
            verify_payloads(reader)


def test_catalog_atom_allocation_does_not_change_the_recovery_observation(homes):
    homes.prepare_destination()
    homes.seed_destination_record()
    with homes.receiving() as config, offline_store_operation(PUBLICATION_OPERATION_TYPE):
        rebuild_index(config, load_registry(), cold=True, persist_workspace_availability=False)
        before = observed(homes)
        base = Path(config.index_path)
        path, = base.parent.glob(base.name + '.objects-*.enc')
        with closing(open_encrypted_db(path, derive_index_key(homes.destination_master()))) as db:
            assert db.execute("UPDATE sqlite_sequence SET seq=seq+1 WHERE name='text_atoms'").rowcount == 1
            db.commit()
        assert observed(homes) == before


def child(homes, file, code, *, crash=None, mode='import'):
    env = homes.env_for(homes.destination, DESTINATION_USER)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), env['PYTHONPATH']])
    if crash:
        env['DAECORE_CRASHPOINT'] = 'drill:' + crash
    process = subprocess.run([sys.executable, str(Path(__file__).with_name('_recovery_process.py')), str(file), mode],
                             text=True, input=code.reveal() + '\n', capture_output=True, env=env, cwd=ROOT, timeout=150)
    return process


PRIVATE = {'import-private-generation-verified', 'import-pointer-activated'}
CASES = [(b, 'retained') for b in (*BEFORE, *SEALED, *REOPENED) if b not in PRIVATE]
CASES.append(('sealed-journal-changed', 'retained'))
CASES.extend((b, 'first') for b in BEFORE)
CASES.append(('search-root-registered', 'first'))


@pytest.mark.parametrize(('boundary', 'topology'), CASES)
def test_populated_publication_recovery(homes, boundary, topology, request):
    homes.seed_source(owned=0, imported=False)
    from tests.transfer._project_fixture import seed_linkable_project

    homes.prepare_destination()
    added, (holder,) = seed_linkable_project(homes)
    homes.seed_destination_record('A saved memory that must survive.')
    holds = ExitStack()
    request.addfinalizer(holds.close)
    expected_arrivals = {added}
    with homes.receiving() as config:
        base = Path(config.index_path)
        key = derive_index_key(homes.destination_master())
        if boundary in BEFORE_RETENTION:
            from tests._helpers.checkpoints import seed_governed_state
            with offline_store_operation(PUBLICATION_OPERATION_TYPE):
                seed_governed_state(homes.destination, master_key=homes.destination_master())
        if topology == 'retained':
            with offline_store_operation(PUBLICATION_OPERATION_TYPE):
                rebuild_index(config, load_registry(), cold=True, persist_workspace_availability=False)
                old, = [path for _, path in retention.numeric_generations(base)]
                with lease.generation_lease(base):
                    current = candidates.begin_generation(base)
                    snapshot_index_copy(old, current)
                    publication.commit_generation(base, current)
            drain_and_read(base, key)
            with closing(open_db_readonly(current, allow_wal=True)) as serving:
                assert serving.execute('SELECT scope FROM citation_statuses WHERE memory_id=?', (holder,)).fetchone()[0] == 'ws-original'
            reader = holds.enter_context(closing(open_db_readonly(old, allow_wal=True)))
            verify_payloads(reader)
            with closing(open_db_readonly(current, allow_wal=True)) as serving:
                old_refs = {ref for batch in reference_batches(reader) for ref in batch}
                shared = {ref for batch in reference_batches(serving) for ref in batch}
                ref, = serving.execute('SELECT content_ref_bytes FROM chunks WHERE memory_id IS NULL LIMIT 1').fetchone()
                assert ref in old_refs & shared
                reused_text, = read_text_payloads(serving, [ref])
                path, = base.parent.glob(base.name + '.objects-*.enc')
                with closing(open_encrypted_db(path, key, mode='recovery-ro')) as catalog:
                    assert catalog.execute('SELECT atom_id FROM text_atoms WHERE digest=?', (ref,)).fetchone()
                    assert catalog.execute('SELECT count(*) FROM root_objects WHERE digest=?', (ref,)).fetchone()[0] == 2
        # An enrolled but unresolved failure must not begin expiring through an aborted import.
        from tests._helpers.index_diagnostics import write_diagnostic
        write_diagnostic(base, replacement=True, age_days=0)
        write_diagnostic(base, replacement=False, age_days=0)
        from daecore.memory.store import MemoryStore
        with offline_store_operation(PUBLICATION_OPERATION_TYPE), closing(MemoryStore(config)) as store:
            pending = store.remember('A later search update is pending.').record
            assert pending.id in {item.record_id for item in store.database.pending_projection()}
    if topology == 'retained':
        reused = homes.remember_on_source(reused_text)
        assert homes.read_store(homes.source, SOURCE_USER)['records'][reused].content == reused_text
        expected_arrivals.add(reused)
    before = observed(homes)
    exported, code = homes.export()
    assert exported.ok
    path = result_path(homes.destination, exported.export_id)
    disk_full = boundary == 'disk-full'
    kill = {'interrupted-rollback': 'import-index-descriptor-committed',
            'sealed-journal-changed': 'transfer-sealed-pre-reopen'}.get(boundary, boundary)
    run = child(homes, exported.path, code, crash=None if disk_full else kill,
                mode='disk-full' if disk_full else 'import')
    assert run.returncode == (2 if disk_full else CRASH_EXIT_CODE), (run.stderr, run.stdout)
    if boundary in BEFORE_RETENTION:
        from daecore.daemon.maintenance.identity import capture_installation_identity
        from daecore.daemon.maintenance.manifest import read_maintenance_manifest
        from daecore.daemon.maintenance.verification import installation_identity_sha256
        with homes.as_destination():
            manifest = read_maintenance_manifest()
            assert manifest.phase.value == 'fenced'
            assert installation_identity_sha256(capture_installation_identity(load_config())) == (
                installation_identity_sha256(manifest.frozen_identity))
        journal, = (homes.destination / 'work').glob('transfer-rollback-*/payload/manifest.json')
        checkpoint_id, checkpoint_digest = json.loads(journal.read_bytes())['checkpoint']
    if disk_full:
        assert 'projection write reached ENOSPC' in run.stderr
        assert json.loads(run.stdout.splitlines()[-1])['refusal_code'] == 'publication_failed'
    if kill == 'import-index-descriptor-committed':
        if topology == 'retained':
            with homes.as_destination(), closing(open_db_readonly(current, allow_wal=True)) as serving:
                assert tuple(serving.execute('SELECT scope,status FROM citation_statuses WHERE memory_id=?',
                                             (holder,)).fetchone()) == ('ws-destination', 'current')
        journal, = (homes.destination / 'work').glob('transfer-rollback-*/payload')
        assert {entry.name for entry in journal.iterdir() if entry.is_dir()} == {'index-control'}
        assert (journal / 'projection.sha256').is_file()
    if boundary == 'interrupted-rollback':
        cut = child(homes, exported.path, code, crash='import-rollback-descriptor-restored', mode='recover')
        assert cut.returncode == CRASH_EXIT_CODE, (cut.stderr, cut.stdout)
        assert 'entered the fresh verifier' not in cut.stderr
    if boundary == 'sealed-journal-changed':
        sealed = observed(homes)
        assert sealed != before
        journal, = (homes.destination / 'work').glob('transfer-rollback-*/payload')
        (journal / 'additional-evidence').write_bytes(b'changed before recovery')
        refused = child(homes, exported.path, code, mode='recover')
        assert refused.returncode == 3, (refused.stdout, refused.stderr)
        assert 'journal differs' in refused.stdout and 'daecore doctor' in refused.stdout
        assert 'entered the fresh verifier' not in refused.stderr
        assert homes.maintenance_status().active and homes.pending_imports() and not path.exists()
        assert observed(homes) == sealed
        return
    if boundary in {'import-reopened-pre-result', 'maintenance-reopened'}:
        from daecore.memory.canonical.erasure_ledger import ErasureAuthority
        from daecore.memory.forget import plan_forget, schedule_forget
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope

        with homes.as_destination(), operation_scope('daecore.cli.forget.schedule', initiator=Initiator.CLI):
            config = load_config()
            plan = plan_forget(config, workspace='destination')
            assert added in plan.record_ids
            order = schedule_forget(config, plan)
            with ErasureAuthority.open(homes.destination, key_config=config, read_only=True) as ledger:
                assert set(ledger.targets(order.request_id)) == set(plan.targets)
    recovery = child(homes, exported.path, code, mode='recover')
    if recovery.returncode:
        after = observed(homes)
        differences = {key: (value, after[key]) for key, value in before.items() if value != after[key]}
        pytest.fail(f'{recovery.stdout}{recovery.stderr}\nPre-seal state differences: {differences!r}')
    assert not homes.maintenance_status().active
    if boundary in BEFORE or boundary == 'search-root-registered':
        assert 'entered the fresh verifier' not in recovery.stderr
        after = observed(homes)
        assert after == before
        if topology == 'retained':
            verify_payloads(reader)
            holds.close()
            with homes.as_destination():
                drain_and_read(base, key)
                cleaned = observed(homes)
            for name, catalog in before['catalogs'].items():
                for table in ('objects', 'root_objects', 'root_files', 'roots', 'text_atoms'):
                    assert cleaned['catalogs'][name][table] == catalog[table]
        assert not path.exists()
        if boundary in BEFORE_RETENTION:
            from daecore.storage.meta_store import open_meta_store
            with homes.as_destination(), closing(open_meta_store(homes.destination, homes.destination_master(),
                                                                  read_only=True)) as meta:
                assert [(e.event_type.value, e.payload['manifest_digest']) for e in meta.assurance_ledger().events()
                        if e.payload.get('checkpoint_id') == checkpoint_id] == [
                    ('checkpoint.created', checkpoint_digest), ('checkpoint.verified', checkpoint_digest)]
            retry = child(homes, exported.path, code)
            assert retry.returncode == 0, (retry.stdout, retry.stderr)
            assert json.loads(retry.stdout.splitlines()[-1])['verified'] and path.is_file()
            assert expected_arrivals <= set(homes.index_memory_ids(homes.destination, DESTINATION_USER))
    else:
        verifications = recovery.stderr.count('entered the fresh verifier')
        assert verifications == int(boundary in SEALED)
        assert added in homes.index_memory_ids(homes.destination, DESTINATION_USER)
        state = homes.read_store(homes.destination, DESTINATION_USER)
        assert sorted(e.record_id for e in state['event_list'] if e.event_type.value == 'arrived') == sorted(expected_arrivals)
        completed = path.read_bytes(), path.stat().st_mtime_ns
        repeated = child(homes, exported.path, code, mode='recover')
        assert repeated.returncode == 0 and 'entered the fresh verifier' not in repeated.stderr
        assert completed == (path.read_bytes(), path.stat().st_mtime_ns)
        assert 'scanned the live memory identity' not in repeated.stderr
        if boundary in REOPENED:
            assert 'scanned the live memory identity' not in recovery.stderr
