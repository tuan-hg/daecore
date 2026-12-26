"""A restore supersedes a completed import, including any pending result write."""
from __future__ import annotations

import errno
import json
from contextlib import closing

import pytest

from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.transfer.completion import result_path
from daecore.workspace.config_transaction import set_workspace_disabled
from daecore.workspace.registry import Registry, load_registry
from tests._helpers.workspace_registry import save_registry
from tests.transfer._harness import DESTINATION_USER, cli_operation


@pytest.mark.parametrize('result_write_failed', [False, True])
def test_restore_returns_a_workspace_free_device_to_its_pre_import_population(homes, monkeypatch, result_write_failed):
    from daecore import _atomic_file
    from tests._authority_fixtures import sync_authority_with_registry

    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    exported, code = homes.export()
    path = result_path(homes.destination, exported.export_id)
    publish = _atomic_file.publish_bytes

    def write(target, *args, **kwargs):
        if target == path:
            raise OSError(errno.ENOSPC, 'result volume full')
        return publish(target, *args, **kwargs)

    with monkeypatch.context() as inject:
        if result_write_failed:
            inject.setattr(_atomic_file, 'publish_bytes', write)
        imported = homes.import_file(exported.path, code)
    if result_write_failed:
        assert not imported.ok and homes.pending_imports() and not path.exists()
    else:
        assert imported.verified and not homes.pending_imports() and path.is_file()
    assert homes.index_memory_ids(homes.destination, DESTINATION_USER)

    with homes.as_destination():
        save_registry(Registry())
        sync_authority_with_registry({})
    with homes.receiving() as config:
        engine = CanonicalCheckpointEngine(homes.destination, homes.destination_master())
        backup, = engine.managed_inventory()
        assert backup.pre_import
        plan = engine.plan_explicit_restore(backup.path)
        with cli_operation('memory restore'):
            restored = engine.restore_explicit(config, plan)
        assert restored.record_count == 0 and not load_registry().workspaces
    assert not homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert not homes.index_memory_ids(homes.destination, DESTINATION_USER)
    assert not homes.pending_imports()
    assert not list((homes.destination / 'work').glob('transfer-rollback-*'))
    assert json.loads(path.read_bytes())['export_id'] == exported.export_id
    again = homes.import_file(exported.path, code)
    assert again.verified and again.counts['records'] == 1, again.to_dict()


@pytest.mark.parametrize('disabled_workspace', [False, True], ids=['unregistered', 'disabled'])
def test_restore_creates_a_memory_only_generation_from_a_nonempty_checkpoint(homes, disabled_workspace):
    from daecore.retrieval.rebuild import memory_only_index_exists
    from tests._authority_fixtures import sync_authority_with_registry

    if disabled_workspace:
        homes.prepare_destination()
    with homes.as_destination():
        if disabled_workspace:
            workspace, = load_registry().workspaces
            set_workspace_disabled(workspace.workspace_id, True)
        else:
            homes.destination.mkdir(exist_ok=True)
            sync_authority_with_registry({})
        registry = load_registry()
        assert bool(registry.workspaces) == disabled_workspace
        assert not registry.enabled_workspaces()
    kept = homes.seed_destination_record('This memory is in the checkpoint.')
    with homes.receiving() as config:
        engine = CanonicalCheckpointEngine(homes.destination, homes.destination_master())
        with cli_operation('memory backup'):
            checkpoint = engine.create_explicit(homes.exchange / 'memory-copy')
        homes.seed_destination_record('This memory is newer than the checkpoint.')
        plan = engine.plan_explicit_restore(checkpoint.path)
        with cli_operation('memory restore'):
            restored = engine.restore_explicit(config, plan)
        assert restored.record_count == 1 and load_registry() == registry
        assert memory_only_index_exists(config)
    assert set(homes.read_store(homes.destination, DESTINATION_USER)['records']) == {kept}
    assert homes.index_memory_ids(homes.destination, DESTINATION_USER) == {kept}


@pytest.mark.parametrize('disabled_workspace', [False, True], ids=['unregistered', 'disabled'])
def test_restore_with_no_enabled_workspace_preserves_indexed_documents(homes, disabled_workspace):
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import REFRESH_OPERATION_TYPE
    from daecore.operations.runtime import operation_scope
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.storage.index.connections import open_db_readonly
    from daecore.storage.index.pointer import resolve_index_path
    from tests._authority_fixtures import sync_authority_with_registry

    homes.prepare_destination()
    kept = homes.seed_destination_record('This memory is in the checkpoint.')
    with homes.receiving() as config:
        engine = CanonicalCheckpointEngine(homes.destination, homes.destination_master())
        with cli_operation('memory backup'):
            checkpoint = engine.create_explicit(homes.exchange / 'memory-copy')
        later = homes.seed_destination_record('This memory is newer than the checkpoint.')
        with operation_scope(REFRESH_OPERATION_TYPE, initiator=Initiator.CLI):
            rebuild_index(config, load_registry(), cold=True, persist_workspace_availability=False)
        serving = resolve_index_path(config.index_path)
        query = 'SELECT id, content_ref_bytes FROM chunks WHERE memory_id IS NULL ORDER BY id'
        with closing(open_db_readonly(serving)) as db:
            documents = list(map(tuple, db.execute(query)))
        assert documents
        if disabled_workspace:
            workspace, = load_registry().workspaces
            set_workspace_disabled(workspace.workspace_id, True)
        else:
            save_registry(Registry())
            sync_authority_with_registry({})
    with homes.receiving() as config:
        registry = load_registry()
        assert bool(registry.workspaces) == disabled_workspace
        assert not registry.enabled_workspaces()
        plan = engine.plan_explicit_restore(checkpoint.path)
        with cli_operation('memory restore'), pytest.raises(CheckpointError, match='existing index may contain documents'):
            engine.restore_explicit(config, plan)
        assert load_registry() == registry
        assert resolve_index_path(config.index_path) == serving
        with closing(open_db_readonly(serving)) as db:
            assert list(map(tuple, db.execute(query))) == documents
    assert set(homes.read_store(homes.destination, DESTINATION_USER)['records']) == {kept, later}
