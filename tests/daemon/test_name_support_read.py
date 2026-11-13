"""Real scans feed read-time support without probing workspace contents."""
import subprocess
from contextlib import closing
from dataclasses import replace

from daecore.daemon_process import name_observation
from daecore.memory.name_state import ABSENCE_SECONDS
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.retrieval.name_history import (
    current_observation_epoch,
    read_name_support,
    reconcile_name_history,
)
from daecore.storage.index.connections import open_db_readonly
from daecore.workspace.filesystem import root_identity
from daecore.workspace.registry import Registry, load_registry, save_registry
from tests._authority_fixtures import write_authority
from tests.memory.test_name_history import NOW

pytest_plugins = ('tests.daemon.test_name_observation',)


def test_read_uses_current_complete_observations_and_current_policy(installed_workspace, monkeypatch):
    config, home, entry = installed_workspace
    entry = replace(entry, root_identity=root_identity(config.repo_root))
    save_registry(Registry((entry,)))
    boot = current_observation_epoch()
    assert boot is not None
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `code_only_name`.', now=NOW).record

        def observe(at):
            registry = load_registry()
            capture = store.capture_name_targets()
            with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'],
                                 initiator=Initiator.SCHEDULER):
                scans = name_observation.observe_names(config, boot_id=boot, registry=registry, clock=lambda: at)
                assert all(scan.complete for scan in scans)
                reconcile_name_history(store, config, scans, registry=registry, boot_id=boot, capture=capture)

        observe(NOW.timestamp() + 1)
        (config.repo_root / 'code.py').unlink()
        observe(NOW.timestamp() + 100)
        observe(NOW.timestamp() + 101 + ABSENCE_SECONDS)

        def read():
            with closing(open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)) as index:
                index.execute('BEGIN')
                with store.database.query_snapshot() as reader:
                    view = read_name_support(reader, index, boot_id=boot)
                    return view.missing(reader.get_record(record.id))

        def source_probe(*_args, **_kwargs):
            raise AssertionError('support read probed workspace contents or Git')

        with monkeypatch.context() as protected:
            protected.setattr('daecore.workspace.filesystem.root_identity', source_probe)
            protected.setattr('daecore.retrieval.name_scan.scan_workspace', source_probe)
            protected.setattr(subprocess, 'run', source_probe)
            assert [item.name for item in read()] == ['code_only_name']
        write_authority(home, workspace_ids=(entry.workspace_id,), global_ignore=('code.py',))
        assert read() == ()
