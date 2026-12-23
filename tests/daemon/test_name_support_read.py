"""Real scans publish a result that reads show without probing workspace contents."""
import subprocess
from contextlib import closing
from dataclasses import replace

from daecore.daemon_process import name_observation
from daecore.memory.code_references.decisions import ABSENCE_SECONDS
from daecore.memory.code_references.support import current_name_support
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.retrieval.name_history import (
    current_observation_epoch,
    reconcile_name_history,
)
from daecore.workspace.filesystem import root_identity
from daecore.workspace.registry import Registry, load_registry
from tests._authority_fixtures import write_authority
from tests._helpers.workspace_registry import save_registry
from tests.memory.test_name_history import NOW

pytest_plugins = ('tests.daemon.test_name_observation',)


def test_a_read_shows_the_published_result_until_a_round_decides_again(installed_workspace, monkeypatch):
    config, home, entry = installed_workspace
    entry = replace(entry, root_identity=root_identity(config.repo_root))
    save_registry(Registry((entry,)))
    boot = current_observation_epoch()
    assert boot is not None
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `code.py`.', now=NOW).record

        def observe(at):
            registry = load_registry()
            capture = store.capture_name_targets()
            with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'],
                                 initiator=Initiator.SCHEDULER):
                scans = name_observation.observe_names(config, boot_id=boot, registry=registry, clock=lambda: at)
                assert all(scan.complete for scan in scans)
                assert reconcile_name_history(store, config, scans, registry=registry, boot_id=boot,
                                              capture=capture).published

        observe(NOW.timestamp() + 1)
        (config.repo_root / 'code.py').unlink()
        observe(NOW.timestamp() + 100)
        observe(NOW.timestamp() + 101 + ABSENCE_SECONDS)

        def read():
            with store.database.query_snapshot() as reader:
                return current_name_support(reader).missing(reader.get_record(record.id))

        def source_probe(*_args, **_kwargs):
            raise AssertionError('support read probed workspace contents or Git')

        def protected_read():
            with monkeypatch.context() as protected:
                protected.setattr('daecore.workspace.filesystem.root_identity', source_probe)
                protected.setattr('daecore.retrieval.name_scan.scan_workspace', source_probe)
                protected.setattr(subprocess, 'run', source_probe)
                return [item.name for item in read()]

        assert protected_read() == ['code.py']
        # A policy change is not read: the published result stands until a round decides again.
        write_authority(home, workspace_ids=(entry.workspace_id,), global_ignore=('code.py',))
        assert protected_read() == ['code.py']
