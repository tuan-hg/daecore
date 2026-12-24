"""An update rewrites a memory store an earlier version made, once, without its unused space."""
from __future__ import annotations

import json
from contextlib import closing

import pytest

from daecore.daemon import runtime
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.daemon.update import transaction
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.storage.janitor import released_work
from tests._helpers.name_rounds import publish_round
from tests._helpers.old_store_layout import pages, use_old_layout
from tests._helpers.operation_authority import offline_store_operation
from tests.daemon.test_update_transaction import installation as installation
from tests.daemon.test_update_transaction_crashes import run


def _open():
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore

    return closing(MemoryStore(load_config()))


def _observe():
    with _open() as store:
        return pages(store), store.read_identity_snapshot(), store.database.store_path.stat().st_ino


@pytest.fixture
def old_store(installation):
    """What an older installation holds: rows no model is needed for, and the space deleted rows left."""
    with offline_store_operation('daecore.cli.store.restore'), _open() as store:
        assert publish_round(store, 1_780_000_000,
                             aliases={'workspace': (('src/a.py', '/workspace/src/a.py'),)}).published
        use_old_layout(store)
    observed = _observe()
    assert observed[0].auto_vacuum == 0 and observed[0].free_pages > 100
    return observed


def _result(item):
    return json.loads((item.directory / 'result.json').read_text())['status']


def test_an_update_rewrites_an_older_store_once(installation, old_store, capsys):
    item = installation
    transaction._execute(item.payload, item.directory)

    assert _result(item) == 'committed' and runtime.current_target() == item.candidate
    space, identity, file = _observe()
    assert (space.auto_vacuum, space.free_pages) == (2, 0)
    assert identity == old_store[1] and file != old_store[2]
    shown = capsys.readouterr().out
    assert 'removing unused space from the memory store' in shown and 'Memory storage' in shown
    # The rewrite is timed on its own, so a slow update shows where its time went.
    steps = [json.loads(line) for line in (item.home / 'daemon_events.jsonl').read_text(encoding='utf-8').splitlines()]
    assert any(row.get('step') == 'memory_compaction' for row in steps)


def test_an_update_of_a_current_store_neither_rewrites_nor_mentions_it(installation, capsys):
    with _open() as store:
        assert pages(store).auto_vacuum == 2
    before = _observe()
    transaction._execute(installation.payload, installation.directory)
    assert _result(installation) == 'committed' and _observe() == before
    shown = capsys.readouterr().out
    assert 'unused space' not in shown and 'Memory storage' not in shown


def test_an_update_continues_on_the_store_as_it_was_when_the_rewrite_cannot_finish(
    installation, old_store, monkeypatch, capsys,
):
    monkeypatch.setattr('daecore.storage.encrypted_snapshot._COMPACT_MARGIN_BYTES', 1 << 60)
    transaction._execute(installation.payload, installation.directory)
    assert _result(installation) == 'committed' and runtime.current_target() == installation.candidate
    assert _observe() == old_store
    assert 'no room for a compact copy' in capsys.readouterr().out


@pytest.mark.parametrize('boundary', ['store-compact-copy-verified', 'store-compact-copy-published'])
@pytest.mark.parametrize('action, status', [('run', 'committed'), ('run-as-starting-service', 'failed-restored')])
def test_an_update_that_dies_around_the_replacement_leaves_a_whole_store(
    installation, old_store, boundary, action, status,
):
    """Finishing the update ends with the compact store, and undoing it brings the saved one back."""
    item = installation
    crashed = run(item, 'run', boundary=boundary)
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    assert read_maintenance_status().active
    assert bool(list(item.home.rglob('snapshot.enc'))) is (boundary == 'store-compact-copy-verified')

    recovered = run(item, action)

    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert _result(item) == status and not read_maintenance_status().active
    space, identity, _file = _observe()
    assert identity == old_store[1]
    assert space.auto_vacuum == (2 if status == 'committed' else 0)
    # A copy the crash left unpublished goes with the next scheduled cleanup.
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        released_work(item.home)
    assert not list(item.home.rglob('snapshot.enc'))
