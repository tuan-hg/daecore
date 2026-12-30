"""A Daecore home with one real encrypted memory, and an uninstall that stops where a test wants."""
from __future__ import annotations

import os
import sys
from contextlib import closing

import pytest

PLAIN = ('uninstall', '--yes')
PURGE = ('uninstall', '--purge', '--yes', '--confirm-purge', 'PURGE')


class Killed(BaseException):
    """The process ends here: nothing after this point runs, no handler either."""


def remember_one_thing(home) -> None:
    """Give ``home`` settings, keys, one memory and some of the files an uninstall deletes."""
    from daecore.config import load_daemon_config
    from daecore.memory.store import MemoryStore
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.security import key_material
    from tests._helpers.records import commit_test_records, make_record

    (home / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
    with operation_scope(INTERNAL_OPERATION_TYPES['key-material-provision'], initiator=Initiator.INTERNAL):
        key_material.bootstrap_master()
    with (operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL),
          closing(MemoryStore(load_daemon_config())) as store):
        commit_test_records(store.database, [make_record('We decided to ship on Tuesday.')])
    (home / 'index.db.gen-0001').write_bytes(b'IDX')
    (home / 'models').mkdir()
    (home / 'models' / 'blob.onnx').write_bytes(b'M')


def memories(home) -> int:
    """How many memories a later setup could adopt."""
    from daecore.setup.uninstall_bundle_proof import prove_bundle_adoptable

    return prove_bundle_adoptable(home).record_count


def run(monkeypatch, *arguments: str):
    """The exit code of one whole ``daecore`` command."""
    from daecore.cli import entry

    monkeypatch.setattr(sys, 'argv', ['daecore', *arguments])
    with pytest.raises(SystemExit) as ended:
        entry.main()
    return ended.value.code


def stop_at_step(monkeypatch, step: str, arguments, stop: type[BaseException] = Killed):
    """Run an uninstall that stops right after it recorded ``step``."""
    from daecore.daemon import uninstall_transaction

    mark = uninstall_transaction.mark_uninstall_step

    def marks(transaction_id, name):
        record = mark(transaction_id, name)
        if name == step:
            raise stop
        return record

    with monkeypatch.context() as patched:
        patched.setattr(uninstall_transaction, 'mark_uninstall_step', marks)
        return _stopped(patched, arguments, stop)


def stop_after_deleting(monkeypatch, name: str, arguments) -> None:
    """Run an uninstall that dies right after the file or folder called ``name`` is gone."""
    with monkeypatch.context() as patched:
        for change in ('unlink', 'rmdir'):
            original = getattr(os, change)

            def deletes(path, *args, _original=original, **options):
                _original(path, *args, **options)
                if os.path.basename(os.fspath(path)) == name:
                    raise Killed

            patched.setattr(os, change, deletes)
        _stopped(patched, arguments, Killed)


def _stopped(patched, arguments, stop):
    if stop is KeyboardInterrupt:
        return run(patched, *arguments)
    with pytest.raises(stop):
        run(patched, *arguments)
    return None
