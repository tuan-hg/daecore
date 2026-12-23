"""The whole `daecore refresh` command on a damaged index, from its entry point: it also decides how it may run.

Real: the entry point, its permissions, the encrypted index files and Doctor. The embedding model and the memory
reading are doubles.
"""
from __future__ import annotations

import json
import socket
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore.storage.index.pointer import pointer_path
from tests._authority_fixtures import write_authority
from tests._helpers.memory_capacity import build_memory
from tests.cli.test_refresh_damaged_index import (
    VERIFIED,
    _doctor,
    _lose_one_page,
    _overwrite,
    _rows,
)


@pytest.fixture
def daecore(tmp_path, isolated_daecore_home, controlled_embedder, monkeypatch, capsys):
    """Run one command line as a person does, from a folder with one document, and return its code and output."""
    from daecore.cli.entry import main

    with socket.socket() as free:
        free.bind(('127.0.0.1', 0))
        monkeypatch.setenv('DAECORE_DAEMON_PORT', str(free.getsockname()[1]))
    folder = tmp_path / 'repo'
    (folder / 'docs').mkdir(parents=True)
    (folder / 'docs' / 'note.md').write_text('# Note\n\nOne lesson worth finding.\n', encoding='utf-8')
    monkeypatch.chdir(folder)
    isolated_daecore_home.mkdir(exist_ok=True)
    write_authority(isolated_daecore_home)

    def run(*line):
        monkeypatch.setattr(sys, 'argv', ['daecore', *line])
        capsys.readouterr()
        try:
            code = main()
        except SystemExit as stop:
            code = stop.code
        shown = capsys.readouterr()
        return code or 0, ' '.join((shown.out + shown.err).split())

    return run


@pytest.fixture
def home(daecore, canonical_memory):
    """The home's index over that memory alone."""
    from daecore.config import load_config

    config = load_config()
    return SimpleNamespace(config=config, memory=canonical_memory, pointer=pointer_path(config.index_path))


@pytest.fixture
def canonical_memory(daecore):
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.retrieval.rebuild import rebuild_restored_memories
    from daecore.workspace.registry import Registry

    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['projection-outbox'], initiator=Initiator.SCHEDULER):
        with closing(MemoryStore(load_config())) as store:
            memory = store.remember('A lesson about turbines that must survive.').record.id
        rebuild_restored_memories(load_config(), Registry())
    return memory


def _served(home):
    served = home.pointer.with_name(json.loads(home.pointer.read_text(encoding='utf-8'))['filename'])
    for suffix in ('-wal', '-shm'):
        served.with_name(served.name + suffix).unlink(missing_ok=True)
    return served


def _short_of_memory(monkeypatch) -> None:
    monkeypatch.setattr('daecore.retrieval.build.residency.capture_build_memory',
                        lambda *_args, **_options: build_memory(host=1 << 28, device=1 << 28))


def test_freeing_memory_lets_the_command_repair_the_index(daecore, home, tmp_path):
    assert daecore('add', str(tmp_path / 'repo'), '--yes')[0] == 0
    _lose_one_page(_served(home))
    with pytest.MonkeyPatch.context() as short:
        _short_of_memory(short)
        code, said = daecore('refresh', '--all')
    assert code != 0 and 'close other programs, then run `daecore refresh --all`' in said
    assert _doctor() == 'retrieval_index_unusable'
    assert daecore('refresh', '--all')[0] == 0
    assert _doctor() == VERIFIED and _rows(home) == [(None, 1), (home.memory, 1)]


def test_memory_that_runs_out_during_the_repair_gets_the_same_advice(daecore, home, tmp_path, monkeypatch):
    """A second run could not stop Daecore over a damaged index, so it must not be promised."""
    from daecore.inference.residency import ResidencyEscalationRequired
    from daecore.retrieval import rebuild
    from daecore.retrieval.resource_posture import decide_daemon_build_residency

    assert daecore('add', str(tmp_path / 'repo'), '--yes')[0] == 0
    _overwrite(_served(home))

    def runs_out(*_args, **_options):
        raise ResidencyEscalationRequired(decide_daemon_build_residency(home.config))

    monkeypatch.setattr(rebuild, 'rebuild_index', runs_out)
    code, said = daecore('refresh', '--all')
    assert code != 0 and 'close other programs, then run `daecore refresh --all`' in said
    assert 'stops Daecore while it works' not in said


def test_a_home_with_only_memories_is_repaired_once_it_has_a_folder(daecore, home, tmp_path):
    _overwrite(_served(home))
    code, said = daecore('refresh', '--all')
    assert code != 0 and 'fix: daecore add <path>' in said
    assert 'fix: daecore refresh' in daecore('add', str(tmp_path / 'repo'), '--yes')[1]
    assert daecore('refresh')[0] == 0
    assert _doctor() == VERIFIED and _rows(home) == [(None, 1), (home.memory, 1)]
