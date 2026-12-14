"""The builder can delegate a memory write but never another publication."""
from __future__ import annotations

import multiprocessing
import os

import pytest

from daecore.storage.index import generations


def _own_window(base, pipe):
    with generations.generation_lease(base), generations.projection_window(base) as journal:
        pipe.send(journal.token)
        if pipe.recv() == 'die':
            os._exit(19)
        pipe.send('closing')
    pipe.send('closed')


@pytest.mark.parametrize('crash', [False, True])
def test_a_new_owner_cannot_pass_the_last_writer_even_if_the_builder_dies(tmp_path, crash):
    base = tmp_path / 'index.db'
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    builder = ctx.Process(target=_own_window, args=(base, child))
    builder.start()
    child.close()
    try:
        assert parent.poll(30)
        token = parent.recv()
        assert token
        with generations.memory_projection_lease(base) as grant:
            assert grant.token == token
            with pytest.raises(generations.GenerationLeaseHeldError), generations.memory_projection_lease(base):
                pytest.fail('two memory writers entered')
            parent.send('die' if crash else 'close')
            if crash:
                builder.join(30)
                assert builder.exitcode == 19
            else:
                assert parent.poll(30) and parent.recv() == 'closing'
            with pytest.raises(generations.GenerationLeaseHeldError), generations.generation_lease(base):
                pytest.fail('publication raced the worker')
        if not crash:
            assert parent.poll(30) and parent.recv() == 'closed'
            builder.join(30)
            assert builder.exitcode == 0
        with generations.generation_lease(base):
            with pytest.raises(generations.GenerationLeaseHeldError), generations.memory_projection_lease(base):
                pytest.fail('a stale token authorized another write')
        with generations.memory_projection_lease(base) as ordinary:
            assert ordinary.token is None
    finally:
        parent.close()
        if builder.is_alive():
            builder.terminate()
            builder.join(30)
        builder.close()


def test_a_caller_without_the_generation_lease_cannot_grant_a_write(tmp_path):
    base = tmp_path / 'index.db'
    with generations.projection_window(base) as window:
        assert window is None
        with generations.generation_lease(base):
            with pytest.raises(generations.GenerationLeaseHeldError), generations.memory_projection_lease(base):
                pytest.fail('an unleased caller delegated a write')
