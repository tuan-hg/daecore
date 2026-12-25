"""Setup and `daecore update` compare the index with the package while the service may be publishing its first index."""
from __future__ import annotations

import threading
from contextvars import copy_context

import pytest

from daecore import reconcile
from daecore.storage.index import connections, metadata
from daecore.storage.index.generations.candidates import begin_generation
from daecore.storage.index.generations.lease import generation_lease
from daecore.storage.index.generations.publication import commit_generation
from daecore.storage.index.pointer import GenerationActivationError, pointer_path, read_pointer
from tests._helpers.serving_index import config_for_index, create_index


def _publish(base):
    """Publish a generation that matches the installed package."""
    with generation_lease(base):
        path = begin_generation(base)
        create_index(path)
        conn = connections.open_db(path)
        try:
            for key, value in reconcile.package_fingerprints(reconcile.RECONCILE_RULES, config_for_index(base)).items():
                metadata.set_meta(conn, key, value)
            conn.commit()
        finally:
            conn.close()
        commit_generation(base, path)


def _setup_check(config):
    return reconcile.plan_beside_service(config) == ()


def _update_check(config):
    """The plan that `daecore update` asks the installed runtime for, while its service runs."""
    from daecore.cli.commands.drift import cmd_drift_plan

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr('daecore.config.load_config', lambda: config)
        return cmd_drift_plan(None) == 0


@pytest.mark.parametrize('check', [_setup_check, _update_check])
def test_an_index_that_is_being_published_is_waited_for(tmp_path, monkeypatch, index_and_store_write_authority, check):
    base = tmp_path / 'index.db'
    between, looked = threading.Event(), threading.Event()

    def pause(name):
        """Hold the publication between its two writes until the reader has looked."""
        if name == 'activation-marker-published':
            between.set()
            assert looked.wait(30)

    def look(config):
        try:
            return plan(config)
        except GenerationActivationError:
            looked.set()
            raise

    plan = reconcile.plan_current
    monkeypatch.setattr(reconcile, 'plan_current', look)
    monkeypatch.setattr('daecore.testing.crashpoints.crashpoint', pause)
    publisher = threading.Thread(target=copy_context().run, args=(_publish, base))
    publisher.start()
    try:
        assert between.wait(30)
        with pytest.raises(GenerationActivationError):
            read_pointer(base)
        assert check(config_for_index(base))
    finally:
        looked.set()
        publisher.join(30)
    assert read_pointer(base).generation == 1


def test_a_pointer_that_is_really_lost_is_still_an_error(tmp_path, index_and_store_write_authority):
    base = tmp_path / 'index.db'
    _publish(base)
    pointer_path(base).unlink()
    with pytest.raises(GenerationActivationError, match='pointer is missing'):
        reconcile.plan_beside_service(config_for_index(base))
