"""Checkpoint restoration brings back the published code reference check, which reads show without a fresh one."""

from contextlib import closing

from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.memory.code_references.decisions import ABSENCE_SECONDS
from daecore.memory.store import MemoryStore
from daecore.security.key_material import bootstrap_master, derive_memory_key
from tests._helpers.name_rounds import flags, histories, matched_files, publish_round
from tests.backup.checkpoint._restore_fixtures import (  # noqa: F401
    _canonical_mutation,
    _config,
    _offline_restore_host,
    _project_with,
    _restore,
)
from tests.memory.test_name_history import NOW

FILES = ('/workspace/alpha/config.py', '/workspace/beta/config.py')


def test_checkpoint_restores_the_published_check_and_its_file_matches(tmp_path, monkeypatch):
    home, checkpoint = tmp_path / 'home', tmp_path / 'checkpoint'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    master = bootstrap_master(home=home)
    config = _config(home)

    def opened():
        return closing(MemoryStore(config, encryption_key=derive_memory_key(master.key)))

    at = NOW.timestamp()
    with _canonical_mutation(), opened() as store:
        record = store.remember('Use `old.py`.', now=NOW).record
        named = store.remember('Read `config.py`.', now=NOW).record
        for offset, present in ((1, True), (100, False), (101 + ABSENCE_SECONDS, False)):
            publish_round(store, at + offset,
                          lambda target, _workspace, present=present: present or target.record_id == named.id,
                          files=lambda target, _workspace: FILES if target.record_id == named.id else ())
        before = (histories(store, (record.id, named.id)), matched_files(store, named.id))
        assert flags(store, record.id) == ('old.py',) and before[1] == [FILES]
    CanonicalCheckpointEngine(home, master.key).create_explicit(checkpoint)
    with _canonical_mutation(), opened() as store:
        assert publish_round(store, at + 200 + ABSENCE_SECONDS, True).published
        assert flags(store, record.id) == ()
    _project_with(monkeypatch, tmp_path, lambda config: 1)
    _restore(CanonicalCheckpointEngine(home, master.key), config, checkpoint)
    with _canonical_mutation(), opened() as store:
        # A published result is not bound to the process that checked: the flag reads at once.
        assert (histories(store, (record.id, named.id)), matched_files(store, named.id)) == before
        assert flags(store, record.id) == ('old.py',)
