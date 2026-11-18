"""Checkpoint restoration preserves local name history without a fresh check."""

from contextlib import closing

from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.name_state import (
    ABSENCE_SECONDS,
    NameObservation,
    assertion_basis,
    current_targets,
    missing_workspaces,
)
from daecore.security.key_material import bootstrap_master, derive_memory_key
from tests._helpers.records import make_created_event, make_record
from tests.backup.checkpoint._restore_fixtures import (  # noqa: F401
    _canonical_mutation,
    _config,
    _offline_restore_host,
    _project_with,
    _restore,
)


def test_checkpoint_keeps_history_and_still_requires_the_new_process_check(tmp_path, monkeypatch):
    home, checkpoint = tmp_path / 'home', tmp_path / 'checkpoint'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    master = bootstrap_master(home=home)
    record = make_record('Use `old.py`.')
    record_id = record.id

    def project(home, **options):
        return CanonicalDatabase(home / 'projects' / 'default', derive_memory_key(master.key), **options)

    with _canonical_mutation():
        with closing(project(home)) as database:
            database.commit_remember(record, make_created_event(record.id, at=record.created_at))
            targets = current_targets(record, assertion_basis(record, database.subject_events_for_record(record_id), database.undone_effects_for_record(record_id)))
            at = record.created_at.timestamp()
            for offset, present in ((1, True), (100, False), (101 + ABSENCE_SECONDS, False)):
                observed = NameObservation('workspace', f'scan-{offset}', 'previous-process',
                                           at + offset, at + offset + 1, 'a' * 64, present)
                database.commit_name_observations(targets, {target: (observed,) for target in targets},
                                                 extracted=frozenset((target.record_id, target.assertion_id, target.key)
                                                                     for target in targets),
                                                 history_revision=database.name_history_revision(), erasure_generation=0)
            before = database.name_histories((record_id,))
            assert before
            named = make_record('Read `config.py`.')
            database.commit_remember(named, make_created_event(named.id, at=named.created_at))
            named_targets = current_targets(named, assertion_basis(named, database.subject_events_for_record(named.id), database.undone_effects_for_record(named.id)))
            named_at = named.created_at.timestamp() + 1
            observed = NameObservation('workspace', 'candidate-scan', 'previous-process', named_at, named_at + 1,
                                       'a' * 64, True, file_paths=('/workspace/alpha/config.py', '/workspace/beta/config.py'))
            database.commit_name_observations(
                named_targets, {target: (observed,) for target in named_targets},
                extracted=frozenset((target.record_id, target.assertion_id, target.key) for target in named_targets),
                history_revision=database.name_history_revision(), erasure_generation=0,
            )
            files_before = database.name_file_matches((named.id,))
            assert list(files_before.values()) == [('/workspace/alpha/config.py', '/workspace/beta/config.py')]
        CanonicalCheckpointEngine(home, master.key).create_explicit(checkpoint)
        with closing(project(home)) as database:
            later = at + 200 + ABSENCE_SECONDS
            returned = NameObservation('workspace', 'later-scan', 'previous-process', later, later + 1, 'a' * 64, True)
            database.commit_name_observations(targets, {target: (returned,) for target in targets},
                                             extracted=frozenset((target.record_id, target.assertion_id, target.key)
                                                                 for target in targets),
                                             history_revision=database.name_history_revision(),
                                             erasure_generation=database.erasure_generation_floor())
            assert database.name_histories((record_id,)) != before
    _project_with(monkeypatch, tmp_path, lambda config: 1)
    _restore(CanonicalCheckpointEngine(home, master.key), _config(home), checkpoint)
    with closing(project(home, mode='recovery-ro')) as database:
        assert database.name_histories((record_id,)) == before
        assert database.name_file_matches((named.id,)) == files_before
        for rows in before.values():
            assert missing_workspaces(rows.values(), workspace_ids=('workspace',),
                                      boot_id='previous-process', recheck_after=at)
            assert not missing_workspaces(rows.values(), workspace_ids=('workspace',),
                                          boot_id='current-process', recheck_after=at)
