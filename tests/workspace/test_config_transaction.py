"""Workspace-intake transaction — crashpoint drills and recovery convergence.

The stanza append and the registry entry land as one journaled unit. These
drills kill the transaction at every write boundary (in both orders) and
assert recovery converges: either both writes complete or the authority
reverts to its exact preimage bytes, comments included.
"""
from __future__ import annotations

import base64
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256

import pytest

from daecore.config import (
    AuthorityConfigError,
    load_authority_document,
)
from daecore.paths import home
from daecore.workspace import config_transaction as txn
from daecore.workspace import registry as registry_module
from daecore.workspace.journals import entry_payload, record_sha256
from daecore.workspace.registry import (
    Registry,
    WorkspaceEntry,
    load_registry,
)
from daecore.workspace.registry_changes import replace_workspace_if_current, set_workspace_disabled
from daecore.workspace.settings_writes import accept_active_authority
from tests._authority_fixtures import write_authority
from tests._helpers.workspace_registry import register_workspace

pytestmark = pytest.mark.usefixtures('configuration_authority')


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    (tmp_path / 'home').mkdir()
    return tmp_path


_PREIMAGE_COMMENT = '# operator note: hand-tuned before this intake'


def _seed_installation() -> bytes:
    """One registered workspace with a comment-bearing authority file."""
    register_workspace(WorkspaceEntry(
        workspace_id='ws-existing', display_name='existing', root_path='C:/p/e',
    ))
    path = write_authority(
        home(),
        workspace_ids=('ws-existing',),
        top_level=_PREIMAGE_COMMENT,
    )
    return path.read_bytes()


def _entry(wsid: str = 'ws-new') -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=wsid,
        root_path=f'C:/p/{wsid}',
        added_at='2026-08-13T00:00:00Z',
    )


def _compose(entry):
    """Minimal composer: append an empty stanza for the entry."""
    def compose(updated_registry):
        payload = (home() / 'daecore.toml').read_bytes()
        if not payload.endswith(b'\n'):
            payload += b'\n'
        return payload + f'\n[workspace."{entry.workspace_id}"]\n'.encode()

    return compose


def _write_registered_journal(
    entry: WorkspaceEntry, *, phase: str = 'registered',
) -> None:
    active = (home() / 'daecore.toml').read_bytes()
    from daecore.workspace.project_links import ProjectDescriptor

    txn._write_record({
        'descriptor': asdict(ProjectDescriptor.local(entry, None)),
        'schema_version': txn.SCHEMA_VERSION,
        'transaction_id': 'drill',
        'phase': phase,
        'workspace_id': entry.workspace_id,
        'entry': entry_payload(entry),
        'authority_existed': True,
        'authority_preimage_sha256': 'x' * 64,
        'authority_preimage_b64': '',
        'authority_postimage_sha256': sha256(active).hexdigest(),
        'authority_postimage_b64': base64.b64encode(active).decode('ascii'),
        'registry_preimage_signature': 'z',
    })


def test_happy_path_lands_both_writes_and_releases_the_journal():
    _seed_installation()
    entry = _entry()

    updated = txn.run_intake_transaction(
        entry, expected_registry=load_registry(), compose_authority=_compose(entry),
    )

    assert updated.get('ws-new') is not None
    assert load_registry().get('ws-new') is not None
    assert 'ws-new' in load_authority_document().stanzas
    assert not txn.config_transaction_path().exists()
    # The recovery copy tracks the exact committed bytes.
    active = (home() / 'daecore.toml').read_bytes()
    assert (home() / 'daecore.toml.last-valid').read_bytes() == active


def test_accepting_keeps_only_the_settings_setup_applied():
    from daecore.config import semantic_group_identities

    preimage = _seed_installation()
    copy = home() / 'daecore.toml.last-valid'
    applied = semantic_group_identities(load_authority_document())['setup']

    assert accept_active_authority(applied) is True
    assert copy.read_bytes() == preimage

    # An edit saved while setup ran, to other setup values or to an invalid
    # file, is left to the observer and status.
    for edit in (b'\n[setup.codex]\napproval_mode = "auto"\n', b'\n[daemon]\nkeep_runing = true\n'):
        (home() / 'daecore.toml').write_bytes(preimage + edit)
        assert accept_active_authority(applied) is True
        assert copy.read_bytes() == preimage


def test_an_older_journal_schema_is_reported_and_left_in_place():
    # Intake and reattachment recovery share this reader.
    _seed_installation()
    entry = load_registry().get('ws-existing')
    _write_registered_journal(entry)
    path = txn.config_transaction_path()
    predecessor = json.loads(path.read_text())
    predecessor['schema_version'] = 2
    predecessor['record_sha256'] = record_sha256(predecessor)
    path.write_text(json.dumps(predecessor), encoding='utf-8')
    before = path.read_bytes()

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'corrupt' and 'unsupported intake journal schema' in outcome.detail
    assert path.read_bytes() == before


def test_prior_recovery_and_new_intake_share_one_writer_lock_scope(monkeypatch):
    """No second intake can create a journal between recovery and prepare."""
    _seed_installation()
    entry = _entry()
    real_lock = registry_module.registry_writer_lock
    lock_entries = 0

    @contextmanager
    def counted_lock():
        nonlocal lock_entries
        lock_entries += 1
        with real_lock():
            yield

    monkeypatch.setattr(registry_module, 'registry_writer_lock', counted_lock)

    txn.run_intake_transaction(
        entry, expected_registry=load_registry(), compose_authority=_compose(entry),
    )

    assert lock_entries == 1


def test_existing_stanza_composes_nothing_and_still_registers():
    _seed_installation()
    entry = _entry('ws-second')
    write_authority(
        home(),
        workspace_ids=('ws-existing', 'ws-second'),
        top_level=_PREIMAGE_COMMENT,
    )
    before = (home() / 'daecore.toml').read_bytes()

    txn.run_intake_transaction(
        entry,
        expected_registry=load_registry(),
        compose_authority=lambda _updated: None,
    )

    assert load_registry().get('ws-second') is not None
    assert (home() / 'daecore.toml').read_bytes() == before
    assert not txn.config_transaction_path().exists()


def test_crash_between_stanza_and_registry_completes_on_recovery(monkeypatch):
    _seed_installation()
    entry = _entry()

    def _boom(_registry):
        raise OSError('synthetic crash before the registry write')

    with monkeypatch.context() as crash:
        crash.setattr(registry_module, 'save_registry_unlocked', _boom)
        with pytest.raises(OSError, match='synthetic crash'):
            txn.run_intake_transaction(
                entry,
                expected_registry=load_registry(),
                compose_authority=_compose(entry),
            )

    # Torn state: stanza written, entry unregistered, journal held.
    assert 'ws-new' in load_authority_document().stanzas
    assert load_registry().get('ws-new') is None
    # Last-valid must never get ahead of the registry half of the commit.
    recovery = home() / 'daecore.toml.last-valid'
    assert not recovery.exists() or recovery.read_bytes() != (
        home() / 'daecore.toml'
    ).read_bytes()
    record = json.loads(txn.config_transaction_path().read_text(encoding='utf-8'))
    assert record['phase'] == 'stanza_appended'

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'completed'
    assert load_registry().get('ws-new') is not None
    assert 'ws-new' in load_authority_document().stanzas
    assert (home() / 'daecore.toml.last-valid').read_bytes() == (
        home() / 'daecore.toml'
    ).read_bytes()
    assert not txn.config_transaction_path().exists()


def test_registry_drift_during_the_crash_window_reverts_byte_exact(monkeypatch):
    preimage = _seed_installation()
    entry = _entry()

    def _boom(_registry):
        raise OSError('synthetic crash before the registry write')

    with monkeypatch.context() as crash:
        crash.setattr(registry_module, 'save_registry_unlocked', _boom)
        with pytest.raises(OSError, match='synthetic crash'):
            txn.run_intake_transaction(
                entry,
                expected_registry=load_registry(),
                compose_authority=_compose(entry),
            )

    # Another actor changes metadata for an existing workspace while the
    # journal is open. The preimage still validates against that membership,
    # so byte-exact rollback is safe.
    register_workspace(WorkspaceEntry(
        workspace_id='ws-existing', display_name='existing', root_path='C:/p/e2',
    ))

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'reverted'
    # Byte-exact revert, comment included.
    assert (home() / 'daecore.toml').read_bytes() == preimage
    assert (home() / 'daecore.toml.last-valid').read_bytes() == preimage
    assert _PREIMAGE_COMMENT.encode('utf-8') in preimage
    assert not txn.config_transaction_path().exists()


def test_registry_membership_drift_that_cannot_match_preimage_fails_closed(
    monkeypatch,
):
    _seed_installation()
    entry = _entry()

    def _boom(_registry):
        raise OSError('synthetic crash before the registry write')

    with monkeypatch.context() as crash:
        crash.setattr(registry_module, 'save_registry_unlocked', _boom)
        with pytest.raises(OSError, match='synthetic crash'):
            txn.run_intake_transaction(
                entry,
                expected_registry=load_registry(),
                compose_authority=_compose(entry),
            )

    register_workspace(WorkspaceEntry(
        workspace_id='ws-rival', display_name='rival', root_path='C:/p/r',
    ))

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'corrupt'
    assert txn.config_transaction_path().exists()


def test_same_workspace_id_with_different_registry_entry_fails_closed(monkeypatch):
    _seed_installation()
    entry = _entry()

    def _boom(_registry):
        raise OSError('synthetic crash before the registry write')

    with monkeypatch.context() as crash:
        crash.setattr(registry_module, 'save_registry_unlocked', _boom)
        with pytest.raises(OSError, match='synthetic crash'):
            txn.run_intake_transaction(
                entry,
                expected_registry=load_registry(),
                compose_authority=_compose(entry),
            )

    register_workspace(WorkspaceEntry(
        workspace_id=entry.workspace_id,
        display_name='conflicting',
        root_path='C:/p/conflicting',
        added_at=entry.added_at,
    ))

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'corrupt'
    assert 'differs from the journaled' in outcome.detail
    assert txn.config_transaction_path().exists()


def test_prepared_crash_before_the_authority_write_releases(monkeypatch):
    _seed_installation()
    entry = _entry()

    from daecore import _atomic_file

    real_write = _atomic_file.atomic_write_bytes

    def _refuse_authority_write(path, payload):
        if path.name == 'daecore.toml':
            raise OSError('synthetic crash before the authority write')
        return real_write(path, payload)

    before = (home() / 'daecore.toml').read_bytes()
    with monkeypatch.context() as crash:
        crash.setattr(_atomic_file, 'atomic_write_bytes', _refuse_authority_write)
        with pytest.raises(OSError, match='synthetic crash'):
            txn.run_intake_transaction(
                entry,
                expected_registry=load_registry(),
                compose_authority=_compose(entry),
            )

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'released'
    assert (home() / 'daecore.toml').read_bytes() == before
    assert load_registry().get('ws-new') is None
    assert not txn.config_transaction_path().exists()


def test_registered_phase_journal_is_released():
    _seed_installation()
    entry = _entry()
    updated = txn.run_intake_transaction(
        entry, expected_registry=load_registry(), compose_authority=_compose(entry),
    )
    assert updated.get('ws-new') is not None
    # Simulate a crash after the registry write but before journal release.
    _write_registered_journal(entry)

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'released'
    assert not txn.config_transaction_path().exists()
    assert load_registry().get('ws-new') is not None


@pytest.mark.skipif(os.name != 'nt', reason='a backslash is a path separator only on Windows')
@pytest.mark.parametrize('phase', ['stanza_appended', 'registered'])
def test_recovery_treats_registry_path_serialization_as_the_same_entry(phase):
    _seed_installation()
    entry = WorkspaceEntry(
        workspace_id='ws-new',
        display_name='ws-new',
        root_path=r'C:\projects\ws-new',
        added_at='2026-08-13T00:00:00Z',
    )
    txn.run_intake_transaction(
        entry,
        expected_registry=load_registry(),
        compose_authority=_compose(entry),
    )
    assert load_registry().get('ws-new').root_path == 'C:/projects/ws-new'
    _write_registered_journal(entry, phase=phase)

    outcome = txn.recover_config_transaction()

    assert outcome.status in ('completed', 'released')
    assert not txn.config_transaction_path().exists()


def _add_whose_recovery_copy_write_fails(monkeypatch):
    """Both durable writes land; only the recovery copy and journal release remain."""
    _seed_installation()
    entry = _entry()

    def _sharing_violation(_payload, _path):
        raise OSError('synthetic sharing violation on the recovery copy')

    with monkeypatch.context() as failing:
        failing.setattr('daecore.config.update_recovery_copy', _sharing_violation)
        with pytest.raises(OSError, match='sharing violation'):
            txn.run_intake_transaction(
                entry, expected_registry=load_registry(), compose_authority=_compose(entry),
            )
    assert json.loads(txn.config_transaction_path().read_text(encoding='utf-8'))['phase'] == 'registered'
    assert load_registry().get('ws-new') is not None
    return home() / 'daecore.toml', home() / 'daecore.toml.last-valid'


def test_registered_journal_left_by_a_failed_recovery_copy_survives_a_later_authority_edit(monkeypatch):
    active, copy = _add_whose_recovery_copy_write_fails(monkeypatch)
    active.write_bytes(active.read_bytes() + b'# operator edit after the reported failure\n')

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'released'
    assert not txn.config_transaction_path().exists()
    # The operator's valid edit is the newest good state.
    assert copy.read_bytes() == active.read_bytes()


def test_a_broken_edit_after_a_finished_add_keeps_the_last_good_recovery_copy(monkeypatch):
    active, copy = _add_whose_recovery_copy_write_fails(monkeypatch)
    before = copy.read_bytes() if copy.exists() else None
    active.write_bytes(active.read_bytes() + b'\n[broken\n')

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'released'
    assert not txn.config_transaction_path().exists()
    assert (copy.read_bytes() if copy.exists() else None) == before


def test_registered_phase_requires_the_exact_journaled_entry():
    _seed_installation()
    entry = _entry()
    txn.run_intake_transaction(
        entry, expected_registry=load_registry(), compose_authority=_compose(entry),
    )
    _write_registered_journal(entry)
    register_workspace(WorkspaceEntry(
        workspace_id=entry.workspace_id,
        display_name='conflicting',
        root_path='C:/p/conflicting',
        added_at=entry.added_at,
    ))

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'corrupt'
    assert 'differs from the journaled' in outcome.detail
    assert txn.config_transaction_path().exists()


def test_recovery_refuses_a_postimage_modified_after_the_crash(monkeypatch):
    _seed_installation()
    entry = _entry()

    def _boom(_registry):
        raise OSError('synthetic crash before the registry write')

    with monkeypatch.context() as crash:
        crash.setattr(registry_module, 'save_registry_unlocked', _boom)
        with pytest.raises(OSError, match='synthetic crash'):
            txn.run_intake_transaction(
                entry,
                expected_registry=load_registry(),
                compose_authority=_compose(entry),
            )

    with (home() / 'daecore.toml').open('ab') as stream:
        stream.write(b'# concurrent operator edit\n')

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'corrupt'
    assert load_registry().get('ws-new') is None
    assert txn.config_transaction_path().exists()


def test_no_write_composer_must_already_match_updated_registry():
    _seed_installation()

    with pytest.raises(AuthorityConfigError, match='ws-new'):
        txn.run_intake_transaction(
            _entry(),
            expected_registry=load_registry(),
            compose_authority=lambda _updated: None,
        )

    assert load_registry().get('ws-new') is None


def test_corrupt_journal_fails_closed():
    _seed_installation()
    txn.config_transaction_path().write_text('{ not json', encoding='utf-8')

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'corrupt'
    # A corrupt journal blocks new intakes rather than guessing, and names why.
    with pytest.raises(OSError, match=r'earlier workspace change could not be finished \(Expecting property name'):
        txn.run_intake_transaction(
            _entry(),
            expected_registry=load_registry(),
            compose_authority=lambda _updated: None,
        )


def test_current_journal_schema_rejects_unknown_outer_fields():
    _seed_installation()
    _write_registered_journal(_entry())
    path = txn.config_transaction_path()
    record = json.loads(path.read_text(encoding='utf-8'))
    record['future_field'] = 'must not be ignored'
    record['record_sha256'] = record_sha256(record)
    path.write_text(json.dumps(record), encoding='utf-8')

    outcome = txn.recover_config_transaction()

    assert outcome.status == 'corrupt'
    assert 'fields do not match' in outcome.detail


def test_daemon_boot_refuses_a_corrupt_transaction(monkeypatch):
    from daecore import exit_codes
    from daecore.daemon_process.serve import _serve_with_lifecycle_lease

    monkeypatch.setattr(
        txn,
        'recover_config_transaction',
        lambda: txn.RecoveryOutcome('corrupt', 'synthetic corrupt journal'),
    )

    rc = _serve_with_lifecycle_lease(
        host='127.0.0.1', port=0, pidfile=None, allow_remote=False, startup_lease=None,
    )

    assert rc == exit_codes.FAILED


def test_expected_registry_mismatch_refuses_before_any_write():
    _seed_installation()
    before = (home() / 'daecore.toml').read_bytes()
    stale = Registry(workspaces=())  # not what is on disk

    with pytest.raises(ValueError, match='registry changed'):
        txn.run_intake_transaction(
            _entry(),
            expected_registry=stale,
            compose_authority=_compose(_entry()),
        )

    assert (home() / 'daecore.toml').read_bytes() == before
    assert load_registry().get('ws-new') is None
    assert not txn.config_transaction_path().exists()


@pytest.mark.parametrize("mutation", ["disable", "observation"])
def test_availability_mutation_refuses_a_corrupt_configuration_journal(mutation):
    _seed_installation()
    expected = load_registry().get('ws-existing')
    path = registry_module.registry_path()
    before = path.read_bytes()
    journal = txn.config_transaction_path()
    journal.write_bytes(b'{malformed')

    with pytest.raises(ValueError, match='configuration recovery is required'):
        if mutation == 'disable':
            set_workspace_disabled(expected.workspace_id, True)
        else:
            replace_workspace_if_current(expected, replace(expected, availability='missing'))

    assert path.read_bytes() == before
    assert journal.read_bytes() == b'{malformed'


def test_availability_mutation_recovers_pending_membership_before_writing():
    _seed_installation()
    _write_registered_journal(load_registry().get('ws-existing'))

    changed = set_workspace_disabled('ws-existing', True)

    assert changed.disabled
    assert load_registry().get('ws-existing') == changed
    assert not txn.config_transaction_path().exists()
