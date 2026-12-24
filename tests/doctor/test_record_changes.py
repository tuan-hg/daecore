"""A health record that changes or is damaged while Doctor runs never ends in a sealed result.

Real ledger, receipts, backup check and integrity proof. The subject pin is told nothing moved, so
only Doctor's own reads of the record can notice.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.assurance.events import AssuranceEventType
from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
from daecore.assurance.integrity.transparency import derive_signing_seed, write_signed_checkpoint
from daecore.assurance.monitoring import AssuranceMonitor
from daecore.assurance.providers import ProviderRegistry
from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.backup.checkpoint.contracts import CheckpointInventoryEntry
from daecore.backup.checkpoint.provider import RecoverySemanticProvider
from daecore.doctor.store import ReceiptStore
from daecore.storage.meta_store import open_meta_store
from tests._helpers.raw_assurance import rechain
from tests.doctor.test_campaign import _runner

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

KEY = b'k' * 32
NOW = datetime(2026, 8, 14, tzinfo=UTC)
OLD = {'decision_kind': 'old.decision', 'outcome': 'accepted'}


def _append(_connection, ledger):
    ledger.append(AssuranceEventType.DECISION_COMMITTED, {'decision_kind': 'other.writer', 'outcome': 'accepted'},
                  correlation_id='other-writer')


def _damage(connection, _ledger):
    """Change an old event and leave its hash, and everything after it, alone."""
    changed = json.dumps({**OLD, 'outcome': 'refused'}, sort_keys=True, separators=(',', ':'))
    assert connection.execute('UPDATE assurance_ledger SET payload=? WHERE sequence=1', (changed,)).rowcount == 1
    connection.commit()


def _rewrite(connection, ledger):
    """Change an old event and make every later hash and the head agree with it."""
    _damage(connection, ledger)
    rechain(connection)


CHANGES = {'append': _append, 'damage': _damage, 'rewrite': _rewrite}


class _Doctor:
    """One Doctor run over a small real record that another writer changes once, at ``where``."""

    def __init__(self, home, where, change):
        self._home, self._where, self._change = home, where, change
        self.meta = open_meta_store(home, KEY)
        self.ledger = self.meta.assurance_ledger()
        self.ledger.append(AssuranceEventType.DECISION_COMMITTED, OLD, correlation_id='old')
        self.ledger.append(AssuranceEventType.RECOVERY_APPLICABILITY_LATCHED, {'state': 'applicable'},
                           correlation_id='latched')
        write_signed_checkpoint(meta_store=self.meta, ledger=self.ledger, signing_seed=derive_signing_seed(KEY),
                                checkpoint_id='ckpt-earlier')
        self._owner = AssuranceIntegrityOwner(home=home, ledger=self.ledger, meta_store=self.meta, master_key=KEY)
        monitor = AssuranceMonitor(build_builtin_catalog(), ProviderRegistry(), self.ledger, integrity_owner=self._owner)
        receipts = ReceiptStore(self.meta, self.ledger, monitor, master_key=KEY, integrity_owner=self._owner,
                                checkpoint_writer=self._sign)
        self._runner, _catalog, _calls = _runner(store=receipts)
        backups = _backup_check(home, self.ledger, after_second_look=lambda: self._reach('after the second look'))
        providers = self._runner.providers
        checked = providers.require('storage.encryption.provider')
        observe = checked.observe_campaign

        def observed(*args):
            self._reach('during the checks')
            return observe(*args)

        checked.observe_campaign = observed
        self._runner.providers = ProviderRegistry(
            backups if name == backups.provider_id else providers.require(name) for name in providers.ids())

    def _reach(self, where):
        if where == self._where:
            self._where = None
            other = open_meta_store(self._home, KEY, allow_provision=False)
            try:
                CHANGES[self._change](other._connection(), other.assurance_ledger())
            finally:
                other.close()

    def _sign(self, **kwargs):
        self._reach('before the signature')
        checkpoint = write_signed_checkpoint(**kwargs)
        self._reach('after the signature')
        return checkpoint

    def run(self):
        self._reach('before the run')
        result = self._runner.run()
        assert self._where is None, 'the change must have been made'
        return result

    def outcome(self, result):
        kinds = [row[0] for row in self.meta._connection().execute(
            'SELECT event_type FROM assurance_ledger ORDER BY sequence').fetchall()]
        checks = {check.check_id: check for area in result.areas for check in area.checks}
        return {
            'scan': result.scan.completeness.value,
            'why': (result.blocker or {}).get('reason_code') or checks['runtime.configuration.health'].reason_code,
            'changed': result.scan.changed,
            'stored': kinds.count('observation.recorded') > 0,
            'signed': len(self.meta.read_checkpoints()) > 1,
            'breach': self._owner.watcher.current_state().active,
        }


def _backup_check(home, ledger, *, after_second_look):
    """Doctor's own backup check over one kept backup, whose separate restore is not the subject here."""

    class BackupCheck(RecoverySemanticProvider):
        def identity_digest(self, health):
            digest = super().identity_digest(health)
            after_second_look()
            return digest

    kept = home / 'kept-backup'
    kept.mkdir()
    (kept / 'state.enc').write_bytes(b'backup')
    entry = CheckpointInventoryEntry(
        checkpoint_id='kept-backup', path=kept, created_at=NOW - timedelta(days=1), manifest_digest='a' * 64,
        source_digest='b' * 64, expires_at=None, declared_compatible=True)
    return BackupCheck(
        ledger, SimpleNamespace(managed_inventory=lambda: (entry,)), master_key=KEY, clock=lambda: NOW,
        verifier=lambda *_args, **_kwargs: SimpleNamespace(evidence_digest='c' * 64))


def _voided(why, *changed):
    return {'scan': 'invalidated', 'why': why, 'changed': changed, 'stored': False, 'signed': False, 'breach': False}


def _unsealed(why, *, signed, breach):
    return {'scan': 'interrupted', 'why': why, 'changed': (), 'stored': True, 'signed': signed, 'breach': breach}


@pytest.mark.parametrize(('where', 'change', 'expected'), [
    ('during the checks', 'append', _voided('subject_identity_changed', 'assurance_record')),
    ('during the checks', 'damage', _voided('subject_identity_unverified')),
    ('during the checks', 'rewrite', _voided('subject_identity_changed', 'assurance_record')),
    ('after the second look', 'append', _voided('subject_identity_changed', 'assurance_record')),
    ('after the second look', 'damage', _voided('subject_identity_unverified')),
    ('after the second look', 'rewrite', _voided('subject_identity_changed', 'assurance_record')),
    ('before the signature', 'damage', _unsealed('proof_checkpoint_failed', signed=False, breach=False)),
    ('before the signature', 'rewrite', _unsealed('proof_checkpoint_failed', signed=False, breach=False)),
    ('after the signature', 'damage', _unsealed('assurance_integrity_failed', signed=True, breach=True)),
    ('after the signature', 'rewrite', _unsealed('checkpoint_root_invalid', signed=True, breach=True)),
])
def test_a_record_changed_during_the_run_voids_it_or_fails_its_proof(tmp_path, where, change, expected):
    doctor = _Doctor(tmp_path, where, change)
    try:
        result = doctor.run()
        assert doctor.outcome(result) == expected
        assert not result.evidence_persisted and result.verdict.value == 'failed'
    finally:
        doctor.meta.close()


def test_a_record_damaged_before_the_run_gets_no_results_and_no_backup_verdict(tmp_path):
    doctor = _Doctor(tmp_path, 'before the run', 'damage')
    try:
        result = doctor.run()
        assert result.scan.completeness.value == 'partial' and not result.evidence_persisted
        assert result.blocker['reason_code'] == 'proof_persistence_failed'
        backups = next(record for record in result.scan.providers if record.provider_id == RecoverySemanticProvider.provider_id)
        # Whether a backup is needed is read from the damaged record.
        assert backups.reason_code == 'provider_planning_failed'
        assert len(doctor.ledger.scans()) == 0 and len(doctor.meta.read_checkpoints()) == 1
    finally:
        doctor.meta.close()
