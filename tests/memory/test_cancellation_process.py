"""Abrupt process death never splits a durable cancellation's inverse and removal."""
from __future__ import annotations

import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from daecore.memory.canonical.erasure_ledger import ErasureAuthority
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.store import MemoryStore
from daecore.testing.crashpoints import CRASH_EXIT_CODE
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('disposition', ['created', 'reused', 'reopened', 'none'])
@pytest.mark.parametrize('boundary', [
    'before-intent', 'intent-committed', 'before-canonical-commit', 'canonical-committed',
])
def test_cancellation_recovers_only_after_its_durable_intent(tmp_path, disposition, boundary):
    config = store_config(tmp_path)
    with closing(MemoryStore(config)) as store:
        original = store.remember('The current decision before the accident.').record
        winner = None
        if disposition != 'none':
            winner = store.remember('The accidental decision.',
                                    _pending_winner_for=original.id if disposition == 'created' else None).record
        if disposition == 'reopened':
            supersede_record(store, winner.id, CorrectionRequest(
                reason='No longer used.', expected_revisions=reviewed_revisions(store, winner.id),
            ))
            winner = store.get(winner.id)
        corrected = supersede_record(
            store, original.id, CorrectionRequest(
                reason='An accidental correction.',
                expected_revisions=reviewed_revisions(store, original.id, winner=winner,
                                                 winner_created=disposition == 'created'),
            ), replacement=Replacement(winner, created=disposition == 'created', activate=disposition == 'created') if winner is not None else None,
        )
        before = [record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()
    env = {**os.environ, 'DAECORE_CRASHPOINT': 'drill:correction-cancel-' + boundary}
    child = subprocess.run([sys.executable, str(Path(__file__).with_name('_cancel_process.py')),
                            str(tmp_path), corrected['correction_id']],
                           env=env, capture_output=True, text=True, timeout=30)
    assert child.returncode == CRASH_EXIT_CODE, child.stdout + child.stderr
    with closing(MemoryStore(config)) as recovered:
        if boundary == 'before-intent':
            assert ([record.to_dict() for record in recovered.list_records(include_inactive=True)],
                    recovered.list_events()) == before
        else:
            assert recovered.get(original.id).is_current
            if disposition == 'created':
                assert recovered.get(winner.id) is None
            elif winner is not None:
                assert recovered.get(winner.id).is_current is (disposition == 'reused')
            assert recovered.database.erasure_generation_floor() == 1
            with ErasureAuthority.open(config.memory_root.parent, key_config=config) as authority:
                assert authority.pending_cancellations() == ()
                assert len(authority.exclusions().cancellations) == 1
