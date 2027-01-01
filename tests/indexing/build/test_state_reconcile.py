"""A candidate's handoff and the changes it attests share a transaction."""
from __future__ import annotations

import pytest

from daecore.retrieval.build import candidate_seal, state
from daecore.storage.index import file_ledger
from tests._helpers.build_contract import begin_candidate_checkpoint, make_build_semantic_contract


def test_a_handoff_cannot_advance_before_the_candidate_is_sealed(conn):
    file_ledger.init_file_ledger(conn)
    begin_candidate_checkpoint(conn, contract=make_build_semantic_contract(), basis={'scope': 'ws'},
                               build_id='build', started_at='2026-07-18T12:00:00Z')
    before = state.read_ledger_handoff(conn)
    with pytest.raises(state.BuildStateIntegrityError):
        state.record_ledger_handed_over(conn)
    with pytest.raises(state.BuildStateIntegrityError):
        candidate_seal.complete_ledger_handoff(conn)
    assert state.read_ledger_handoff(conn) == before


def test_the_dropped_list_and_the_change_it_describes_rollback_together(conn):
    file_ledger.init_file_ledger(conn)
    begin_candidate_checkpoint(conn, contract=make_build_semantic_contract(), basis={'scope': 'ws'},
                               build_id='build', started_at='2026-07-18T12:00:00Z')
    original = file_ledger.LedgerWorkspace('ws', None, '[]', False)
    file_ledger.write_workspace(conn, original)
    conn.commit()
    before = state.read_ledger_handoff(conn)
    conn.execute("DELETE FROM ledger_workspaces WHERE workspace_id = 'ws'")
    state.record_ledger_dropped(conn, ['ws'], emptied=[], outcomes={'ws': 'dropped'})
    assert state.read_ledger_handoff(conn).dropped == ('ws',)
    conn.rollback()
    assert file_ledger.read_workspace(conn, 'ws') == original
    assert state.read_ledger_handoff(conn) == before
