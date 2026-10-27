"""Doctor retains verified diagnostics after standalone report retirement."""
from contextlib import closing
from dataclasses import replace

import pytest

from daecore.assurance.diagnostics import build_diagnostics
from daecore.assurance.events import AssuranceEventType
from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
from daecore.assurance.ledger import LedgerIntegrityError
from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.storage.meta_store import open_meta_store

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_doctor_context_is_bound_to_verified_rows_and_recovers_after_new_proof(tmp_path):
    with closing(open_meta_store(tmp_path, b'a' * 32)) as store:
        ledger = store.assurance_ledger()
        ledger.append(AssuranceEventType.FINDING_OPENED, {
            'issue_key': 'runtime.configuration:global', 'occurrence_id': 'occ-1',
            'health_id': 'runtime.configuration.health', 'state': 'open',
            'evidence_digest': 'b' * 64, 'reason_code': 'configuration_unreadable',
        }, correlation_id='diagnosis')
        owner = AssuranceIntegrityOwner(home=tmp_path, ledger=ledger, meta_store=store, master_key=b'a' * 32)
        catalog = build_builtin_catalog()
        proof = owner.prove_consistency()
        result = build_diagnostics(ledger, proof, catalog=catalog)
        assert result['integrity']['ledger_sequence'] == 1
        assert result['findings'][0]['name'] == 'Installation and settings'
        assert result['findings'][0]['reason_code'] == 'configuration_unreadable'
        assert result['repairs'] == result['breaches'] == []
        with pytest.raises(LedgerIntegrityError):
            build_diagnostics(ledger, replace(proof, ledger_hash='0' * 64), catalog=catalog)
        ledger.append(AssuranceEventType.DECISION_COMMITTED,
                      {'decision_kind': 'diagnosis', 'outcome': 'advanced'}, correlation_id='advanced')
        with pytest.raises(LedgerIntegrityError, match='report boundary'):
            build_diagnostics(ledger, proof, catalog=catalog)
        assert build_diagnostics(ledger, owner.prove_consistency(), catalog=catalog)['findings'] == result['findings']
