"""What a recovery records about its evidence, which manifests written by earlier releases must still match."""
from __future__ import annotations

import hashlib

from daecore.operations.recovery_contracts import operation_evidence_sha256


def test_the_evidence_hash_is_the_sha256_of_its_fields_as_canonical_json():
    # Sorted keys, no spaces, UTF-8: a manifest written by an earlier release binds this exact digest.
    canonical = '{"count":2,"phase":"cutover","update":"journal-1","\u00e9":"\u00e9"}'.encode()
    fields = {'update': 'journal-1', 'phase': 'cutover', 'count': 2, '\u00e9': '\u00e9'}

    assert operation_evidence_sha256(fields) == hashlib.sha256(canonical).hexdigest()
