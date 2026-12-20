"""Bind a recoverable local result to the exact verified publication."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from daecore.digests import is_sha256
from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.relay_support.protocol import is_lower_hex
from daecore.transfer.contracts import TransferRefusal, canonical_json
from daecore.transfer.receipt import result_identity_sha256

if TYPE_CHECKING:
    from daecore.memory.store import ImportHistory

IMPORT_RESULT_SCHEMA_VERSION = 1


def save_result(history: ImportHistory, state, result, approval):
    from daecore.testing.crashpoints import crashpoint

    operation, journal = state.publication_binding()
    result_identity_sha256(result, state.manifest, state.manifest_digest)
    payload = canonical_json({
        'version': IMPORT_RESULT_SCHEMA_VERSION,
        'operation': operation,
        'journal': journal,
        'approval': approval,
        'offered': state.manifest.counts['records'],
        'result': result,
    })
    history.record(state.manifest.export_id, state.manifest_digest, payload)
    crashpoint('import-protected-pre-seal')


def _validate(document, state):
    fields = {'version', 'operation', 'journal', 'approval', 'offered', 'result'}
    if not isinstance(document, dict) or document.keys() != fields:
        raise ValueError('invalid protected import record')
    if type(document['version']) is not int or document['version'] != IMPORT_RESULT_SCHEMA_VERSION:
        raise ValueError('unsupported protected import record')
    if not all(is_lower_hex(document[name], 32) for name in ('operation', 'journal')):
        raise ValueError('invalid publication reference')
    if not is_sha256(document['approval']):
        raise ValueError('invalid import approval')
    if type(document['offered']) is not int or document['offered'] != state.manifest.counts['records']:
        raise ValueError('incorrect manifest count')
    result_identity_sha256(document['result'], state.manifest, state.manifest_digest)
    return document


def load_result(history: ImportHistory, state):
    try:
        raw = history.read(state.manifest.export_id, state.manifest_digest)
        if raw is None:
            return None
        return _validate(json.loads(raw), state)
    except (ValueError, TypeError, RecursionError, MemoryStoreIntegrityError, TransferRefusal) as exc:
        raise TransferRefusal('import_proof_invalid', 'Daecore cannot verify the protected result for this export. '
                              'Keep the file and code. Report import_proof_invalid with the export ID '
                              f'{state.manifest.export_id}.') from exc
