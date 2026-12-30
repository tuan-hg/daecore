"""The uninstall record as every process reads it: its file, its format and what it says about a start.

The daemon and setup write the record. This module only checks what was read, with nothing but the standard
library, so that the startup helper and Daecore cannot disagree about a record.
"""
from __future__ import annotations

from pathlib import Path

from daecore.relay_support import protocol

UNINSTALL_RECOVERY_KIND = "daecore.lifecycle.uninstall-recovery"
UNINSTALL_JOURNAL_NAME = "uninstall-transaction.json"
UNINSTALL_JOURNAL_SCHEMA_VERSION = 2
UNINSTALL_RECOVERABLE_PHASES = frozenset({
    "committed", "applying", "verifying", "recovery_failed",
})
UNINSTALL_JOURNAL_PHASES = frozenset({
    "prepared", "complete", *UNINSTALL_RECOVERABLE_PHASES,
})
UNINSTALL_INTENT_KEYS = frozenset({
    "purge", "system_home", "store_targets", "home_id",
    "key_deletion", "bundle_proof", "manifest", "host_items",
})


def uninstall_recovery_refusal(
    *,
    status: str,
    spawn_allowed: bool,
    reason: str,
    transaction_id=None,
    disposition=None,
    applied: bool = False,
) -> dict:
    """The structured uninstall-journal verdict. Waiting cures none: a person finishes or repairs it."""
    return {
        'kind': UNINSTALL_RECOVERY_KIND,
        'status': status,
        'spawn_allowed': spawn_allowed,
        'retryable': False,
        'reason': reason,
        'transaction_id': transaction_id,
        'disposition': disposition,
        'applied': applied,
    }


def uninstall_start_refusal(payload) -> dict | None:
    """What a record that could be parsed says about starting Daecore, or None when it stops no start."""
    reason = validate_uninstall_journal(payload)
    if reason is not None:
        return uninstall_recovery_refusal(status='failed', spawn_allowed=False, reason=reason)
    phase, disposition = payload['phase'], payload['disposition']
    if phase == 'prepared' or disposition == 'rolled_back':
        return None  # Nothing was removed.
    unfinished = phase in UNINSTALL_RECOVERABLE_PHASES
    return uninstall_recovery_refusal(
        status='pending' if unfinished else 'uninstalled',
        spawn_allowed=False,
        reason=('an uninstall is running or stopped before it finished' if unfinished
                else 'Daecore is uninstalled; run daecore setup before startup'),
        transaction_id=payload['transaction_id'],
        disposition=disposition,
    )


def validate_uninstall_journal(payload) -> str | None:
    """Validate one uninstall journal's structure and intent shape: the first problem, or None."""
    if not isinstance(payload, dict):
        return 'uninstall journal root is not an object'
    if payload.get('schema_version') != UNINSTALL_JOURNAL_SCHEMA_VERSION:
        return 'unsupported uninstall journal schema'
    intent = payload.get('intent')
    if not isinstance(intent, dict):
        return 'uninstall journal intent is missing'
    return (_unproven_intent(payload.get('plan_hash'), intent)
            or _invalid_progress(payload)
            or _invalid_intent(intent)
            or _inconsistent_end(payload, intent['purge']))


def _unproven_intent(plan_hash, intent: dict) -> str | None:
    try:
        matches = isinstance(plan_hash, str) and plan_hash == protocol.canonical_sha256(intent)
    except UnicodeEncodeError:
        # An escaped lone surrogate has no UTF-8 form, so no plan hash can match.
        matches = False
    return None if matches else 'uninstall journal plan hash mismatch'


def _is_name(value) -> bool:
    return isinstance(value, str) and bool(value)


def _is_optional_text(value) -> bool:
    return value is None or isinstance(value, str)


def _invalid_progress(payload: dict) -> str | None:
    """The first field about how far the uninstall came that is not what every reader expects."""
    steps = payload.get('completed_steps')
    checks = (
        (_is_name(payload.get('transaction_id')), 'uninstall transaction id is invalid'),
        (isinstance(payload.get('phase'), str) and payload['phase'] in UNINSTALL_JOURNAL_PHASES,
         'uninstall transaction phase is invalid'),
        (all(isinstance(payload.get(field), str) for field in ('created_at', 'updated_at')),
         'uninstall transaction timestamps are invalid'),
        (isinstance(steps, list) and all(map(_is_name, steps)), 'uninstall completed-step ledger is invalid'),
        (_is_optional_text(payload.get('disposition')), 'uninstall disposition is invalid'),
        (_is_optional_text(payload.get('last_error')), 'uninstall recovery error is invalid'),
    )
    return next((problem for sound, problem in checks if not sound), None)


def _invalid_intent(intent: dict) -> str | None:
    """The first part of what was approved that is not what every reader expects."""
    purge = intent.get('purge')
    if not isinstance(purge, bool):
        return 'uninstall journal purge intent is invalid'
    if set(intent) != UNINSTALL_INTENT_KEYS:
        return 'uninstall journal intent fields do not match the supported schema'
    stores = intent['store_targets']
    if not isinstance(stores, list):
        return 'uninstall journal store targets are invalid'
    if not all(map(_is_store_target, stores)):
        return 'uninstall journal store target is invalid'
    if stores and not purge:
        return 'non-purge uninstall journal contains destructive store targets'
    if not isinstance(intent['system_home'], str) or not Path(intent['system_home']).is_absolute():
        return 'uninstall journal system home is invalid'
    return (_invalid_purge if purge else _invalid_retention)(intent)


def _is_store_target(target) -> bool:
    return (isinstance(target, dict) and _is_name(target.get('logical_path')) and _is_name(target.get('physical_path'))
            and target.get('terminal_state') == 'absent' and Path(target['physical_path']).is_absolute())


def _invalid_purge(intent: dict) -> str | None:
    if not isinstance(intent['key_deletion'], dict):
        return 'purge journal lacks its frozen key-deletion plan'
    return None if intent['bundle_proof'] is None else 'purge journal carries a memory-preservation proof'


def _invalid_retention(intent: dict) -> str | None:
    if intent['key_deletion'] is not None:
        return 'non-purge journal contains a key-deletion plan'
    return None if isinstance(intent['bundle_proof'], dict) else 'uninstall journal lacks its bundle-adoption proof'


def _inconsistent_end(payload: dict, purge: bool) -> str | None:
    """Whether the phase and how it ended contradict each other."""
    phase, disposition = payload['phase'], payload.get('disposition')
    if phase == 'prepared':
        sound = disposition == 'staged' and not payload['completed_steps']
        return None if sound else 'prepared uninstall journal disposition is invalid'
    if phase in UNINSTALL_RECOVERABLE_PHASES:
        return None if disposition == 'recovery_required' else 'recoverable uninstall journal disposition is invalid'
    sound = disposition in {'rolled_back', 'purged' if purge else 'uninstalled'}
    return None if sound else 'completed uninstall journal disposition is inconsistent with intent'
