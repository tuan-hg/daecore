"""Archon CLI verbs.

Operator-only verbs:
 - ``daecore archon log`` — browse the cross-project Archon
 decision log.
 - ``daecore archon breach`` — show the current breach state.
 - ``daecore archon acknowledge`` — clear an active breach (TTY +
 confirmation sentence + ``--acknowledge-breach --reason "."``
 flag pair).
"""
from __future__ import annotations

import json
import logging
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from daecore import term
from daecore.cli import data, exit_codes

logger = logging.getLogger(__name__)

BREACH_ACKNOWLEDGE_SENTENCE = (
    'ACKNOWLEDGE potential tampering and unlock recall from a possibly '
    'mutated chain'
)
"""Locked sentence the operator must type verbatim to clear a breach.

Distinct from any default English autocomplete; matches the
portable-import hardening pattern (TTY + sentence + flag pair) used
elsewhere for high-blast-radius operator actions.
"""


def _resolve_home(args) -> Path:
    if getattr(args, 'home', None):
        return Path(args.home).expanduser()
    from daecore.paths import home as _home
    return _home()


def _resolve_master_key(home: Path):
    from daecore.security import sqlcipher_keystore as _keystore
    from daecore.security.keys import encrypted_artifacts_present

    existing_store = encrypted_artifacts_present(home)
    verdict = _keystore.resolve_key(
        encryption_required=True,
        create=False,
        existing_store=existing_store,
    )
    if verdict.key is None:
        from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
        raise KeystoreUnavailableError(
            f'archon CLI refused: keystore returned no key '
            f'(backend={verdict.backend.value}, warning={verdict.warning!r})'
        )
    return verdict.key


def _emit(args, payload: dict[str, Any]) -> None:
    fmt = getattr(args, 'format', None) or 'markdown'
    if fmt == 'json':
        data.emit(json.dumps(payload, indent=2, sort_keys=True, default=str))
    else:
        data.emit(_render_markdown(payload))


def _emit_error(args, message: str) -> None:
    fmt = getattr(args, 'format', None) or 'markdown'
    if fmt == 'json':
        data.emit_json({'ok': False, 'error': message})
    else:
        term.step(
            'fail', 'archon command refused', detail=message, stream=sys.stderr,
        )
        term.fix_hint('daecore archon --help', stream=sys.stderr)


def _human_title(payload: dict[str, Any]) -> str:
    if 'active' in payload:
        return 'Breach status'
    if 'acknowledged_at' in payload:
        return 'Breach acknowledgement'
    return 'Archon decision log'


def _human_value(value: Any) -> str:
    if value is None:
        return 'not set'
    if value is True:
        return 'yes'
    if value is False:
        return 'no'
    if value == [] or value == {}:
        return 'none'
    if isinstance(value, list | dict):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def _render_markdown(payload: dict[str, Any]) -> str:
    status = 'healthy' if payload.get('ok') else 'attention required'
    lines = [f'# {_human_title(payload)}', '', f'- status: {status}']
    for k, v in payload.items():
        if k == 'ok':
            continue
        label = k.replace('_', ' ')
        lines.append(f'- {label}: {_human_value(v)}')
    return '\n'.join(lines)


# ----------------------------------------------------------------------
# archon archon-log
# ----------------------------------------------------------------------


def cmd_archon_log(args) -> int:
    """Browse the cross-project Archon decision log."""
    home = _resolve_home(args)
    if not (home / 'meta.enc').exists():
        _emit(args, {'ok': True, 'rows': [], 'detail': 'meta.enc absent'})
        return exit_codes.OK
    try:
        master = _resolve_master_key(home)
    except Exception as exc:
        _emit_error(args, str(exc))
        return exit_codes.USAGE
    from daecore.storage.meta_store import open_meta_store
    meta = open_meta_store(home, master)
    try:
        rows = meta.read_archon_global(
            kind=getattr(args, 'kind', None),
            since=getattr(args, 'since', None),
            limit=getattr(args, 'limit', None),
        )
        _emit(args, {'ok': True, 'row_count': len(rows), 'rows': rows})
        return exit_codes.OK
    finally:
        meta.close()


# ----------------------------------------------------------------------
# breach status / breach acknowledge
# ----------------------------------------------------------------------


def cmd_breach_status(args) -> int:
    """Show the current breach state from the sentinel file."""
    from daecore.archon.breach import BreachWatcher
    home = _resolve_home(args)
    watcher = BreachWatcher(home)
    state = watcher.current_state()
    _emit(args, {'ok': not state.active, **state.to_payload()})
    return exit_codes.OK if not state.active else exit_codes.FAILED


def cmd_breach_acknowledge(args) -> int:
    """Clear an active breach. Gated by TTY + sentence + flag pair.

    Three gates per the high-blast-radius operator-action discipline
    (matches the portable-import hardening pattern):
    1. ``--acknowledge-breach --reason "."`` flag pair MUST be present;
    2. ``--reason`` MUST be non-empty;
    3. Either stdin is a TTY and the operator types the confirmation
    sentence interactively, OR ``--non-interactive`` is passed AND
    ``--confirm-sentence`` matches the locked sentence verbatim.

    The locked sentence is :data:`BREACH_ACKNOWLEDGE_SENTENCE`.
    """
    if not getattr(args, 'acknowledge_breach', False):
        _emit_error(args, '--acknowledge-breach is required (defense against accidental invocation)')
        return exit_codes.USAGE
    reason = getattr(args, 'reason', None) or ''
    if not reason.strip():
        _emit_error(args, '--reason "." is required (non-empty)')
        return exit_codes.USAGE
    fmt = getattr(args, 'format', None) or 'markdown'
    machine_output = fmt == 'json'
    # Gate 3: TTY confirmation sentence. Machine output is prompt-free: JSON
    # callers must use the explicit unattended confirmation pair.
    is_tty = sys.stdin.isatty() if hasattr(sys.stdin, 'isatty') else False
    non_interactive = getattr(args, 'non_interactive', False)
    confirm_sentence = getattr(args, 'confirm_sentence', None) or ''
    if machine_output and not non_interactive:
        _emit_error(
            args,
            'JSON acknowledgement requires --non-interactive and the exact '
            '--confirm-sentence; interactive prompts are disabled for machine output',
        )
        return exit_codes.USAGE
    if non_interactive:
        if confirm_sentence.strip() != BREACH_ACKNOWLEDGE_SENTENCE:
            _emit_error(
                args,
                f'--non-interactive requires --confirm-sentence matching exactly:\n'
                f' {BREACH_ACKNOWLEDGE_SENTENCE!r}',
            )
            return exit_codes.USAGE
    elif not is_tty:
        _emit_error(
            args,
            'stdin is not a TTY; pass --non-interactive + --confirm-sentence '
            'to acknowledge breach from a script',
        )
        return exit_codes.USAGE

    # Resolve every durable prerequisite before interactive approval. The
    # acknowledgement MUST
    # write a durable decision + chain_anchor_reset BEFORE the sentinel
    # is removed; that requires the master key + meta store. Refuse
    # acknowledgement when meta.enc is absent so a tamper incident
    # cannot be unlocked and disappear from the audit trail.
    from daecore.archon.breach import BreachWatcher
    from daecore.archon.decisions import DecisionLog
    lifecycle = (
        term.lifecycle('Breach acknowledgment', stream=sys.stdout)
        if not machine_output
        else nullcontext(None)
    )
    with lifecycle as flow:
        if flow is not None:
            flow.stage('resolved', 'Resolving acknowledgement', detail='breach sentinel + reason')
        home = _resolve_home(args)
        if not (home / 'meta.enc').exists():
            message = (
                f'meta.enc not found under {home}; refusing to acknowledge '
                f'breach without a durable audit trail. Run `daecore install` '
                f'or initialize the daemon meta-store first.'
            )
            _emit_error(args, message)
            if flow is not None:
                flow.finish('failed', detail='durable audit store is unavailable')
            return exit_codes.USAGE
        watcher = BreachWatcher(home)
        if flow is not None:
            flow.stage('preflight', 'Verifying durable audit access', detail=str(home))
        try:
            master = _resolve_master_key(home)
        except Exception as exc:
            _emit_error(args, str(exc))
            if flow is not None:
                flow.finish(
                    'failed',
                    detail='durable key access unavailable; breach remains locked',
                )
            return exit_codes.USAGE
        if flow is not None:
            flow.stage(
                'approval',
                'Acknowledge potential tampering',
                detail=(
                    'explicit unattended sentence'
                    if non_interactive
                    else 'typed confirmation required'
                ),
            )
        if not non_interactive:
            confirmed = term.typed_confirm(
                'Confirm breach acknowledgement.',
                BREACH_ACKNOWLEDGE_SENTENCE,
                stream=sys.stderr,
                input_fn=sys.stdin.readline,
            )
            if not confirmed:
                _emit_error(
                    args,
                    'confirmation sentence did not match; breach NOT acknowledged',
                )
                if flow is not None:
                    flow.finish('interrupted', detail='breach remains locked')
                return exit_codes.USAGE
        if flow is not None:
            flow.approval_granted(
                detail=(
                    'unattended confirmation sentence recorded'
                    if non_interactive
                    else 'typed confirmation matched'
                ),
            )
            flow.stage('apply', 'Writing audit and clearing sentinel', detail='ordered durable commit')
        from daecore.storage.meta_store import open_meta_store
        meta_store = open_meta_store(home, master)
        decision_log = DecisionLog(meta_store)
        try:
            new_state = watcher.acknowledge(
                reason=reason,
                meta_store=meta_store,
                decision_log=decision_log,
            )
        finally:
            meta_store.close()
        if flow is not None:
            flow.stage('verify', 'Verifying acknowledgement receipt', detail='durable audit recorded')
        payload = {
            'ok': True,
            'acknowledged_at': new_state.acknowledged_at,
            'acknowledged_reason': new_state.acknowledged_reason,
        }
        if flow is None:
            _emit(args, payload)
        else:
            term.step(
                'ok', 'breach acknowledgement recorded',
                detail=(
                    f"at {new_state.acknowledged_at}; "
                    f"reason={new_state.acknowledged_reason}"
                ),
                stream=sys.stdout,
            )
            flow.finish('complete', detail='breach acknowledged with durable evidence')
        return exit_codes.OK


__all__ = [
    'BREACH_ACKNOWLEDGE_SENTENCE',
    'cmd_archon_log',
    'cmd_breach_acknowledge',
    'cmd_breach_status',
]
