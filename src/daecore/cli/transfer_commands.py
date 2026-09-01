"""Command adapters for continuity transfer: ``store import`` and ``store export``.

Both verbs are thin: they resolve arguments, render progress and receipts
through the terminal boundary, collect the two interactive approvals the
protocol requires, and hand everything else to :mod:`daecore.transfer`.
Neither has an unattended form — a fingerprint is confirmed by a person on
each terminal, and ``--json`` changes only how the typed result is rendered.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.common import _load_config
from daecore.transfer import (
    ReceiveRequest,
    TransferOutcome,
    TransferPresentation,
    receive_continuity,
    render_fingerprint,
    send_continuity,
)

_INTERACTIVE_ONLY = (
    'continuity transfer confirms fingerprints with a person on each terminal; '
    'run it in an interactive terminal (there is no unattended form)'
)


def _stream_is_console(stream) -> bool:
    try:
        if not stream.isatty():
            return False
        fd = stream.fileno()
    except Exception:  # noqa: BLE001 - a stream without isatty is non-interactive
        return False
    if os.name != 'nt':
        return True
    # On Windows ``isatty`` is true for every character device, including
    # ``NUL``; only a handle the console subsystem recognizes can prompt.
    import ctypes
    import msvcrt

    mode = ctypes.c_uint32()
    handle = msvcrt.get_osfhandle(fd)
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))


def _interactive_ready(chrome) -> bool:
    return _stream_is_console(sys.stdin) and _stream_is_console(chrome)


def parse_listen(value: str) -> tuple[str, int | None]:
    """Parse ``HOST``, ``HOST:PORT``, ``[IPv6]``, or ``[IPv6]:PORT``."""
    raw = str(value).strip()
    if not raw:
        raise ValueError('the listen address is empty')
    host: str
    port_text: str | None
    if raw.startswith('['):
        close = raw.find(']')
        if close < 0:
            raise ValueError('an IPv6 listen address must be written as [address] or [address]:port')
        host = raw[1:close]
        rest = raw[close + 1:]
        if rest == '':
            port_text = None
        elif rest.startswith(':'):
            port_text = rest[1:]
        else:
            raise ValueError('an IPv6 listen address must be written as [address] or [address]:port')
    elif raw.count(':') > 1:
        raise ValueError('an IPv6 listen address must be written as [address] or [address]:port')
    else:
        host, separator, port_text = raw.partition(':')
        if not separator:
            port_text = None
    if not host or any(ch.isspace() for ch in host):
        raise ValueError('the listen address must name one host or IP address')
    if port_text is None:
        return host, None
    if not port_text.isdigit() or not 1 <= int(port_text) <= 65535:
        raise ValueError('the listen port must be a number between 1 and 65535')
    return host, int(port_text)


def _finish(outcome: TransferOutcome, *, as_json: bool, flow) -> int:
    if as_json:
        data.emit_json(outcome.to_dict())
        return exit_codes.OK if outcome.ok else exit_codes.FAILED
    if outcome.ok:
        if outcome.offered_counts is not None and outcome.counts != outcome.offered_counts:
            term.step(
                'warn', 'destination authority applied',
                detail=(
                    f'{outcome.offered_counts["records"]} record(s) were offered; '
                    f'{(outcome.counts or {}).get("records", 0)} were published and '
                    f'{outcome.erasure_withheld} were withheld by permanent erasure'
                ),
                stream=sys.stderr,
            )
        if outcome.source_families:
            term.step(
                'info', 'historical native memory',
                detail=(
                    f'{", ".join(outcome.source_families)} remain searchable history. '
                    'Native sources on the destination are discovered and connected separately.'
                ),
                stream=sys.stderr,
            )
        if outcome.cleanup_incomplete:
            term.step(
                'warn', 'cleanup incomplete',
                detail='; '.join(outcome.cleanup_incomplete),
                stream=sys.stderr,
            )
            if not outcome.request_consumed:
                term.fix_hint('run the same transfer command again to finish cleanup', stream=sys.stderr)
        flow.finish('complete', detail=outcome.detail)
        return exit_codes.OK
    term.step(
        'fail', (outcome.refusal_code or 'refused').replace('_', ' '),
        detail=outcome.detail, stream=sys.stderr,
    )
    if outcome.recovery_command:
        term.fix_hint(outcome.recovery_command, stream=sys.stderr)
    flow.finish('failed', detail=outcome.detail)
    return exit_codes.FAILED


def _usage(message: str, *, as_json: bool, role: str, receive_file: str) -> int:
    if as_json:
        data.emit_json(
            TransferOutcome(
                ok=False,
                role=role,
                detail=message,
                refusal_code='usage',
                receive_file=receive_file,
            ).to_dict()
        )
    else:
        term.step('fail', 'cannot start', detail=message, stream=sys.stderr)
    return exit_codes.USAGE


def _progress(as_json: bool):
    stream = sys.stderr if as_json else sys.stdout

    def _report(stage: str, detail: str) -> None:
        persistent = stage in {
            'transfer_fingerprint', 'listening', 'received', 'published',
            'indexed', 'verified', 'consumed', 'expired', 'rejected', 'failed',
        }
        status = 'warn' if stage in {'rejected', 'expired', 'failed'} else 'info'
        term.step(status, stage.replace('_', ' '), detail=detail, persistent=persistent, stream=stream)

    return _report


def _fingerprint_lines(label: str, digest: str, stream) -> None:
    term.step('info', label, detail=render_fingerprint(digest), persistent=True, stream=stream)


# ---------------------------------------------------------------------------
# store export RECEIVE_FILE
# ---------------------------------------------------------------------------


def cmd_export(args) -> int:
    from daecore.cli.approval import ApprovalStatus, approve_binary

    config = _load_config(args)
    receive_file = Path(args.receive_file)
    as_json = bool(getattr(args, 'json', False))
    chrome = sys.stderr if as_json else sys.stdout
    if not _interactive_ready(chrome):
        return _usage(_INTERACTIVE_ONLY, as_json=as_json, role='source', receive_file=str(receive_file))

    def _approve(request: ReceiveRequest) -> bool:
        term.step('info', 'destination', detail=str(request.endpoint), persistent=True, stream=chrome)
        term.step(
            'info', 'request expires',
            detail=request.expires_at.isoformat(timespec='seconds'),
            persistent=True, stream=chrome,
        )
        _fingerprint_lines('recipient fingerprint', request.recipient_fingerprint, chrome)
        decision = approve_binary(
            prompt=(
                'Does the destination terminal show exactly this recipient '
                'fingerprint? Sending reads and transmits this installation\'s '
                'complete memory.'
            ),
            assume_yes=False,
            dry_run=False,
            stream=chrome,
        )
        if decision.status is ApprovalStatus.REFUSED:
            term.step('fail', 'cannot confirm', detail=_INTERACTIVE_ONLY, stream=sys.stderr)
        return decision.status is ApprovalStatus.APPROVED

    with term.lifecycle('Send continuity', stream=chrome) as flow:
        flow.stage('resolved', 'Validating the receive request', detail=str(receive_file))
        outcome = send_continuity(
            config,
            receive_file=receive_file,
            approve_recipient=_approve,
            progress=_progress(as_json),
        )
        return _finish(outcome, as_json=as_json, flow=flow)


# ---------------------------------------------------------------------------
# store import RECEIVE_FILE --listen HOST[:PORT]
# ---------------------------------------------------------------------------


def cmd_import(args) -> int:
    from daecore.cli.approval import ApprovalStatus, approve_binary

    config = _load_config(args)
    receive_file = Path(args.receive_file)
    as_json = bool(getattr(args, 'json', False))
    try:
        listen_host, listen_port = parse_listen(args.listen)
    except ValueError as exc:
        return _usage(str(exc), as_json=as_json, role='destination', receive_file=str(receive_file))
    chrome = sys.stderr if as_json else sys.stdout
    if not _interactive_ready(chrome):
        return _usage(_INTERACTIVE_ONLY, as_json=as_json, role='destination', receive_file=str(receive_file))

    def _ready(request: ReceiveRequest, path: Path, resumed: bool) -> None:
        term.step(
            'info', 'receive file' + (' (resumed)' if resumed else ''),
            detail=str(path), persistent=True, stream=chrome,
        )
        term.step('info', 'listening on', detail=str(request.endpoint), persistent=True, stream=chrome)
        term.step(
            'info', 'expires',
            detail=request.expires_at.isoformat(timespec='seconds'),
            persistent=True, stream=chrome,
        )
        _fingerprint_lines('recipient fingerprint', request.recipient_fingerprint, chrome)
        term.step(
            'info', 'next',
            detail=f'copy the receive file to the source and run `daecore store export {path.name}` there',
            persistent=True, stream=chrome,
        )

    def _approve(presentation: TransferPresentation) -> bool:
        counts = presentation.counts
        term.step(
            'info', 'offered',
            detail=(
                f'{counts["records"]} record(s) ({counts["owned_records"]} owned, '
                f'{counts["imported_records"]} imported), {counts["events"]} event(s), '
                f'{counts["edges"]} edge(s), {counts["source_families"]} source '
                f'famil{"y" if counts["source_families"] == 1 else "ies"}, '
                f'{presentation.total_bytes} byte(s) in {presentation.chunk_count} chunk(s)'
            ),
            persistent=True, stream=chrome,
        )
        _fingerprint_lines('transfer fingerprint', presentation.transfer_fingerprint, chrome)
        decision = approve_binary(
            prompt=(
                'Does the source terminal show exactly this transfer fingerprint? '
                'Accepting publishes this memory into this empty installation.'
            ),
            assume_yes=False,
            dry_run=False,
            stream=chrome,
        )
        if decision.status is ApprovalStatus.REFUSED:
            term.step('fail', 'cannot confirm', detail=_INTERACTIVE_ONLY, stream=sys.stderr)
        return decision.status is ApprovalStatus.APPROVED

    with term.lifecycle('Receive continuity', stream=chrome) as flow:
        flow.stage('resolved', 'Checking this installation is empty', detail=str(receive_file))
        outcome = receive_continuity(
            config,
            receive_file=receive_file,
            listen_host=listen_host,
            listen_port=listen_port,
            approve_transfer=_approve,
            on_request_ready=_ready,
            progress=_progress(as_json),
        )
        return _finish(outcome, as_json=as_json, flow=flow)


__all__ = ['cmd_export', 'cmd_import', 'parse_listen']
