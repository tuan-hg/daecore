"""Command adapters for continuity transfer: ``memory receive`` and ``memory send``.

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

from daecore import exit_codes, term
from daecore.cli import data
from daecore.config import load_config
from daecore.transfer.contracts import ReceiveRequest, TransferOutcome, render_fingerprint
from daecore.transfer.receiver import TransferPresentation, receive_continuity
from daecore.transfer.sender import send_continuity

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
        if outcome.erasure_withheld:
            offered_records = (outcome.offered_counts or {}).get('records', 0)
            published_records = (outcome.counts or {}).get('records', 0)
            term.step(
                'warn', 'Destination authority applied',
                detail=(
                    f'{offered_records} memor{"y" if offered_records == 1 else "ies"} '
                    f'{"was" if offered_records == 1 else "were"} offered; '
                    f'{published_records} '
                    f'{"was" if published_records == 1 else "were"} published and '
                    f'{outcome.erasure_withheld} '
                    f'{"was" if outcome.erasure_withheld == 1 else "were"} withheld by '
                    'permanent erasure'
                ),
                stream=sys.stderr,
            )
        offered = outcome.offered_counts or {}
        converted = max(
            0,
            int(offered.get('converted_native_records') or 0)
            - int(offered.get('combined_native_duplicates') or 0),
        )
        if converted and outcome.role == 'destination':
            term.step(
                'info', 'Native memory converted',
                detail=(
                    f'{converted} memor{"y" if converted == 1 else "ies"} from the old '
                    "device's Claude, Codex, and other native sources are now ordinary "
                    'owned memory here and can be annotated, corrected, and forgotten. '
                    "This machine's own native sources are connected separately. "
                    'Documents and other source files were not moved: reattach and '
                    'add the workspaces you want on this machine.'
                ),
                stream=sys.stderr,
            )
        if outcome.withheld_native_records:
            withheld = outcome.withheld_native_records
            term.step(
                'info', 'Forgotten memory withheld',
                detail=(
                    f'{withheld} native record{"" if withheld == 1 else "s"} stayed on '
                    'this device because it permanently forgot that memory; a transfer '
                    'never re-owns forgotten text'
                ),
                stream=sys.stderr,
            )
        if outcome.cleanup_incomplete:
            term.step(
                'warn', 'Cleanup incomplete',
                detail='; '.join(outcome.cleanup_incomplete),
                stream=sys.stderr,
            )
            if not outcome.request_consumed:
                term.fix_hint('run the same transfer command again to finish cleanup', stream=sys.stderr)
        count = (outcome.counts or {}).get('records')
        action = 'sent' if outcome.role == 'source' else 'received'
        flow.finish('complete', title=f'Memories {action}',
                    detail=f'{count:,} memory record{"" if count == 1 else "s"}' if count is not None else outcome.detail)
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
        term.step('fail', 'Cannot start', detail=message, stream=sys.stderr)
    return exit_codes.USAGE


def _progress(as_json: bool):
    stream = sys.stderr if as_json else sys.stdout

    def _report(stage: str, detail: str) -> None:
        if stage == 'transfer_fingerprint':
            # The destination's operator compares this with their own screen.
            _fingerprint_lines('Transfer fingerprint', detail, stream)
            return
        persistent = stage in {
            'listening', 'received', 'published',
            'indexed', 'verified', 'consumed', 'expired', 'rejected', 'failed',
        }
        status = 'warn' if stage in {'rejected', 'expired', 'failed'} else 'info'
        term.step(status, stage.replace('_', ' '), detail=detail, persistent=persistent, stream=stream)

    return _report


def _fingerprint_lines(label: str, digest: str, stream) -> None:
    term.step('info', label, detail=render_fingerprint(digest), persistent=True, stream=stream)


# ---------------------------------------------------------------------------
# memory send RECEIVE_FILE
# ---------------------------------------------------------------------------


def _time_shown(as_json: bool):
    """How this transfer writes times: exactly under --json, its prompts included, and as
    people read dates on a screen."""
    from daecore.time_utils import calendar

    return calendar().show if as_json else term.format_when


def cmd_send(args) -> int:
    from daecore.approval import ApprovalStatus, approve_binary

    config = load_config()
    receive_file = Path(args.receive_file)
    as_json = bool(getattr(args, 'json', False))
    show_time = _time_shown(as_json)
    chrome = sys.stderr if as_json else sys.stdout
    if not _interactive_ready(chrome):
        return _usage(_INTERACTIVE_ONLY, as_json=as_json, role='source', receive_file=str(receive_file))

    def _approve(request: ReceiveRequest) -> bool:
        _show_send_request(request, show_time=show_time, chrome=chrome)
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
            term.step('fail', 'Cannot confirm', detail=_INTERACTIVE_ONLY, stream=sys.stderr)
        return decision.status is ApprovalStatus.APPROVED

    with term.lifecycle(f'Sending to the device invited by {receive_file.name}', stream=chrome) as flow:
        flow.stage('resolved', 'Validating the receive request', detail=str(receive_file))
        outcome = send_continuity(
            config,
            receive_file=receive_file,
            approve_recipient=_approve,
            progress=_progress(as_json),
        )
        return _finish(outcome, as_json=as_json, flow=flow)


def _show_send_request(request: ReceiveRequest, *, show_time, chrome) -> None:
    """Show the destination a send would go to, before it is approved."""
    term.step('info', 'Destination', detail=str(request.endpoint), persistent=True, stream=chrome)
    term.step(
        'info', 'Request expires',
        detail=show_time(request.expires_at),
        persistent=True, stream=chrome,
    )
    term.step(
        'info', 'What moves',
        detail=(
            "Memory Daecore already owns keeps its identity and history. The old "
            "device's Claude, Codex, and other native memory becomes ordinary "
            'owned memory on the new machine, where it can be corrected and '
            'permanently forgotten; it is no longer tied to a source. Documents '
            'and other corpus files are not moved. Completed forget decisions '
            'also move, so old copies cannot restore erased memories.'
        ),
        persistent=True, stream=chrome,
    )
    _fingerprint_lines('Recipient fingerprint', request.recipient_fingerprint, chrome)


# ---------------------------------------------------------------------------
# memory receive RECEIVE_FILE --listen HOST[:PORT]
# ---------------------------------------------------------------------------


def cmd_receive(args) -> int:
    from daecore.approval import ApprovalStatus, approve_binary
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    config = load_config()
    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    receive_file = Path(args.receive_file)
    as_json = bool(getattr(args, 'json', False))
    show_time = _time_shown(as_json)
    try:
        listen_host, listen_port = parse_listen(args.listen)
    except ValueError as exc:
        return _usage(str(exc), as_json=as_json, role='destination', receive_file=str(receive_file))
    chrome = sys.stderr if as_json else sys.stdout
    if not _interactive_ready(chrome):
        return _usage(_INTERACTIVE_ONLY, as_json=as_json, role='destination', receive_file=str(receive_file))

    def _ready(request: ReceiveRequest, path: Path, resumed: bool) -> None:
        _show_receive_ready(request, path, resumed, show_time=show_time, chrome=chrome)

    def _approve(presentation: TransferPresentation) -> bool:
        _show_offer(presentation, chrome=chrome)
        decision = approve_binary(
            prompt=(
                'Does the source terminal show exactly this transfer fingerprint? '
                'Accepting publishes this memory into this empty installation and '
                "makes the old device's native memory owned memory here."
            ),
            assume_yes=False,
            dry_run=False,
            stream=chrome,
        )
        if decision.status is ApprovalStatus.REFUSED:
            term.step('fail', 'Cannot confirm', detail=_INTERACTIVE_ONLY, stream=sys.stderr)
        return decision.status is ApprovalStatus.APPROVED

    address = f'[{listen_host}]' if ':' in listen_host else listen_host
    with term.lifecycle(f'Receiving on {address}:{listen_port}', stream=chrome) as flow:
        flow.stage('resolved', 'Checking this installation is empty', detail=str(receive_file))
        outcome = receive_continuity(
            config,
            receive_file=receive_file,
            listen_host=listen_host,
            listen_port=listen_port,
            approve_transfer=_approve,
            on_request_ready=_ready,
            progress=_progress(as_json),
            show_time=show_time,
        )
        return _finish(outcome, as_json=as_json, flow=flow)


def _show_receive_ready(request: ReceiveRequest, path: Path, resumed: bool, *, show_time, chrome) -> None:
    """Show where this device listens, and what to run on the source."""
    term.step(
        'info', 'Receive file' + (' (resumed)' if resumed else ''),
        detail=str(path), persistent=True, stream=chrome,
    )
    term.step('info', 'Listening on', detail=str(request.endpoint), persistent=True, stream=chrome)
    term.step(
        'info', 'Expires',
        detail=show_time(request.expires_at),
        persistent=True, stream=chrome,
    )
    _fingerprint_lines('Recipient fingerprint', request.recipient_fingerprint, chrome)
    term.step(
        'info', 'Next',
        detail=f'copy the receive file to the source and run `daecore memory send {path.name}` there',
        persistent=True, stream=chrome,
    )


def _show_offer(presentation: TransferPresentation, *, chrome) -> None:
    """Show what the source offers, before it is accepted."""
    counts = presentation.counts
    converted = counts['records'] - counts['preserved_records']
    term.step(
        'info', 'Offered',
        detail=(
            f'{term.count(counts["records"], "memory", "memories")} '
            f'({counts["preserved_records"]} the source already owned, keeping '
            f'identity and history; {converted} newly converted from '
            f'{term.count(counts["converted_native_records"], "native record")}; '
            f'{term.count(counts["combined_native_duplicates"], "duplicate native record")} '
            'folded onto another converted record or memory the source already '
            'owned, adding only bounded provenance, notes, and wordings), '
            f'{term.count(counts["events"], "event")}, '
            f'{term.format_bytes(presentation.total_bytes)} in '
            f'{term.count(presentation.chunk_count, "chunk")}'
        ),
        persistent=True, stream=chrome,
    )
    term.step(
        'info', 'What arrives',
        detail=(
            "The old device's Claude, Codex, and other native memory becomes "
            'ordinary owned memory here: annotatable, correctable, and permanently '
            'forgettable, and no longer tied to any source. Documents and other '
            'corpus files are not moved; add their workspaces separately. '
            "This machine's own native sources stay independent."
        ),
        persistent=True, stream=chrome,
    )
    if counts['exclusion_markers']:
        term.step(
            'info', 'Forget decisions',
            detail=('Completed forget decisions also arrive. Old copies stay excluded; deliberate new saves '
                    'remain allowed. Once accepted, these decisions remain even if the transfer needs recovery.'),
            persistent=True, stream=chrome,
        )
    _fingerprint_lines('Transfer fingerprint', presentation.transfer_fingerprint, chrome)


__all__ = ['cmd_send', 'cmd_receive', 'parse_listen']
