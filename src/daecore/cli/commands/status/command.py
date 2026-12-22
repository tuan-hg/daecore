"""Run ``daecore status``: one reading, its JSON, or a live view."""
from __future__ import annotations

import io
import sys
from contextlib import closing, nullcontext

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.commands.status.inventory import incomplete
from daecore.cli.commands.status.screen import render_status
from daecore.status.snapshot import STATUS_SCHEMA_VERSION, STATUS_TIMES, build_status_snapshot


def _payload(snapshot, *, verbose=False):
    """The JSON result; the per-file list of retained files only with -v."""
    from daecore.resources.artifacts import artifact_counts

    complete = not incomplete(snapshot)
    payload = {**snapshot.as_dict(), 'schema_version': STATUS_SCHEMA_VERSION, 'ok': complete,
               **({'error': 'some installation totals are unavailable'} if not complete else {})}
    resources = payload['resources']
    if not verbose and 'artifacts' in resources:
        payload['resources'] = {**resources, 'artifacts': artifact_counts(resources['artifacts'])}
    return payload


def _shown(payload):
    """The payload as ``--json`` emits it: a copy with its times local, so ages and watch comparisons
    keep reading the canonical values."""
    from daecore.time_utils import calendar, shown_times

    return shown_times(payload, STATUS_TIMES, calendar())


def cmd_status(args):
    if getattr(args, 'watch', False):
        return _watch(args)
    as_json = bool(getattr(args, 'json', False))
    verbose = bool(getattr(args, 'verbose', False))
    with nullcontext() if as_json else term.waiting('Reading status'):
        ok, snapshot = machine.guard_json_call(
            lambda: build_status_snapshot(recent_returns=verbose),
            enabled=as_json, schema_version=STATUS_SCHEMA_VERSION,
        )
    if not ok or snapshot is None:
        return exit_codes.FAILED
    if as_json:
        machine.emit_document(_shown(_payload(snapshot, verbose=verbose)))
    else:
        render_status(snapshot, verbose=verbose)
    return exit_codes.PARTIAL if incomplete(snapshot) else exit_codes.OK


class _ScreenBuffer(io.StringIO):
    """Static renderers see the destination's actual width and glyph support."""
    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    @property
    def encoding(self):
        return self.stream.encoding

    def isatty(self):
        return self.stream.isatty()

    def fileno(self):
        return self.stream.fileno()


def _reading(snapshot, *, verbose):
    """One reading as JSON; a failed one says why and when."""
    if not isinstance(snapshot, Exception):
        return _payload(snapshot, verbose=verbose)
    from daecore.time_utils import utc_now

    return {'schema_version': STATUS_SCHEMA_VERSION, 'ok': False, 'error': str(snapshot),
            'observed_at': utc_now().isoformat()}


def _draw_reading(snapshot, observed_at, *, verbose, stream):
    term.step('info', observed_at, detail='Ctrl-C stops only this view', stream=stream)
    if isinstance(snapshot, Exception):
        term.step('warn', 'Status unavailable', detail=str(snapshot), stream=stream)
    else:
        render_status(snapshot, verbose=verbose, stream=stream)


def _watch(args):
    from daecore.status.watch import comparison_value, observations

    json_mode = bool(getattr(args, 'json', False))
    verbose = bool(getattr(args, 'verbose', False))
    terminal = not json_mode and sys.stdout.isatty()
    previous = None
    feed = observations(recent_returns=verbose)
    try:
        with closing(feed), term.screen(sys.stdout) if terminal else nullcontext() as redraw:
            for snapshot in feed:
                payload = _reading(snapshot, verbose=verbose)
                compared = comparison_value(payload)
                changed = compared != previous
                if not terminal and not changed:
                    continue
                previous = compared
                shown = _shown(payload)
                if json_mode:
                    machine.emit_document(shown, ndjson=True)
                    continue
                stream = _ScreenBuffer(sys.stdout) if terminal else sys.stdout
                _draw_reading(snapshot, shown['observed_at'], verbose=verbose, stream=stream)
                if terminal:
                    redraw(stream.getvalue(), changed=changed)
    except KeyboardInterrupt:
        return exit_codes.INTERRUPTED
    return exit_codes.OK
