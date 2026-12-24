"""Human evidence and approval fields display controls as inert text."""
import io
import json
import re

import pytest

from daecore import term
from daecore.cli import data
from daecore.term._prompt import choose, typed_confirm

PAYLOAD = 'evidence\x1b[2J\x1b[8mhidden\x1b]52;c;YQ==\x07\rforged\u202e label'


@pytest.mark.parametrize('surface', ['block', 'paragraph', 'header', 'section', 'step', 'report', 'panel', 'summary', 'emit', 'confirm', 'choice', 'typed'])
def test_terminal_controls_never_reach_the_human_stream(surface, monkeypatch):
    monkeypatch.setenv('NO_COLOR', '1')
    output = io.StringIO()
    if surface in {'block', 'paragraph', 'header', 'section', 'summary'}:
        getattr(term, surface)(PAYLOAD, stream=output)
    elif surface == 'step':
        term.step('info', PAYLOAD, detail=PAYLOAD, stream=output)
    elif surface == 'report':
        term.report([('info', PAYLOAD, PAYLOAD)], stream=output)
    elif surface == 'panel':
        term.panel(PAYLOAD, [(PAYLOAD, PAYLOAD)], stream=output)
    elif surface == 'emit':
        data.emit(PAYLOAD, stream=output)
    elif surface == 'confirm':
        assert not term.confirm(PAYLOAD, stream=output, input_fn=lambda: 'n')
    elif surface == 'choice':
        assert choose(PAYLOAD, [(PAYLOAD, PAYLOAD)], stream=output, input_fn=lambda: '1') == PAYLOAD
    else:
        assert typed_confirm(PAYLOAD, 'confirm', stream=output, input_fn=lambda: 'confirm')
    rendered = output.getvalue()
    assert all(character not in rendered for character in ('\x1b', '\x07', '\r', '\u202e'))
    assert 'evidence' in rendered and 'hidden' in rendered and 'forged' in rendered
    assert r'\x1b[2J' in rendered


def test_json_preserves_the_underlying_evidence_while_escaping_its_transport():
    output = io.StringIO()
    data.emit_json({'content': PAYLOAD}, stream=output)
    assert json.loads(output.getvalue()) == {'content': PAYLOAD}
    assert '\x1b' not in output.getvalue()


def test_explicit_trusted_renderer_output_keeps_its_color(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    output = io.StringIO()
    trusted = term.style('heading', 'bold', stream=output)
    term.block(trusted, styled=True, stream=output)
    assert '\x1b[' in output.getvalue()


@pytest.mark.parametrize('surface', ['crash', 'cancelled', 'usage', 'lifecycle', 'task', 'problem', 'progress'])
def test_error_and_work_renderers_escape_data(surface, monkeypatch):
    from daecore.term.verb_help import render_usage_error

    monkeypatch.setenv('NO_COLOR', '1')
    output = io.StringIO()
    if surface == 'crash':
        term.crash_frame(ValueError(PAYLOAD), log_pointer=PAYLOAD, stream=output)
    elif surface == 'cancelled':
        term.cancelled(PAYLOAD, stream=output)
    elif surface == 'usage':
        render_usage_error(PAYLOAD, PAYLOAD, suggestion=PAYLOAD, stream=output)
    elif surface == 'lifecycle':
        with term.lifecycle(PAYLOAD, stream=output) as flow:
            flow.stage('approval', PAYLOAD, detail=PAYLOAD)
            flow.approval_granted(detail=PAYLOAD)
            flow.stage('apply', PAYLOAD, settled=PAYLOAD)
            flow.finish('complete', title=PAYLOAD, detail=PAYLOAD)
    elif surface == 'task':
        with term.task(PAYLOAD, stream=output) as task:
            task.set_note(PAYLOAD)
    elif surface == 'problem':
        term.step('fail', PAYLOAD, detail=PAYLOAD, path=PAYLOAD, fix=PAYLOAD, elapsed=PAYLOAD, stream=output)
    else:
        with term.Progress(PAYLOAD, 2, stream=output) as progress:
            progress.set_place(PAYLOAD)
            progress.update(1)
    rendered = output.getvalue()
    assert all(ch not in rendered for ch in ('\x1b', '\x07', '\r', '\u202e'))
    assert r'\x1b[2J' in rendered and 'hidden' in rendered


@pytest.mark.parametrize('aggregate', [False, True])
def test_live_logging_escapes_message_and_aggregate_fields(monkeypatch, aggregate):
    import logging
    import sys

    class Tty(io.StringIO):
        encoding = 'utf-8'
        def isatty(self):
            return True

    output = Tty()
    monkeypatch.setattr(sys, 'stderr', output)
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.setenv('COLUMNS', '240')
    with term.task('Reading source', stream=output):
        logging.getLogger('terminal-evidence').warning(
            PAYLOAD, extra={'live_aggregate': PAYLOAD, 'live_aggregate_hint': PAYLOAD} if aggregate else {},
        )
    rendered = output.getvalue()
    assert all(control not in rendered for control in ('\x1b[2J', '\x1b[8m', '\x1b]52', '\x07', '\u202e'))
    assert r'\x1b[2J' in rendered and 'hidden' in rendered


def test_root_help_keeps_its_styles_without_printing_escape_notation(monkeypatch):
    from daecore.cli.help_screens import render_root_help
    from daecore.cli.parser.builder import build_parser

    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('FORCE_COLOR', '1')
    output = io.StringIO()
    render_root_help(build_parser(), stream=output)
    rendered = output.getvalue()
    assert '\x1b[1mdaecore <command> [options]\x1b[0m' in rendered
    # Every command name reads alike, a command with subcommands too, and
    # help carries weight, never colour.
    assert '\n  memory ' in rendered and '\n  search ' in rendered
    assert not re.search('\x1b\\[[0-9;]*3[0-7]m', rendered)
    assert r'\x1b[' not in rendered
