"""Words every screen shares keep one form: versions, commands, details and fixes."""
from __future__ import annotations

import time

import pytest

from daecore import term
from tests.term.shape import closing_verdicts, terminal_screen
from tests.term.streams import ColorTTY, Plain


@pytest.fixture
def colour(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)


@pytest.fixture
def frozen(monkeypatch):
    monkeypatch.setattr(time, 'monotonic', lambda: 100.0)


@pytest.mark.parametrize('value', ['0.3.1', 'v0.3.1', ' 0.3.1 '])
def test_a_version_always_reads_with_its_v(value):
    assert term.version(value) == 'v0.3.1'


def test_a_command_is_bold_on_colour_and_as_typed_without(monkeypatch, colour):
    tty = ColorTTY()
    assert term.command('daecore doctor', stream=tty) == term.style('daecore doctor', 'bold', stream=tty)
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.delenv('FORCE_COLOR')
    assert term.command('daecore doctor', stream=tty) == 'daecore doctor'


def test_a_reference_refusal_for_an_unknown_operation_names_only_the_accepted_ids():
    from daecore.evidence_identity import EvidenceKind, EvidenceKindMismatch, require_kind

    with pytest.raises(EvidenceKindMismatch) as caught:
        require_kind('evt_abcdef12', EvidenceKind.MEMORY, operation='internal lookup')

    assert term.reference_reason(caught.value) == (
        'evt_abcdef12 is a memory history entry. This command takes saved memories (mem_ IDs).')


def test_a_detail_is_shown_as_written_beside_or_beneath_its_label(monkeypatch):
    # A detail can be data, such as a memory's text, so no casing rule touches it.
    memory = 'The service listens on port 3002.'
    s = Plain()
    term.step('info', 'New text', detail=memory, stream=s)
    assert s.getvalue() == f'  - New text -- {memory}\n'
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '30')
    tty = ColorTTY()
    term.step('warn', 'Sync paused', detail='npm run build fails at the install step', stream=tty)
    lines = terminal_screen(tty.getvalue())
    assert lines[0] == '  ▲ Sync paused' and all(line.startswith('    ') for line in lines[1:])
    assert ' '.join(line.strip() for line in lines[1:]) == 'npm run build fails at the install step'


@pytest.mark.parametrize(('note', 'shown'), [
    ('nothing was replaced', 'Nothing was replaced'),
    ('Runtime current', 'Runtime current'),
    ('daecore stopped', 'daecore stopped'),
    ('uv is missing', 'uv is missing'),
])
def test_a_note_beneath_a_verdict_reads_as_a_sentence(note, shown):
    s = Plain()
    with term.lifecycle('Restoring', stream=s) as flow:
        flow.finish('failed', detail=note)
    assert closing_verdicts(s.getvalue()) == [f'Failed — {shown}']


def test_a_flow_without_a_title_ends_with_one_result_line(frozen):
    # Restart, enable and disable have no header: their verdict is the result.
    s = Plain()
    with term.lifecycle(None, stream=s) as flow:
        flow.finish('ready', detail='Daecore restarted and verified')
    assert s.getvalue() == '+ Ready - 0.0s -- Daecore restarted and verified\n'


def test_a_result_line_too_wide_for_the_terminal_moves_its_note_beneath(monkeypatch, colour, frozen):
    monkeypatch.setenv('COLUMNS', '30')
    s = ColorTTY()
    with term.lifecycle(None, stream=s) as flow:
        flow.finish('ready', detail='enabled; Daecore is running and verified')
    lines = terminal_screen(s.getvalue())
    assert all(len(line) <= 30 for line in lines), lines
    assert lines[0] == '✓ Ready · 0.0s' and all(line.startswith('  ') for line in lines[1:])
    assert ' '.join(line.strip() for line in lines[1:]) == 'Enabled; Daecore is running and verified'


def test_a_fix_is_one_line_with_an_italic_label_and_a_bold_command(colour):
    s = ColorTTY()
    term.fix_hint('daecore setup --refresh-templates', stream=s)
    assert s.getvalue() == (
        '    ' + term.style('fix:', 'italic', stream=s) + ' '
        + term.command('daecore setup --refresh-templates', stream=s) + '\n'
    )


def test_a_command_wider_than_the_row_keeps_a_line_of_its_own():
    lines = term.fix_lines('run `daecore setup --refresh-templates` now', indent='  ', width=24, stream=Plain())
    assert lines == ['  fix: run', '       `daecore setup --refresh-templates`', '       now']


def test_a_wrapped_fix_never_splits_a_command():
    lines = term.fix_lines(
        'run `daecore setup --refresh-templates` and then `daecore doctor`',
        indent='  ', width=48, stream=Plain(),
    )
    assert lines == [
        '  fix: run `daecore setup --refresh-templates`',
        '       and then `daecore doctor`',
    ]


@pytest.fixture
def local_clock(monkeypatch):
    """A machine five hours behind UTC, in 2026."""
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 11, 1, tzinfo=UTC))


@pytest.mark.parametrize(('value', 'shown'), [
    ('2026-10-22T02:52:00Z', '21 Oct 21:52'),
    ('2026-10-21T21:52:00-05:00', '21 Oct 21:52'),
    ('2025-03-03T15:00:00Z', '3 Mar 2025 10:00'),
    ('2026-10-18', '18 Oct'),
    ('2025-10-18', '18 Oct 2025'),
])
def test_a_date_reads_as_people_read_it_in_local_time(local_clock, value, shown):
    # A day stays a day; a moment shows in the reader's own clock; the year only when it differs.
    from datetime import date, datetime

    assert term.format_when(value) == shown
    parsed = date.fromisoformat(value) if len(value) == 10 else datetime.fromisoformat(value.replace('Z', '+00:00'))
    assert term.format_when(parsed) == shown


def test_a_pointer_to_more_detail_reads_one_way_with_its_command_bold(colour):
    assert term.for_details('daecore status -v') == '`daecore status -v` for details'
    tty = ColorTTY()
    term.step('warn', 'Backups', detail=f"2 days ago; {term.for_details('daecore status -v')}", stream=tty)
    assert term.command('daecore status -v', stream=tty) in tty.getvalue() and '`' not in tty.getvalue()
