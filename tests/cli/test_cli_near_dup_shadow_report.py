"""`daecore reports near-dup-shadow` — the operator read surface over the sink.

The sink keeps one VERBATIM-content row per gate-suppressed write, so the read
surface over it is a disclosure risk as much as a reporting one. These tests
pin both halves:

  * the accounting an operator needs before the evidence is worth labeling —
    evaluated/suppressed/accepted counts, the suppression rate, the split by
    producer kind, the cosine spread against the thresholds actually recorded,
    accrual window, and the supra-threshold accepts a later guard released;
  * the posture — no stored body reaches stdout on any path including the
    event listing, the plaintext disclosure is rendered dim, a torn tail is
    counted rather than crashing the report, and an empty sink renders one line
    without creating the file.

Driven through the real parser and the report group's dispatch, against an
isolated capture path (``DAECORE_NEAR_DUP_SHADOW_PATH``) — never the live
``~/.daecore``. Rows are hand-written NDJSON: the sink's own capture path is
covered by tests/memory/test_near_dup_shadow_capture.py, and a store here would
buy nothing the fixture does not state more directly.
"""
from __future__ import annotations

import io
import json

import pytest

from daecore.cli import exit_codes
from daecore.cli.near_dup_shadow_commands import ZERO_STATE_LINE
from daecore.cli.parser import _build_command_handlers, build_parser
from daecore.observability import near_dup_shadow

# The exact strings a suppressed row carries in the clear. Nothing the command
# prints may contain either, on any flag.
SENTINEL_BODY = 'CANDIDATE-BODY-retry budgets must be bounded against a stall'
SENTINEL_MATCH = 'MATCHED-BODY-cap the retry budget before a storm magnifies it'


def _suppressed(ts, *, cosine, producer, threshold=0.94, candidate='mem_cand'):
    return {
        'schema_version': 1,
        'id': f'nds-{ts}',
        'ts': ts,
        'event': 'suppressed',
        'disposition': 'reinforced_near',
        'threshold': threshold,
        'cosine': cosine,
        'candidate_record_id': candidate,
        'candidate_content_sha256': 'a' * 64,
        'candidate_content_bytes': len(SENTINEL_BODY.encode('utf-8')),
        'candidate_content': SENTINEL_BODY,
        'matched_record_id': 'mem_match',
        'matched_content_sha256': 'b' * 64,
        'matched_content_bytes': len(SENTINEL_MATCH.encode('utf-8')),
        'matched_content_excerpt': SENTINEL_MATCH,
        'producer_kind': producer,
        'producer_id': 'agent',
        'workspace_id': 'ws-aaaa',
    }


def _accepted(ts, *, nearest, producer, threshold=0.94, record='mem_new'):
    return {
        'schema_version': 1,
        'id': f'nds-{ts}',
        'ts': ts,
        'event': 'accepted',
        'disposition': 'created',
        'threshold': threshold,
        'nearest_cosine': nearest,
        'candidate_record_id': record,
        'candidate_content_sha256': 'c' * 64,
        'candidate_content_bytes': 42,
        'producer_kind': producer,
        'producer_id': 'agent',
        'workspace_id': 'ws-aaaa',
    }


# 2 suppressed / 4 accepted. The cosines are chosen to land one row in every
# bucket, including the null an armed probe with no neighbour records, and one
# accepted row ABOVE its own threshold (the release a later guard let through).
POPULATED_ROWS = [
    _suppressed('2026-07-20T09:12:04.000Z', cosine=0.9612, producer='agent_write'),
    _accepted('2026-07-21T10:00:00.000Z', nearest=0.7100, producer='agent_write'),
    _accepted('2026-07-22T10:00:00.000Z', nearest=None, producer='agent_write'),
    _accepted('2026-07-23T10:00:00.000Z', nearest=0.9900, producer='agent_write'),
    _suppressed(
        '2026-07-24T10:00:00.000Z', cosine=0.9500, producer='daemon_restamp',
        candidate='mem_cand2',
    ),
    _accepted('2026-07-29T11:02:55.000Z', nearest=0.9150, producer='daemon_restamp'),
]


@pytest.fixture
def sink(tmp_path, monkeypatch):
    """An isolated capture path plus a stable render width."""
    path = tmp_path / 'near_dup_shadow.jsonl'
    monkeypatch.setenv('DAECORE_NEAR_DUP_SHADOW_PATH', str(path))
    monkeypatch.setenv('COLUMNS', '200')
    monkeypatch.delenv('NO_COLOR', raising=False)
    return path


def _write_rows(path, rows) -> None:
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8',
    )


def _run(*flags) -> int:
    """Drive the real parser and the report group's dispatch, not the handler."""
    ns = build_parser().parse_args(['reports', 'near-dup-shadow', *flags])
    return _build_command_handlers()['reports'](ns)


# Status marks a step line may carry, in both the unicode and ASCII registers.
_MARKS = ('·', '‒', '▲', '✓', '✗', '-', '!', '+', 'x', '*')


def _labelled(out: str, label: str) -> str:
    """The value beside a panel label, or the detail beside a step label."""
    for line in out.splitlines():
        text = line.strip()
        if len(text) > 2 and text[0] in _MARKS and text[1] == ' ':
            text = text[2:]
        if text.startswith(label):
            return text[len(label):].strip(' -—·').strip()
    raise AssertionError(f'no line labelled {label!r} in:\n{out}')


def test_populated_sink_reports_the_gate_decision_accounting(sink, capsys):
    _write_rows(sink, POPULATED_ROWS)

    assert _run() == exit_codes.OK

    out = capsys.readouterr().out
    assert _labelled(out, 'evaluated') == '6'
    assert _labelled(out, 'suppressed') == '2'
    assert _labelled(out, 'accepted ') == '4'
    assert _labelled(out, 'suppression rate') == '33.3%'
    # An accept whose cosine cleared the bar was released by a later guard, not
    # by the bar; it must not read as an ordinary sub-threshold accept.
    assert _labelled(out, 'accepted at or above threshold') == '1'
    assert _labelled(out, 'events') == '6 parsed, 0 unreadable'


def test_populated_sink_reports_the_accrual_window_and_file(sink, capsys):
    _write_rows(sink, POPULATED_ROWS)

    _run()

    out = capsys.readouterr().out
    assert str(sink) in out
    assert _labelled(out, 'first') == '2026-07-20T09:12:04.000Z'
    assert _labelled(out, 'last') == '2026-07-29T11:02:55.000Z'
    assert _labelled(out, 'size').endswith(('B', 'KB', 'MB'))
    assert _labelled(out, 'collecting') == 'on (metadata)'


def test_counts_are_stratified_by_producer_kind(sink, capsys):
    # native_import never reaches the gate, so the population is not uniform
    # agent traffic; a total that hid the producer split would read as if it
    # were.
    _write_rows(sink, POPULATED_ROWS)

    _run()

    out = capsys.readouterr().out
    assert _labelled(out, 'agent_write') == '1 suppressed, 3 accepted'
    assert _labelled(out, 'daemon_restamp') == '1 suppressed, 1 accepted'
    # Busiest producer first.
    assert out.index('agent_write') < out.index('daemon_restamp')


def test_cosine_spread_buckets_every_row_including_the_null(sink, capsys):
    _write_rows(sink, POPULATED_ROWS)

    _run()

    out = capsys.readouterr().out
    assert _labelled(out, '>= 0.94') == '3'      # 0.9612, 0.9500, 0.9900
    assert _labelled(out, '0.90-0.94') == '1'    # 0.9150
    assert _labelled(out, '< 0.90') == '1'       # 0.7100
    assert _labelled(out, 'no neighbour') == '1'  # armed probe, no match
    # A fixed bucket edge is uninterpretable without the bar actually in force.
    assert _labelled(out, 'thresholds in force') == '0.94 (6)'


def test_mixed_thresholds_are_all_reported(sink, capsys):
    # A population spanning a threshold change must not read as one bar.
    _write_rows(sink, [
        _suppressed('2026-07-20T09:12:04.000Z', cosine=0.96, producer='agent_write'),
        _accepted(
            '2026-07-21T09:12:04.000Z', nearest=0.91, producer='agent_write',
            threshold=0.88,
        ),
    ])

    _run()

    out = capsys.readouterr().out
    assert _labelled(out, 'thresholds in force') == '0.88 (1), 0.94 (1)'
    # 0.91 sits under the 0.94 bucket edge but ABOVE its own recorded 0.88 bar.
    assert _labelled(out, '0.90-0.94') == '1'
    assert _labelled(out, 'accepted at or above threshold') == '1'


def test_no_stored_content_reaches_the_output_on_any_flag(sink, capsys):
    _write_rows(sink, POPULATED_ROWS)

    _run('--events', '10')

    captured = capsys.readouterr()
    assert SENTINEL_BODY not in captured.out
    assert SENTINEL_BODY not in captured.err
    assert SENTINEL_MATCH not in captured.out
    assert SENTINEL_MATCH not in captured.err
    # The bodies really are in the file being reported on — the assertions
    # above would pass vacuously against an empty sink.
    raw = sink.read_text(encoding='utf-8')
    assert SENTINEL_BODY in raw
    assert SENTINEL_MATCH in raw


def test_events_listing_shows_content_free_fields_only(sink, capsys):
    _write_rows(sink, POPULATED_ROWS)

    assert _run('--events', '2') == exit_codes.OK

    out = capsys.readouterr().out
    assert 'recent events (2 of 6)' in out
    # Newest two rows, in append order, with their joinable identifiers.
    detail = _labelled(out, '2026-07-29T11:02:55.000Z')
    assert detail == (
        'accepted, daemon_restamp, cosine 0.9150, threshold 0.9400, '
        'candidate mem_new'
    )
    assert 'mem_cand2' in out            # the suppressed row's candidate id
    assert 'matched mem_match' in out    # the record it was folded into
    # Older rows stay outside the requested window (the accrual panel above
    # still names the first timestamp, so the negative is scoped to the list).
    listing = out[out.index('recent events'):]
    assert '2026-07-20T09:12:04.000Z' not in listing


def test_events_listing_is_absent_by_default(sink, capsys):
    _write_rows(sink, POPULATED_ROWS)

    _run()

    assert 'recent events' not in capsys.readouterr().out


def test_plaintext_posture_is_disclosed_dim(sink, monkeypatch):
    _write_rows(sink, POPULATED_ROWS)

    class _Tty(io.StringIO):
        encoding = 'utf-8'

        def isatty(self) -> bool:
            return True

    stream = _Tty()
    monkeypatch.setattr('sys.stdout', stream)
    _run()
    rendered = stream.getvalue()

    note = next(
        line for line in rendered.splitlines() if 'plaintext' in line
    )
    assert str(sink) in note
    assert '\x1b[2m' in note, 'the posture disclosure must render dim'
    # The other two readings a count here is meaningless without.
    assert 'native import bypasses the gate' in rendered
    assert 'projection lag' in rendered


def test_zero_state_is_one_line_and_creates_nothing(sink, capsys):
    assert not sink.exists()

    assert _run() == exit_codes.OK

    captured = capsys.readouterr()
    assert ZERO_STATE_LINE in captured.out
    assert captured.err == ''
    # One line about the empty sink, not an empty scaffold.
    assert len([line for line in captured.out.splitlines() if line.strip()]) == 1
    assert 'evaluated' not in captured.out
    # A read surface that created its own evidence file would make "collection
    # is on" unfalsifiable.
    assert not sink.exists()


def test_torn_line_is_counted_and_the_report_still_renders(sink, capsys):
    # A crash mid-append leaves a truncated final line; a JSON scalar is the
    # other shape a line can take that is not a row.
    good = ''.join(json.dumps(row) + '\n' for row in POPULATED_ROWS)
    sink.write_text(
        good + '{"event":"suppressed","cosi\n' + '"just a string"\n',
        encoding='utf-8',
    )

    assert _run() == exit_codes.OK

    out = capsys.readouterr().out
    assert _labelled(out, 'events') == '6 parsed, 2 unreadable'
    assert '2 unreadable line(s)' in out
    # The rows before the tear are still fully accounted for.
    assert _labelled(out, 'evaluated') == '6'
    assert _labelled(out, 'suppression rate') == '33.3%'


def test_a_tear_inside_a_multi_byte_character_costs_one_row_not_the_report(
    sink, capsys,
):
    # A crash can land mid-codepoint, which makes the file undecodable rather
    # than merely unparseable — a strict read would lose every row before it.
    good = ''.join(json.dumps(row) + '\n' for row in POPULATED_ROWS)
    sink.write_bytes(good.encode('utf-8') + b'{"event":"suppressed","c":"\xe2\x82\n')

    assert _run() == exit_codes.OK

    out = capsys.readouterr().out
    assert _labelled(out, 'events') == '6 parsed, 1 unreadable'
    assert _labelled(out, 'evaluated') == '6'


def test_unrecognized_outcome_is_surfaced_not_silently_folded_in(sink, capsys):
    _write_rows(sink, [
        *POPULATED_ROWS,
        {'schema_version': 1, 'ts': '2026-07-30T00:00:00.000Z', 'event': 'quarantined',
         'producer_kind': 'agent_write', 'threshold': 0.94},
    ])

    _run()

    out = capsys.readouterr().out
    assert _labelled(out, 'events') == '7 parsed, 0 unreadable'
    assert _labelled(out, 'evaluated') == '6'
    assert '1 row(s) with an unrecognized outcome' in out


def test_empty_but_present_file_reports_zeros_rather_than_the_zero_state(sink, capsys):
    # Distinct from a missing file: the sink exists, so the accounting is a
    # measured "nothing evaluated", and a rate would be a fabricated zero.
    sink.write_text('', encoding='utf-8')

    assert _run() == exit_codes.OK

    out = capsys.readouterr().out
    assert ZERO_STATE_LINE not in out
    assert _labelled(out, 'evaluated') == '0'
    assert _labelled(out, 'suppression rate') == 'not measured'


def test_disabled_collection_still_reads_what_already_accrued(sink, monkeypatch, capsys):
    monkeypatch.setenv('DAECORE_NEAR_DUP_SHADOW', '0')
    _write_rows(sink, POPULATED_ROWS)

    assert _run() == exit_codes.OK

    out = capsys.readouterr().out
    assert _labelled(out, 'collecting').startswith('off')
    assert _labelled(out, 'evaluated') == '6'


def test_the_report_never_writes_to_the_sink(sink, capsys):
    _write_rows(sink, POPULATED_ROWS)
    before = sink.read_bytes()

    _run('--events', '3')
    capsys.readouterr()

    assert sink.read_bytes() == before


def test_headline_accounting_matches_the_sink_summary(sink, capsys):
    """One definition of the rate, checked against the sink's own accounting.

    The report folds its counts from a single content-free scan rather than a
    second full read, so this pins the two definitions together instead of
    letting them drift.
    """
    _write_rows(sink, POPULATED_ROWS)

    _run()
    out = capsys.readouterr().out
    summary = near_dup_shadow.summarize()

    assert _labelled(out, 'evaluated') == str(summary['evaluated_writes'])
    assert _labelled(out, 'suppressed') == str(summary['suppressed_writes'])
    assert _labelled(out, 'accepted ') == str(summary['accepted_writes'])
    assert _labelled(out, 'suppression rate') == f"{summary['rejection_rate']:.1%}"


def test_content_free_scan_drops_bodies_and_counts_unreadable_lines(sink):
    # The projection is what makes the render's posture structural rather than
    # a rendering discipline: bodies never reach the caller at all.
    _write_rows(sink, POPULATED_ROWS)
    with sink.open('a', encoding='utf-8') as handle:
        handle.write('{"event": "suppressed"\n')

    rows, unreadable = near_dup_shadow.read_content_free_events()

    assert len(rows) == len(POPULATED_ROWS)
    assert unreadable == 1
    assert all('candidate_content' not in row for row in rows)
    assert all('matched_content_excerpt' not in row for row in rows)
    # An allowlist, so a content field added later cannot leak through.
    assert all(
        set(row) <= set(near_dup_shadow.CONTENT_FREE_FIELDS) for row in rows
    )
    # Everything the report needs survives the projection.
    assert rows[0]['cosine'] == 0.9612
    assert rows[0]['producer_kind'] == 'agent_write'
    assert rows[0]['matched_record_id'] == 'mem_match'


def test_read_events_is_left_intact_by_the_projection_helper(sink):
    # The labeling path still needs the verbatim body; only the display path
    # is content-free.
    _write_rows(sink, POPULATED_ROWS)

    suppressed = near_dup_shadow.read_events(event='suppressed')

    assert len(suppressed) == 2
    assert suppressed[0]['candidate_content'] == SENTINEL_BODY


def test_dispatch_is_wired_through_the_report_group(sink):
    parser = build_parser()
    ns = parser.parse_args(['reports', 'near-dup-shadow'])

    assert ns.cmd == 'reports'
    assert ns.reports_cmd == 'near-dup-shadow'
    assert ns.events == 0
    assert callable(ns.reports_func)


def test_report_stays_reachable_while_daecore_is_disabled(
    sink, tmp_path, monkeypatch, capsys,
):
    """Reporting verbs must survive the kill switch — the state has to stay
    inspectable while Daecore is off. The gate allows the `report` group, so
    this leaf needs no carve-out of its own; that it acquired none is the
    claim under test."""
    import sys
    from unittest import mock

    from daecore.cli import parser as _parser

    home = tmp_path / 'home'
    home.mkdir()
    (home / 'disabled').write_text('{}', encoding='utf-8')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.chdir(workspace)
    _write_rows(sink, POPULATED_ROWS)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'reports', 'near-dup-shadow'])

    with (
        mock.patch.object(_parser, '_maybe_autonomous_forget_sweep'),
        mock.patch.object(_parser, '_maybe_capture_drift'),
    ):
        code = _parser._dispatch()

    assert code == exit_codes.OK
    assert code != exit_codes.DISABLED
    assert _labelled(capsys.readouterr().out, 'evaluated') == '6'
