"""`daecore memory health` says what needs an agent's attention and how memory is made up."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from _daecore_entry import NOT_SET_UP
from daecore import exit_codes
from daecore.cli.commands.memory import health
from daecore.cli.commands.memory.health import render_memory_health
from daecore.evidence_identity import DISPLAY_BODY_LENGTH, abbreviate_many
from daecore.status.memory_health import OUT_OF_TIME
from tests._helpers.evidence_ids import mem_ref
from tests.term.streams import Utf8Pipe

FLAGGED = [{'id': mem_ref(f'flagged-{index}'), 'status': 'gone' if index < 2 else 'changed',
            'last_returned_by_recall': None, 'times_returned_by_recall': 0, 'distinct_returns': 0,
            'opening': f'Memory number {index} opens like this…'} for index in range(5)]
SHOWN_IDS = dict(zip((item['id'] for item in FLAGGED),
                     abbreviate_many([item['id'] for item in FLAGGED], minimum=DISPLAY_BODY_LENGTH), strict=True))

REPORT = {
    'observed_at': '2026-10-27T17:00:00-05:00',
    'code_references': {'state': 'available', 'flagged_memories': 0, 'recently_missing': 0, 'awaiting_check': 0,
                        'memories': [{'id': row['id'], 'missing': 2, 'since': '2026-11-19T09:00:00Z',
                                      'last_returned_by_recall': None, 'times_returned_by_recall': 0,
                                      'distinct_returns': 0} for row in FLAGGED],
                        'inconclusive': 0, 'not_tracked': 0},
    'citations': {'state': 'available', 'memories': FLAGGED,
                  'counts': {'needs_rechecking': 6, 'gone': 2, 'changed': 4, 'unresolved': 0, 'moved': 0, 'pending': 0,
                             'current': 20, 'checked': 26}},
    'composition': {'state': 'available',
                    'saved': {'current': 40},
                    'imported': 12, 'providers': [{'name': 'Claude Code', 'count': 12}], 'usable': 52, 'cited': 6},
    'recall_returns': {'state': 'available', 'returned_in_last_30_days': 12,
                       'shared': {'returned_to_another_app': 3, 'saved_and_returned_to_agent_apps': 8}},
    'age': {'state': 'available', 'buckets': [{'from_days': 0, 'to_days': 7, 'count': 10},
                                              {'from_days': 7, 'to_days': 30, 'count': 0},
                                              {'from_days': 30, 'to_days': 90, 'count': 20},
                                              {'from_days': 90, 'to_days': None, 'count': 10}]},
    'clients': {'state': 'available', 'unknown': 4,
                'counts': [{'name': 'codex', 'count': 10}, {'name': 'codex-mcp-client', 'count': 6},
                           {'name': 'operator', 'count': 12}, {'name': 'mcp', 'count': 8}]},
    'models': {'state': 'available', 'unknown': 22,
               'counts': [{'name': 'claude-opus-5-5', 'count': 14}, {'name': 'gpt-6-astra', 'count': 4}]},
    'changes': {'state': 'available', 'days': 7,
                'actions': {'created': 9, 'corrected': 2, 'reaffirmed': 1}},
}


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('COLUMNS', '100')


def _screen(report=REPORT, **kwargs) -> list[str]:
    stream = Utf8Pipe()
    render_memory_health(report, stream=stream, **kwargs)
    return [line.rstrip() for line in stream.getvalue().splitlines()]


def _row(label: str, value: str) -> str:
    """One aligned row, in the label column that every block of a screen shares."""
    return f'  {label:<17}  {value}'


def _changed(**sections) -> dict:
    report = copy.deepcopy(REPORT)
    for name, value in sections.items():
        report[name] = value
    return report


def test_the_worklist_comes_first_and_lists_a_few_memories_by_their_opening():
    lines = _screen()
    start = lines.index('Needs attention')
    assert lines[start + 1] == '  ▲ 6 citations to recheck — 4 with a changed source · 2 with a removed source'
    # Worst first, each under the id agents see in tool replies.
    assert len(SHOWN_IDS[FLAGGED[0]['id']]) == len('mem_') + DISPLAY_BODY_LENGTH
    assert lines[start + 2] == f"    {SHOWN_IDS[FLAGGED[0]['id']]}  removed  Memory number 0 opens like this…"
    assert lines[start + 3] == '      never returned by recall'
    assert lines[start + 6] == f"    {SHOWN_IDS[FLAGGED[2]['id']]}  changed  Memory number 2 opens like this…"
    assert lines[start + 8] == '    … 2 more · `daecore memory health -v` for details'
    assert lines[start + 9] == '    fix: ask your agent to recheck the citations Daecore flagged'
    assert lines[-1].startswith('▲ 52 usable memories · 6 citations to recheck')


def test_one_row_tells_a_cause_that_several_parts_share():
    late = {'state': 'unavailable', 'error': OUT_OF_TIME}
    lines = _screen(_changed(code_references=late, composition=late, recall_returns=late, age=late, clients=late,
                             models=late, changes={'state': 'unavailable', 'error': 'the store is busy'}))
    start = lines.index('  ▲ Parts of this report are missing — the time to read it ran out')
    assert lines[start - 1] == 'Needs attention' and lines[start + 1:start + 3] == [
        '    Missing: code references, totals, recall returns, ages, who saved them, who wrote them',
        '    fix: run `daecore memory health` again']
    # A cause of its own keeps its own row, and what was read still shows.
    assert [line for line in lines if 'unavailable' in line] == ['  ▲ Recent changes unavailable — the store is busy']
    assert sum(OUT_OF_TIME in line for line in lines) == 1
    assert any('6 citations to recheck' in line for line in lines) and 'incomplete' in lines[-1]


def test_verbose_lists_every_memory_that_needs_attention():
    lines = _screen(verbose=True)
    assert sum(line.startswith('    mem_') for line in lines) == 5
    assert not any('more · daecore memory health -v' in line for line in lines)


def test_unresolved_sources_are_named_in_the_attention_count():
    report = copy.deepcopy(REPORT)
    report['citations']['counts']['unresolved'] = 1
    report['citations']['counts']['needs_rechecking'] += 1
    lines = _screen(report)
    assert any('7 citations to recheck' in line and '1 with an unresolved source' in line for line in lines)


def test_missing_names_are_distinct_from_citation_repairs():
    report = _changed(code_references={**REPORT['code_references'], 'flagged_memories': 5})
    lines = _screen(report)
    for verbose, number in ((False, 3), (True, 5)):
        rows = [line for line in _screen(report, verbose=verbose) if '2 missing since' in line]
        assert [line.split()[0] for line in rows] == [SHOWN_IDS[item['id']] for item in FLAGGED[:number]]
    assert any('5 memories with missing code references' in line for line in lines)
    assert '5 memories with missing code references' in lines[-1]


def test_code_references_say_which_published_check_they_come_from():
    names = {**REPORT['code_references'], 'flagged_memories': 3, 'published_at': '2026-11-20T09:00:00-06:00'}
    lines = _screen(_changed(code_references=names))
    # Shown as every time on the screen is, and among the notes on the checks, not the warnings.
    from daecore import term

    shown = '  · Code references as of the published check — ' + term.format_when('2026-11-20T09:00:00-06:00')
    assert shown in lines and lines.index('Checks') < lines.index(shown)
    assert not any('as of the published check' in line for line in _screen(REPORT))


def test_unknown_name_coverage_is_not_displayed_as_zero():
    lines = _screen(_changed(code_references={'state': 'available', 'flagged_memories': None, 'recently_missing': None,
                                    'awaiting_check': None, 'inconclusive': None, 'not_tracked': None},
        citations={'state': 'available', 'memories': [], 'counts': dict.fromkeys(REPORT['citations']['counts'], 0)}))
    # An unreadable count could hide flagged memories: a warning under Needs attention, not a quiet note.
    assert lines.index('Needs attention') < lines.index(
        '  ▲ Code reference count unknown — Daecore checks code references in the background, and those checks '
        'could not be read')
    assert 'Checks' not in lines
    assert not any('0 memories with missing code references' in line for line in lines)
    assert 'code reference count unknown' in lines[-1]
    assert 'nothing to recheck' not in lines[-1] and not lines[-1].startswith('✓')


def test_names_inconclusive_or_missing_under_a_day_are_shown_and_leave_health_green():
    quiet = {'state': 'available', 'memories': [], 'counts': dict.fromkeys(REPORT['citations']['counts'], 0)}
    names = {**REPORT['code_references'], 'recently_missing': 2, 'awaiting_check': 5, 'inconclusive': 3,
             'not_tracked': 7}
    lines = _screen(_changed(code_references=names, citations=quiet))
    assert any('2 code references missing for under a day' in line for line in lines)
    assert any('5 code references awaiting a check' in line for line in lines)
    assert any('3 code references the last check was inconclusive for' in line for line in lines)
    # Names no workspace ever held are the operator's detail, never a problem.
    assert not any('not tracked' in line for line in lines)
    assert lines[-1].startswith('✓') and 'nothing to recheck' in lines[-1]
    assert any('7 code references not tracked' in line for line in _screen(_changed(code_references=names, citations=quiet),
                                                                  verbose=True))


def test_verbose_health_lists_each_countdown_with_its_start_and_bounds_the_list(monkeypatch):
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    monkeypatch.setattr(time_utils, 'calendar',
                        lambda: time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-6)))))
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 11, 1, tzinfo=UTC))
    quiet = {'state': 'available', 'memories': [], 'counts': dict.fromkeys(REPORT['citations']['counts'], 0)}
    countdowns = [{'id': mem_ref(f'counting-{index:02}'), 'reference': f'module_{index:02}.py',
                   'since': f'2026-11-12T09:{index:02}:00-06:00'} for index in range(23)]
    names = {**REPORT['code_references'], 'recently_missing': 23, 'recently_missing_references': countdowns}
    plain = _screen(_changed(code_references=names, citations=quiet))
    assert not any('missing since' in line for line in plain)
    lines = _screen(_changed(code_references=names, citations=quiet), verbose=True)
    listed = [line for line in lines if 'missing since' in line]
    # The first twenty, the first to flag first, then how many more the JSON output lists.
    assert len(listed) == 20 and 'module_00.py  missing since 12 Nov 09:00' in listed[0]
    assert any('… 3 more · `daecore memory health --json` for details' in line for line in lines)


def test_zero_counts_are_never_mentioned():
    import re

    text = '\n'.join(_screen())
    # No moved citations, no 1–4 week memories, nothing readopted or reverted.
    assert re.search(r'\bmoved\b', text) is None and '1–4 weeks' not in text
    assert 'readopted' not in text and 'undone' not in text
    assert _row('Changes', '9 saved · 2 corrected · 1 saved again') in text


def test_composition_reads_as_plain_counts():
    lines = _screen()
    assert _row('Saved', '40') in lines
    assert _row('Agent memory', '12 · Claude Code 12') in lines
    assert not any(line.strip().startswith('in use') for line in lines)
    assert _row('Cite a source', '6 of 40 saved (15%)') in lines
    assert _row('Recall returns', '12 saved memories in the last 30 days') in lines
    assert _row('Between apps', '3 of 8 returned to another agent app') in lines
    # Memories with no recorded saving app are counted once, under Saved from.
    assert not any('saving app unknown' in line for line in lines)


def test_a_few_cited_memories_among_many_never_read_as_none():
    composition = {**REPORT['composition'], 'cited': 5}
    composition['saved'] = {**composition['saved'], 'current': 1000}
    assert _row('Cite a source', '5 of 1,000 saved (<1%)') in _screen(_changed(composition=composition))


def test_unreadable_return_counts_leave_the_totals_shown():
    lines = _screen(_changed(recall_returns={'state': 'unavailable', 'error': 'a forget is due'}))
    assert _row('Saved', '40') in lines
    assert not any('Recall returns' in line or 'Between apps' in line for line in lines)
    assert '  ▲ Recall return counts unavailable — a forget is due' in lines
    assert lines[-1].startswith('▲ 52 usable memories · 6 citations to recheck · incomplete')


def test_clients_are_listed_as_they_named_themselves_and_the_cli_by_name():
    lines = _screen()
    start = lines.index('Saved from · 36 memories with a recorded client')
    # Each recorded client stays separate, under its own name; operator saves are the CLI.
    assert [line.split()[0] for line in lines[start + 1:start + 5]] == ['CLI', 'codex', 'mcp', 'codex-mcp-client']
    assert lines[start + 1].endswith('33%  12')
    assert lines[start + 5] == '  · 4 saved without a recorded client'


def test_devin_and_rmcp_are_explained_only_when_both_appear():
    note = 'Both devin and rmcp are Devin CLI'
    counts = [{'name': 'devin', 'count': 3}, {'name': 'rmcp', 'count': 2}]
    both = _changed(clients={'state': 'available', 'counts': counts, 'unknown': 0})
    assert any(note in line for line in _screen(both))
    alone = _changed(clients={'state': 'available', 'counts': counts[1:], 'unknown': 0})
    assert not any(note in line for line in _screen(alone))


def test_the_writing_model_is_its_own_distribution():
    lines = _screen()
    start = lines.index('Written by · 18 memories with a recorded model')
    assert [line.split()[0] for line in lines[start + 1:start + 3]] == ['claude-opus-5-5', 'gpt-6-astra']
    assert lines[start + 1].endswith('78%  14')
    assert lines[start + 3] == '  · 22 saved without a recorded model'


def test_a_clean_memory_closes_green_without_a_worklist():
    clean = _changed(citations={'state': 'available', 'memories': [],
                                'counts': dict.fromkeys(REPORT['citations']['counts'], 0)})
    lines = _screen(clean)
    assert 'Needs attention' not in lines
    assert lines[-1].startswith('✓ 52 usable memories · nothing to recheck')


def test_memory_without_an_index_reports_no_citation_line():
    lines = _screen(_changed(citations={'state': 'not_applicable', 'reason': 'no search index has been built yet'}))
    assert 'Needs attention' not in lines and 'recheck' not in lines[-1]
    assert lines[-1].startswith('✓ 52 usable memories')


def test_an_unreadable_section_is_named_and_the_report_is_incomplete():
    lines = _screen(_changed(models={'state': 'unavailable', 'error': 'the store is busy'}))
    assert '  ▲ Written by unavailable — the store is busy' in lines
    assert lines[-1].startswith('▲ 52 usable memories · 6 citations to recheck · incomplete')


def _run(monkeypatch, capsys, report, **arguments):
    monkeypatch.setattr('daecore.status.snapshot.setup_absent', lambda: False)
    def build(*, queue_limit):
        assert queue_limit == (None if arguments.get('json') or arguments.get('verbose') else 3)
        return report

    monkeypatch.setattr(health, 'build_memory_health', build)
    code = health.cmd_health(SimpleNamespace(**{'json': False, 'verbose': False, **arguments}))
    return code, capsys.readouterr().out


def test_json_carries_every_section_and_a_complete_report_exits_zero(monkeypatch, capsys):
    code, out = _run(monkeypatch, capsys, REPORT, json=True)
    document = json.loads(out)
    assert code == exit_codes.OK
    assert 'schema_version' not in document and document['ok'] is True
    # JSON keeps the full id agents and scripts can resolve exactly.
    assert document['citations']['memories'][0]['id'] == FLAGGED[0]['id']
    assert set(document) >= {'citations', 'composition', 'age', 'clients', 'models', 'changes', 'observed_at'}


def test_an_incomplete_report_exits_partial_in_both_forms(monkeypatch, capsys):
    report = _changed(changes={'state': 'unavailable', 'error': 'the count did not finish'})
    code, out = _run(monkeypatch, capsys, report, json=True)
    document = json.loads(out)
    assert code == exit_codes.PARTIAL and document['ok'] is False and document['error']
    code, _ = _run(monkeypatch, capsys, report)
    assert code == exit_codes.PARTIAL


def test_before_setup_nothing_is_read(monkeypatch, capsys):
    monkeypatch.setattr('daecore.status.snapshot.setup_absent', lambda: True)
    monkeypatch.setattr(health, 'build_memory_health', lambda: pytest.fail('read before setup'))
    assert health.cmd_health(SimpleNamespace(json=False, verbose=False)) == exit_codes.FAILED
    assert NOT_SET_UP in capsys.readouterr().out


def test_warnings_need_attention_and_notes_on_the_checks_stand_apart():
    """Each warning sits under Needs attention and closes with its fix after its list; the notes on the
    background checks need no action, so they have a group of their own, even with nothing to recheck."""
    names = {**REPORT['code_references'], 'flagged_memories': 2, 'recently_missing': 1}
    lines = _screen(_changed(code_references=names))
    warning = next(i for i, line in enumerate(lines) if '2 memories with missing code references' in line)
    fix = lines.index('    fix: ask your agent to inspect the flagged code references and check their claims')
    assert lines.index('Needs attention') < warning < fix < lines.index('Checks')
    listed = lines[warning + 1:fix]
    assert listed[0].startswith('    mem_') and all(line.startswith('    ') for line in listed)
    assert lines[lines.index('Checks') + 1].startswith('  · 1 code reference missing for under a day')

    quiet = {'state': 'available', 'memories': [], 'counts': {**dict.fromkeys(REPORT['citations']['counts'], 0),
                                                              'pending': 3}}
    lines = _screen(_changed(citations=quiet))
    assert 'Needs attention' not in lines
    assert lines[lines.index('Checks') + 1] == '  · 3 citations not checked yet'
