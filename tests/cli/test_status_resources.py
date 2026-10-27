"""The compact surface retains model identities and honest measurement states."""
from __future__ import annotations

import io
import re
from dataclasses import replace

import pytest

from daecore.cli.commands.status import render_status
from tests._helpers.status import status_snapshot


@pytest.mark.parametrize('width', [32, 60, 100])
@pytest.mark.parametrize('encoding', ['ascii', 'utf-8'])
def test_resource_content_survives_narrow_and_plain_terminals(monkeypatch, width, encoding):
    monkeypatch.setenv('COLUMNS', str(width))
    snapshot = status_snapshot()
    snapshot = replace(snapshot, version='0.2.0',
        daemon=replace(snapshot.daemon, execution_profile={'mode': 'cpu'}, uptime_sec=3600, rss_bytes=256 * 1024**2,
                       worker_rss_bytes=768 * 1024**2, worker_count=2, committed_bytes=3 * 1024**3),
        models=replace(snapshot.models, roles=(
            {'role': 'embedder', 'model_id': 'EmbeddingGemma', 'state': 'ready'},
            {'role': 'reranker', 'model_id': 'Ettin', 'state': 'not-applicable'},
            {'role': 'classifier', 'model_id': 'GLiClass', 'state': 'missing'},
        )),
        resources={'disk': {'state': 'unavailable', 'detail': 'Not yet measured by Daecore.'}},
        tool_usage={'state': 'not_started', 'detail': 'Tracking starts with the first recorded MCP call.'})
    buffer = io.BytesIO()
    with io.TextIOWrapper(buffer, encoding=encoding, errors='strict') as stream:
        render_status(snapshot, verbose=True, stream=stream)
        stream.flush()
        text = buffer.getvalue().decode(encoding)
    for name in ('EmbeddingGemma', 'Ettin', 'GLiClass'):
        assert name in text
    flattened = ' '.join(text.split())
    assert 'disabled for this profile' in flattened
    assert 'not yet measured' in flattened and 'not yet recorded' in flattened
    assert 'daemon uptime 1 h ' in flattened
    # Model workers run outside the daemon process; their memory counts too.
    assert '1.0 GiB in use' in flattened and 'daemon 256 MiB' in flattened and '2 workers 768 MiB' in flattened
    assert '3.0 GiB committed' in flattened
    assert '\x1b' not in text


def test_status_shows_the_newest_automatic_checkpoint_apart_from_manual_backups(capsys):
    from pathlib import Path

    from daecore import term
    from daecore.backup.checkpoint.inventory import verified_observation
    from daecore.time_utils import parse_time

    newest = '2026-10-27T09:07:55-05:00'
    items = [verified_observation(Path(f'/home/recovery/checkpoints/{name}'), digit * 64, created_at=created,
                                  scope='Fixture', managed=managed).as_dict()
             for name, digit, created, managed in (('older', 'a', '2026-10-26T20:26:38-05:00', True),
                                                   ('newest', 'b', newest, True),
                                                   ('operator', 'c', '2026-10-28T09:00:00-05:00', False))]
    snapshot = replace(status_snapshot(), resources={'artifacts': {
        'state': 'available', 'observed_at': newest, 'items': items, 'issues': []}})
    render_status(snapshot, verbose=False)
    flattened = ' '.join(capsys.readouterr().out.split())
    assert f'last checkpoint {term.format_when(parse_time(newest))}' in flattened
    assert 'last manual backup' in flattened


def test_usage_window_and_lifetime_are_distinct_and_unnamed_clients_say_so(capsys):
    snapshot = status_snapshot()
    snapshot = replace(snapshot, tool_usage={
        'state': 'available', 'started_at': 1700000000, 'coverage': 'Recorded MCP calls only.',
        'recent': {'calls': 4, 'tools': 2, 'complete_window': False},
        'all_time': {'calls': 100, 'duration_ms': 200,
                     'by_tool': [{'name': 'recall', 'calls': 100, 'duration_ms': 200}],
                     'by_outcome': [{'name': 'served', 'calls': 100}],
                     'by_agent': [{'name': 'unknown', 'calls': 100}]},
    })
    render_status(snapshot)
    ordinary = capsys.readouterr().out
    assert '4 recorded MCP calls' in ordinary and 'last 24 hours' in ordinary and 'partial coverage' in ordinary
    assert '100 calls' not in ordinary
    render_status(snapshot, verbose=True)
    detailed = capsys.readouterr().out
    # A client that sent no name is recorded as unknown and shown as unnamed.
    assert '100 calls' in detailed and '2 ms avg.' in detailed and 'unnamed client' in detailed


@pytest.mark.parametrize('errors', [0, 1, 2])
@pytest.mark.parametrize('code', ['rate_limited', None])
def test_failed_calls_are_a_historical_alert_with_the_reason(errors, code, capsys):
    snapshot = replace(status_snapshot(), tool_usage={
        'state': 'available',
        'recent': {'calls': 3, 'tools': 2, 'complete_window': True, 'errors': errors,
                   'error_groups': [{'tool': 'inspect', 'code': code, 'calls': errors}] if errors else [],
                   'errors_omitted': 0},
    })
    render_status(snapshot)
    text = ' '.join(capsys.readouterr().out.split())
    assert ('Agent tool errors in the last 24 hours' in text) == bool(errors)
    if errors:
        assert f"{errors} failed call{'s' if errors != 1 else ''}" in text
        assert f"inspect: {'rate limited' if code else 'reason not recorded'}" in text
    assert 'fix: daecore doctor' not in text


def test_failure_alert_discloses_details_omitted_from_the_bounded_summary(capsys):
    snapshot = replace(status_snapshot(), tool_usage={
        'state': 'available',
        'recent': {'calls': 8, 'tools': 1, 'complete_window': True, 'errors': 8,
                   'error_groups': [{'tool': 'inspect', 'code': 'timeout', 'calls': 6}],
                   'errors_omitted': 2},
    })
    render_status(snapshot)
    text = ' '.join(capsys.readouterr().out.split())
    assert '8 failed calls' in text and 'inspect: timeout' in text
    assert '2 more failed calls (details omitted)' in text


def test_verbose_lists_the_busiest_first_and_the_newest_work_first(capsys):
    snapshot = status_snapshot()
    rows = [{'name': name, 'calls': calls, 'duration_ms': 2500.0 * calls} for name, calls in
            (('annotate_memory', 3), ('browse', 1), ('inspect', 3), ('recall', 7))]
    snapshot = replace(snapshot, tool_usage={
        'state': 'available', 'started_at': 1700000000, 'coverage': 'Recorded MCP calls only.',
        'recent': {'calls': 0, 'tools': 0, 'complete_window': True},
        'all_time': {'calls': 14, 'duration_ms': 35000.0, 'by_tool': rows, 'by_outcome': rows, 'by_agent': rows},
    }, operations={'gaps': False, 'active': None, 'last': {}, 'recent': [
        {'operation': 'daecore.cli.store.prune', 'outcome': 'succeeded', 'recorded_at': None},
        {'operation': 'daecore.cli.update', 'outcome': 'succeeded', 'recorded_at': None},
        {'operation': 'daecore.cli.serve', 'outcome': 'running', 'recorded_at': None}]})
    render_status(snapshot, verbose=True)
    lines = [' '.join(line.split()) for line in capsys.readouterr().out.splitlines()]
    tools = [line for line in lines if line.endswith('2.5s avg.')]
    # The read keeps name order; the screen ranks by calls, equal counts by name.
    assert [line.split()[0] for line in tools] == ['recall', 'annotate_memory', 'inspect', 'browse']
    outcomes = lines[lines.index('Outcomes') + 1:lines.index('Outcomes') + 5]
    assert [line.split()[0] for line in outcomes] == ['recall', 'annotate_memory', 'inspect', 'browse']
    # The background service is not work a reader looks back on; Serving shows it.
    work = lines[lines.index('Recent work') + 1:]
    assert work[:2] == ['update — succeeded', 'store prune — succeeded'] and 'serve' not in ' '.join(work)


@pytest.mark.parametrize(('providers', 'expected'), [
    (('CUDAExecutionProvider', 'CUDAExecutionProvider'), 'on CUDAExecutionProvider'),
    (('CUDAExecutionProvider', 'CPUExecutionProvider'), 'corpus on CUDAExecutionProvider; queries on CPUExecutionProvider'),
    ((None, None), 'placement unavailable'),
])
def test_verbose_names_one_provider_when_a_models_jobs_agree(providers, expected, capsys):
    snapshot = status_snapshot()
    jobs = dict(zip(('corpus_embedding', 'query_embedding'), providers, strict=True))
    snapshot = replace(snapshot, models=replace(snapshot.models, roles=(
        {'role': 'embedder', 'model_id': 'EmbeddingGemma', 'state': 'ready'},)),
        daemon=replace(snapshot.daemon, execution_profile={
            'mode': 'cuda', 'roles': {job: {'provider': provider} for job, provider in jobs.items() if provider}}))
    render_status(snapshot, verbose=True)
    row = next(line for line in capsys.readouterr().out.splitlines() if 'EmbeddingGemma' in line)
    assert row.endswith(f'ready · {expected}')


def test_verbose_names_where_the_classifier_labels(capsys):
    snapshot = status_snapshot()
    snapshot = replace(snapshot, models=replace(snapshot.models, roles=(
        {'role': 'classifier', 'model_id': 'GLiClass', 'state': 'ready'},)),
        daemon=replace(snapshot.daemon, execution_profile={
            'mode': 'cuda', 'roles': {'bulk_classification': {'provider': 'CUDAExecutionProvider'}}}))
    render_status(snapshot, verbose=True)
    row = next(line for line in capsys.readouterr().out.splitlines() if 'GLiClass' in line)
    assert row.endswith('ready · on CUDAExecutionProvider')


@pytest.mark.parametrize(('roots', 'expected'), [
    (['/home/a/.daecore/models', '/home/a/.daecore'], 'Measured in /home/a/.daecore'),
    (['/data/models', '/home/a/.daecore'], 'Measured in /home/a/.daecore and /data/models'),
])
def test_verbose_disk_note_names_only_folders_counted_on_their_own(roots, expected, capsys):
    snapshot = replace(status_snapshot(), daecore_home='/home/a/.daecore', resources={'disk': {
        'state': 'available', 'observed_at': '2026-10-14T00:00:00+00:00', 'unique_file_bytes': 2048,
        'categories': {'Models': 1024, 'Memory': 1024}, 'roots': roots, 'issues': []}})
    render_status(snapshot, verbose=True)
    assert f'{expected} — shared files counted once' in capsys.readouterr().out


@pytest.mark.parametrize(('state', 'stored'), [('available', '2 KiB unique file bytes'), ('partial', 'at least 2 KiB unique file bytes (incomplete)')])
def test_verbose_disk_and_tool_use_each_open_with_a_bold_total(monkeypatch, state, stored):
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('FORCE_COLOR', '1')
    rows = [{'name': 'recall', 'calls': 14, 'duration_ms': 1400.0}]
    snapshot = replace(status_snapshot(), daecore_home='/home/a/.daecore', resources={'disk': {
        'state': state, 'observed_at': '2026-10-14T00:00:00+00:00', 'unique_file_bytes': 2048,
        'categories': {'Models': 1024, 'Memory': 1024}, 'roots': ['/home/a/.daecore'], 'issues': []}},
        tool_usage={'state': 'available', 'started_at': 1700000000, 'coverage': 'Recorded MCP calls only.',
                    'recent': {'calls': 0, 'tools': 0, 'complete_window': True},
                    'all_time': {'calls': 14, 'duration_ms': 1400.0, 'by_tool': rows, 'by_outcome': rows,
                                 'by_agent': rows}})
    stream = io.StringIO()
    render_status(snapshot, verbose=True, stream=stream)
    lines = stream.getvalue().splitlines()
    plain = [' '.join(re.sub(r'\x1b\[[0-9;]*m', '', line).split()) for line in lines]
    for title, total in (('Disk use', f'total {stored}'), ('MCP tool use', 'total 14 calls since ')):
        first = next(index for index, line in enumerate(plain) if line.startswith(title)) + 1
        assert plain[first].startswith(total)
        # A bold label and value set the whole apart from its dim parts.
        assert re.search(r'\x1b\[1m\s*total\s*\x1b\[0m\x1b\[1m', lines[first])
        assert '\x1b[1m' not in lines[first + 1]


@pytest.mark.parametrize(('scope', 'runtime', 'daemon', 'expected'), [
    ({}, {}, {}, 'online'),
    ({'user_disabled': True}, {}, {}, 'disabled'),
    ({'user_sentinel_state': 'unavailable'}, {}, {}, 'scope unavailable'),
    ({}, {'repair_needed': True}, {}, 'runtime repair required'),
    ({}, {}, {'locked': True}, 'locked'),
    ({}, {}, {'state': 'stopped'}, 'stopped'),
    ({}, {}, {'recall_ready': False}, 'recall warming'),
    ({}, {'state': 'draining'}, {}, 'draining'),
    ({}, {'state': 'starting'}, {'state': 'stopped'}, 'starting'),
    ({}, {'state': 'orphan'}, {'state': 'stopped'}, 'runtime ownership unresolved'),
    ({}, {'state': 'down'}, {}, 'service running'),
])
def test_compact_state_preserves_exceptional_states(scope, runtime, daemon, expected, capsys):
    snapshot = status_snapshot()
    render_status(replace(snapshot, workspace=replace(snapshot.workspace, **scope),
                          runtime=replace(snapshot.runtime, **runtime), daemon=replace(snapshot.daemon, **daemon)))
    rendered = capsys.readouterr().out
    assert expected in rendered
    assert 'runtime  up' not in rendered and 'scope  enabled' not in rendered


@pytest.mark.parametrize(('calls', 'tools', 'expected'), [
    (0, 0, '0 recorded MCP calls'), (1, 1, '1 recorded MCP call'), (2, 2, '2 recorded MCP calls'),
])
def test_tool_use_grammar(calls, tools, expected):
    stream = io.StringIO()
    render_status(replace(status_snapshot(), tool_usage={
        'state': 'available', 'recent': {'calls': calls, 'tools': tools, 'complete_window': True},
    }), stream=stream)
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    text = ' '.join(stream.getvalue().split())
    assert f'last 24 hours {expected} ' in text
    assert f'{tools} of {len(MCP_ENTRYPOINT_OPERATION_TYPES)} tools' in text


def test_settings_rows_name_the_ignored_keys_and_an_invalid_file_once(capsys):
    snapshot = status_snapshot()
    snapshot = replace(snapshot, degradation=('settings_invalid',), settings={
        'path': 'C:/home/daecore.toml',
        'error': 'C:/home/daecore.toml: daemon.keep_runing is not a known setting; '
                 'did you mean daemon.keep_running?',
        'unknown_keys': ['old_table', 'setup.daemon.bind_host'],
    })

    render_status(snapshot)

    out = capsys.readouterr().out
    text = ' '.join(out.split())
    assert 'Settings file invalid' in text and 'did you mean daemon.keep_running?' in text
    assert 'Unknown settings ignored' in text and 'old_table, setup.daemon.bind_host' in text
    # Each row names the file once, on its own line.
    assert [line.strip() for line in out.splitlines()].count('C:/home/daecore.toml') == 2
    assert 'Needs attention' not in text


@pytest.mark.parametrize('inventory_error', [
    'C:/home/daecore.toml: daemon.keep_runing is not a known setting; did you mean daemon.keep_running?',
    'posture.trusted_principals must not contain an empty name',
])
def test_an_invalid_settings_file_gives_its_reason_once(capsys, inventory_error):
    # Memory totals need the settings, so they fail with the same reason,
    # read with or without the file's path.
    reason = inventory_error.removeprefix('C:/home/daecore.toml: ')
    snapshot = status_snapshot()
    snapshot = replace(
        snapshot, degradation=('settings_invalid',),
        settings={'path': 'C:/home/daecore.toml', 'error': f'C:/home/daecore.toml: {reason}', 'unknown_keys': []},
        inventory={**snapshot.inventory, 'memory': {
            'state': 'unavailable', 'observed_at': None, 'data': None, 'error': inventory_error}},
    )

    render_status(snapshot)

    text = ' '.join(capsys.readouterr().out.split())
    assert text.count(reason) == 1
    assert re.search(r'Memory totals unavailable \S+ the settings file is invalid', text)


@pytest.mark.parametrize('error', ['interrupted', None])
def test_missing_memory_totals_are_named_once(capsys, error):
    """With a reason the note names the gap; without one the bare line does."""
    snapshot = status_snapshot()
    snapshot = replace(snapshot, inventory={**snapshot.inventory, 'memory': {
        'state': 'unavailable', 'observed_at': None, 'data': None, 'error': error}})
    render_status(snapshot)
    named = [line for line in capsys.readouterr().out.splitlines() if 'Memory totals unavailable' in line]
    assert len(named) == 1
    assert (error in named[0]) if error else named[0].rstrip().endswith('Memory totals unavailable')


def test_a_rebuild_in_progress_shows_its_stage_and_paused_live_sync(capsys):
    import time

    snapshot = replace(status_snapshot(), live_updates={'corpus': {
        'state': 'waiting', 'waiting_for': 'index_rebuild',
        'index_rebuild': {'started_at': time.time() - 600, 'stage': 'Embedding texts',
                          'done': 1200, 'total': 4000, 'note': None},
    }})
    render_status(snapshot)
    out = ' '.join(capsys.readouterr().out.split())
    assert 'paused until the index rebuild finishes' in out
    assert 'index rebuild running' in out and 'embedding texts 1,200 of 4,000' in out
    assert 'started 10 min ago' in out
