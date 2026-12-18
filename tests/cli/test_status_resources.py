"""The compact surface retains model identities and honest measurement states."""
from __future__ import annotations

import io
import re
import sys
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from daecore import term
from daecore.cli.commands.status import render_status
from daecore.status.problems import find_problems
from tests._helpers.status import status_snapshot

_MIB = 1024**2


def _memory(*, service=1, workers=2, connections=3, gpu=None):
    """Process memory as status measures it: private RAM and peak per part."""
    count = service + workers + connections
    private = (service * 256 + (768 if workers else 0) + connections * 20) * _MIB
    return {
        'total': {'processes': count, 'private_bytes': private, 'measured_bytes': private,
                  'measured_processes': count, 'enumerated': True},
        'service': {'processes': service, 'private_bytes': 256 * _MIB * service, 'peak_bytes': 1024 * _MIB * service},
        'workers': {'processes': workers, 'private_bytes': 768 * _MIB if workers else 0,
                    'peak_bytes': 1536 * _MIB if workers else 0},
        'connections': {'processes': connections, 'private_bytes': 20 * _MIB * connections,
                        'peak_bytes': 40 * _MIB * connections},
        'gpu': gpu, 'committed_bytes': 3 * 1024 * _MIB,
    }


class _Utf8(io.StringIO):
    encoding = 'utf-8'


def _flat(snapshot, *, verbose=False):
    stream = _Utf8()
    render_status(snapshot, verbose=verbose, stream=stream)
    return ' '.join(stream.getvalue().split())


@pytest.mark.parametrize('field', ['source', 'target'])
def test_a_damaged_move_path_cannot_prevent_status_from_loading(tmp_path, monkeypatch, field):
    import json

    from daecore.daemon.relocation.state import RELOCATION_RECEIPT_NAME, publish_final_receipt
    from daecore.status.snapshot import build_status_snapshot

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    # On Windows an unrelated profile directory also prevents ~user expansion.
    monkeypatch.setenv('USERPROFILE', str(tmp_path / 'profile'))
    monkeypatch.setenv('USERNAME', 'different')
    receipt = publish_final_receipt(tmp_path, source=tmp_path / 'old', target=tmp_path,
                                    journal_id='a' * 32, payload_sha256='b' * 64)
    damaged = {**receipt.as_dict(), field: '~missing-daecore-user/home'}
    (tmp_path / RELOCATION_RECEIPT_NAME).write_bytes(json.dumps(damaged).encode())

    assert build_status_snapshot(requested_root=tmp_path).last_update is None


def test_the_folder_the_last_move_left_is_shown_until_nothing_is_left_to_say(monkeypatch):
    monkeypatch.setenv('COLUMNS', '200')
    old = {'path': 'C:/old/.daecore', 'moved_to': 'D:/Daecore', 'payload_bytes': 6 * 1024 * _MIB, 'removed': False,
           'waiting': 'a file is open in another program', 'left': [], 'more': False}

    removing = _flat(replace(status_snapshot(), old_folder=old))
    assert 'old folder C:/old/.daecore · being removed · 6.0 GiB' in removing
    assert 'waiting' not in removing
    assert 'being removed · 6.0 GiB · waiting: a file is open in another program' in _flat(
        replace(status_snapshot(), old_folder=old), verbose=True)

    left = _flat(replace(status_snapshot(), old_folder={**old, 'removed': True, 'waiting': None,
                                                        'left': ['notes.txt', 'scratch']}))
    assert "old folder C:/old/.daecore · removed, except 2 items not Daecore's: notes.txt, scratch" in left
    crowded = _flat(replace(status_snapshot(), old_folder={**old, 'removed': True, 'waiting': None,
                                                           'left': ['a', 'b'], 'more': True}))
    assert "removed, except more than 2 items not Daecore's: a, b, and more" in crowded

    assert 'old folder' not in _flat(status_snapshot())


def test_an_update_that_did_not_commit_shows_its_cause_and_fix_under_its_row(monkeypatch):
    monkeypatch.setenv('COLUMNS', '200')
    cause = 'the interrupted update was undone before it changed anything: Daecore may still be pausing'
    undone = _flat(replace(status_snapshot(), last_update={
        'status': 'failed', 'detail': cause, 'repair': 'daecore update'}))
    assert f'last update none recorded {cause} fix: daecore update' in undone
    assert 'fix:' not in _flat(replace(status_snapshot(), last_update={
        'status': 'failed-restored', 'detail': 'restored the previous version', 'repair': None}))
    assert 'fix:' not in _flat(status_snapshot())


@pytest.mark.parametrize('width', [32, 60, 100])
@pytest.mark.parametrize('encoding', ['ascii', 'utf-8'])
def test_resource_content_survives_narrow_and_plain_terminals(monkeypatch, width, encoding):
    monkeypatch.setenv('COLUMNS', str(width))
    snapshot = status_snapshot()
    snapshot = replace(snapshot, version='0.2.0',
        daemon=replace(snapshot.daemon, execution_profile={'mode': 'cpu'}, uptime_sec=3600, process_memory=_memory()),
        models=replace(snapshot.models, roles=(
            {'role': 'embedder', 'model_id': 'EmbeddingGemma', 'state': 'ready'},
            {'role': 'reranker', 'model_id': 'Ettin', 'state': 'staging'},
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
    assert 'staging' in flattened
    assert 'not yet measured' in flattened and 'not yet recorded' in flattened
    assert 'running for 1 h ' in flattened
    # Workers run outside the service process, and agent apps start the connections.
    assert 'service and workers 1.0 GiB' in flattened and '3 agent connections 60 MiB' in flattened
    assert 'total 1.1 GiB' in flattened and '6 processes' in flattened
    assert 'peak 1.0 GiB' in flattened and '2 processes' in flattened and '3 connected' in flattened
    # Committed memory is a promise, not RAM in use; JSON keeps it.
    assert 'committed' not in flattened and '3.0 GiB' not in flattened
    assert 'GPU memory' not in flattened  # a CPU profile holds none
    assert '\x1b' not in text


@pytest.mark.parametrize(('gpu', 'shown'), [
    ({'used_bytes': 1843 * _MIB, 'total_bytes': 8192 * _MIB}, 'GPU memory 1.8 GiB of 8.0 GiB'),
    ({'used_bytes': 1843 * _MIB, 'total_bytes': None}, 'GPU memory 1.8 GiB disk'),
    ({'used_bytes': None, 'total_bytes': None}, 'GPU memory not measured'),
    (None, 'GPU memory none in use'),
])
def test_resources_show_what_daecore_holds_on_a_gpu_profile(gpu, shown):
    snapshot = status_snapshot()
    snapshot = replace(snapshot, daemon=replace(snapshot.daemon, execution_profile={'mode': 'cuda'},
                                                process_memory=_memory(gpu=gpu)), resources={'disk': {
        'state': 'available', 'observed_at': '2026-10-14T00:00:00+00:00', 'unique_file_bytes': 2048,
        'allocated_bytes': 8192, 'categories': {'Models': 2048}, 'roots': [], 'issues': []}})
    text = _flat(snapshot)
    assert 'RAM 1.1 GiB total · service and workers 1.0 GiB · 3 agent connections 60 MiB' in text
    assert shown in text
    # The size of Daecore's files, not the disk blocks they occupy.
    assert 'disk 2 KiB · measured' in text and '8 KiB' not in text and 'allocated' not in text


@pytest.mark.parametrize(('memory', 'shown'), [
    (_memory(service=0, workers=0, connections=2), 'RAM service stopped · 2 agent connections 40 MiB'),
    (_memory(service=0, workers=0, connections=0), 'RAM none while Daecore is stopped'),
    (_memory(connections=0), 'RAM 1.0 GiB · no agent connections'),
])
def test_ram_counts_agent_connections_apart_from_the_service(memory, shown):
    snapshot = status_snapshot()
    assert shown in _flat(replace(snapshot, daemon=replace(snapshot.daemon, process_memory=memory)))


def test_ram_total_reports_partial_readings_without_inventing_a_peak():
    snapshot = status_snapshot()
    memory = _memory()
    memory['total'].update(private_bytes=None, measured_processes=4, measured_bytes=316 * _MIB)
    memory['workers']['private_bytes'] = None
    sample = replace(snapshot, daemon=replace(snapshot.daemon, process_memory=memory))
    assert 'RAM at least 316 MiB (incomplete)' in _flat(sample)
    details = _flat(sample, verbose=True)
    assert 'total at least 316 MiB (incomplete) · 6 processes' in details
    assert 'workers unknown' in details
    memory['total'].update(measured_processes=0, measured_bytes=0)
    assert 'RAM unknown' in _flat(sample)


@pytest.mark.parametrize(('states', 'shown'), [
    (('ready', 'unverified', 'ready'), 'compute CUDA · 3 models ready'),
    (('ready', 'staging', 'missing'), 'compute CUDA · 1 of 3 models ready · classifier missing'),
])
def test_compute_counts_the_ready_models_and_only_verbose_names_them(states, shown):
    snapshot = status_snapshot()
    roles = tuple({'role': role, 'model_id': f'daecore/{role}', 'state': state}
                  for role, state in zip(('embedder', 'reranker', 'classifier'), states, strict=True))
    snapshot = replace(snapshot, daemon=replace(snapshot.daemon, execution_profile={'mode': 'cuda'}),
                       models=replace(snapshot.models, roles=roles, detail='classifier missing'))
    plain = _flat(snapshot)
    assert shown in plain
    assert 'Local models' not in plain and 'daecore/embedder' not in plain
    assert 'daecore/embedder' in _flat(snapshot, verbose=True)


def test_compute_names_installed_models_the_running_service_reports_not_serving():
    snapshot = status_snapshot()
    roles = tuple({'role': role, 'model_id': f'daecore/{role}', 'state': 'ready'}
                  for role in ('embedder', 'reranker', 'classifier'))
    live = {'embedder': {'state': 'ready'},
            'reranker': {'state': 'degraded', 'failure': {'route': 'reranking', 'code': 'gpu_provider_failed',
                                                          'provider': 'CUDAExecutionProvider'}},
            'classifier': {'state': 'recovering', 'recovery': {'failure_code': 'gpu_worker_suspect'}}}
    snapshot = replace(snapshot, daemon=replace(snapshot.daemon, execution_profile={'mode': 'cuda'}, models=live),
                       models=replace(snapshot.models, roles=roles, detail=None))
    assert ('compute CUDA · 3 models ready · reranker degraded (gpu_provider_failed), '
            'classifier recovering (gpu_worker_suspect)') in _flat(snapshot)
    healthy = replace(snapshot, daemon=replace(snapshot.daemon, models={'embedder': {'state': 'ready'}}))
    assert _flat(healthy).count('compute CUDA · 3 models ready') == 1
    assert 'degraded' not in _flat(healthy)


@pytest.mark.parametrize(('labeling', 'shown'), [
    ({'state': 'idle', 'owed': {'inputs': 0, 'retrying': 0}}, False),
    ({'state': 'unavailable', 'detail': 'no classifier'}, False),
    ({'state': 'labeling', 'owed': {'inputs': 1, 'retrying': 0}}, True),
    ({'state': 'waiting', 'owed': {'inputs': 0, 'retrying': 2}}, True),
    ({'state': 'failed', 'detail': 'model unavailable'}, True),
])
def test_labeling_shows_only_work_that_waits_retries_or_failed(labeling, shown):
    snapshot = status_snapshot()
    text = _flat(replace(snapshot, daemon=replace(snapshot.daemon, labeling=labeling)))
    assert ('Labeling' in text) is shown
    if labeling.get('owed', {}).get('inputs') == 1:
        assert '1 text remaining' in text


@pytest.mark.parametrize('interrupted', [True, False])
def test_a_count_that_ran_out_of_time_asks_for_a_rerun_not_doctor(interrupted):
    snapshot = status_snapshot()
    memory = {'state': 'retained', 'observed_at': '2026-10-14T00:00:00+00:00', 'error': 'interrupted',
              'data': snapshot.inventory['memory']['data'], 'interrupted': interrupted}
    text = _flat(replace(snapshot, inventory={**snapshot.inventory, 'memory': memory}))
    assert 'Memory totals from ' in text and ' ago' in text
    assert ('counting took too long, run status again' in text) is interrupted
    assert ('fix: daecore doctor' in text) is not interrupted
    assert text.endswith(text[text.rindex('incomplete'):])  # the summary still says the totals are old


def test_verbose_memory_use_lists_each_part_and_its_peak():
    snapshot = status_snapshot()
    snapshot = replace(snapshot, daemon=replace(snapshot.daemon, execution_profile={'mode': 'cuda'}, process_memory=_memory(
        gpu={'used_bytes': 1843 * _MIB, 'total_bytes': None})))
    text = _flat(snapshot, verbose=True)
    assert 'service 256 MiB · peak 1.0 GiB' in text
    assert 'workers 768 MiB · peak 1.5 GiB · 2 processes · 1.8 GiB GPU memory' in text
    assert 'agent connections 60 MiB · peak 120 MiB · 3 connected' in text
    assert 'Private memory' in text and 'shared memory included' in text


@pytest.mark.parametrize(('index', 'shown'), [
    ({'generation': 7, 'last_flip': None, 'rebuild_deferred': True}, 'search index rebuild pending'),
    ({'generation': None, 'last_flip': None, 'rebuild_deferred': False}, 'search index not built yet'),
    ({'generation': 7, 'last_flip': 1_760_000_000.0, 'rebuild_deferred': False}, 'search index rebuilt '),
])
def test_verbose_service_names_its_address_search_index_and_this_workspace(index, shown):
    from daecore.status.snapshot import IndexStatus

    text = _flat(replace(status_snapshot(), index=IndexStatus(**index)), verbose=True)
    assert 'Service address 127.0.0.1:7424' in text and shown in text
    assert 'workspace here repo · enabled' in text
    assert 'Serving' not in text and 'Recent work' not in text and 'Outcomes' not in text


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
    assert f'automatic backup {term.format_when(parse_time(newest))}' in flattened
    assert 'manual backup none yet' in flattened


@pytest.mark.parametrize(('attention', 'issues', 'shown'), [
    (2, [], '▲ 2 retained files need attention — checked 1 h ago; `daecore status -v` for details'),
    (1, ['the census reached its time limit'],
     '▲ at least 1 retained file needs attention — checked 1 h ago; `daecore status -v` for details'),
    (0, ['the census reached its time limit'], '· Retained files only partly checked — 1 h ago; `daecore status -v` for details'),
    (0, [], None),
])
def test_plain_status_flags_retained_files_that_need_attention(tmp_path, monkeypatch, attention, issues, shown):
    from daecore import time_utils
    from daecore.artifact_observation import ArtifactObservation, ArtifactSize

    # The list is an hour old, so the line says when it was checked.
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 10, 27, 13, 0, tzinfo=UTC))

    def artifact(name, **changes):
        return ArtifactObservation(**{
            'path': str(tmp_path / name), 'owner': 'runtimes', 'role': 'retained_runtime', 'identity': name,
            'purpose': 'Executable environment', 'compatibility_reason': 'Schema mismatch.',
            'retention_reason': 'Kept for rollback.', 'next_action': 'None.',
            'size': ArtifactSize(logical=1 << 20, unique=1 << 20), **changes}).as_dict()

    items = [*(artifact(f'old-{number}', compatibility='incompatible') for number in range(attention)),
             artifact('current', role='active_runtime')]
    snapshot = replace(status_snapshot(), resources={'artifacts': {
        'state': 'available', 'observed_at': '2026-10-27T12:00:00+00:00', 'items': items, 'issues': issues}})
    plain = _flat(snapshot)
    if shown is None:
        assert 'retained file' not in plain.lower()
    else:
        assert shown in plain
    # Verbose output lists the files themselves instead.
    assert 'attention — daecore status -v' not in _flat(snapshot, verbose=True)


@pytest.mark.parametrize(('artifacts', 'shown'), [
    ({'state': 'available', 'observed_at': '2026-10-14T00:00:00+00:00', 'items': [], 'issues': []}, 'none yet'),
    ({'state': 'unavailable', 'detail': 'Not yet measured by Daecore.'}, 'not yet checked'),
    ({'state': 'unavailable', 'detail': 'invalid artifact observation'}, 'unavailable'),
])
def test_automatic_backup_says_none_only_once_the_backups_were_read(artifacts, shown):
    assert f'automatic backup {shown} ' in _flat(replace(status_snapshot(), resources={'artifacts': artifacts}))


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
def test_failed_calls_are_a_historical_alert_whose_error_code_only_verbose_shows(errors, code, capsys):
    snapshot = replace(status_snapshot(), tool_usage={
        'state': 'available', 'started_at': 1700000000, 'coverage': 'Recorded MCP calls only.',
        'recent': {'calls': 3, 'tools': 2, 'complete_window': True, 'errors': errors,
                   'error_groups': [{'tool': 'inspect', 'code': code, 'calls': errors}] if errors else [],
                   'errors_omitted': 0},
        'all_time': {'calls': 3, 'duration_ms': 30.0, 'by_tool': [], 'by_agent': [],
                     'by_outcome': [{'name': 'error', 'calls': errors}]},
    })
    render_status(snapshot)
    text = ' '.join(capsys.readouterr().out.split())
    assert ('Agent tool errors in the last 24 hours' in text) == bool(errors)
    if errors:
        assert f"{errors} failed call{'s' if errors != 1 else ''}" in text
        assert f"inspect · {errors} call" in text and 'rate_limited' not in text
        render_status(snapshot, verbose=True)
        detailed = ' '.join(capsys.readouterr().out.split())
        assert f"inspect: {code or 'no error code recorded'} · {errors} call" in detailed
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
    assert '8 failed calls' in text and 'inspect · 6 calls' in text
    assert '2 more failed calls (details omitted)' in text


@pytest.mark.parametrize(('outcomes', 'total'), [
    ({'served': 14}, 'total 14 calls since '),
    ({'served': 9, 'error': 2, 'refused': 3}, ' · 2 errors · 3 refused'),
])
def test_verbose_ranks_tools_busiest_first_and_totals_errors_and_refusals(outcomes, total, capsys):
    snapshot = status_snapshot()
    rows = [{'name': name, 'calls': calls, 'duration_ms': 2500.0 * calls} for name, calls in
            (('annotate_memory', 3), ('browse', 1), ('inspect', 3), ('recall', 7))]
    snapshot = replace(snapshot, tool_usage={
        'state': 'available', 'started_at': 1700000000, 'coverage': 'Recorded MCP calls only.',
        'recent': {'calls': 0, 'tools': 0, 'complete_window': True},
        'all_time': {'calls': 14, 'duration_ms': 35000.0, 'by_tool': rows, 'by_agent': rows,
                     'by_outcome': [{'name': name, 'calls': calls} for name, calls in outcomes.items()]},
    })
    render_status(snapshot, verbose=True)
    lines = [' '.join(line.split()) for line in capsys.readouterr().out.splitlines()]
    tools = [line for line in lines if line.endswith('2.5s avg.')]
    # The read keeps name order; the screen ranks by calls, equal counts by name.
    assert [line.split()[0] for line in tools] == ['recall', 'annotate_memory', 'inspect', 'browse']
    assert any(line.startswith('total 14 calls since ') and total in line for line in lines)
    assert 'Outcomes' not in lines


@pytest.mark.parametrize(('providers', 'expected'), [
    (('CUDAExecutionProvider', 'CUDAExecutionProvider'), 'on GPU (CUDA)'),
    (('CUDAExecutionProvider', 'CPUExecutionProvider'), 'corpus on GPU (CUDA); queries on CPU'),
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


@pytest.mark.parametrize('names,shown', [(('devin', 'rmcp'), True), (('rmcp',), False), (('devin',), False)])
def test_agent_apps_explains_devin_and_rmcp_only_when_both_appear(names, shown, capsys):
    rows = [{'name': name, 'calls': 2, 'duration_ms': 10.0} for name in names]
    snapshot = replace(status_snapshot(), tool_usage={
        'state': 'available', 'started_at': 1700000000, 'coverage': 'Recorded MCP calls only.',
        'recent': {'calls': 0, 'tools': 0, 'complete_window': True},
        'all_time': {'calls': 2, 'duration_ms': 10.0, 'by_tool': rows, 'by_agent': rows, 'by_outcome': []},
    })
    render_status(snapshot, verbose=True)
    assert ('Both devin and rmcp are Devin CLI' in capsys.readouterr().out) is shown


def test_verbose_names_where_the_classifier_labels(capsys):
    snapshot = status_snapshot()
    snapshot = replace(snapshot, models=replace(snapshot.models, roles=(
        {'role': 'classifier', 'model_id': 'GLiClass', 'state': 'ready'},)),
        daemon=replace(snapshot.daemon, execution_profile={
            'mode': 'cuda', 'roles': {'bulk_classification': {'provider': 'CUDAExecutionProvider'}}}))
    render_status(snapshot, verbose=True)
    row = next(line for line in capsys.readouterr().out.splitlines() if 'GLiClass' in line)
    assert row.endswith('ready · on GPU (CUDA)')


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


def test_status_keeps_the_last_disk_total_and_labels_the_partial_breakdown():
    disk = {'state': 'partial', 'observed_at': '2026-10-14T12:00:00+00:00', 'unique_file_bytes': 5,
            'last_complete': {'observed_at': '2026-10-13T12:00:00+00:00', 'unique_file_bytes': 2048},
            'categories': {'Models': 5}, 'issues': ['measurement budget exhausted in Models']}
    shown = _flat(replace(status_snapshot(), resources={'disk': disk}), verbose=True)
    assert '2 KiB · last complete' in shown and 'measuring again' in shown
    assert 'Disk use so far' in shown and 'Measuring disk use in the background' in shown
    assert 'Disk measurement incomplete' not in shown


@pytest.mark.parametrize(('state', 'stored'), [('available', 'disk 2 KiB · measured'),
                                               ('partial', 'disk at least 2 KiB (incomplete) · measured')])
def test_verbose_tool_use_opens_with_a_bold_total_and_disk_use_lists_its_parts(monkeypatch, state, stored):
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('FORCE_COLOR', '1')
    rows = [{'name': 'recall', 'calls': 14, 'duration_ms': 1400.0}]
    snapshot = replace(status_snapshot(), daecore_home='/home/a/.daecore', resources={'disk': {
        'state': state, 'observed_at': '2026-10-14T00:00:00+00:00', 'unique_file_bytes': 2048,
        'categories': {'Models': 1536, 'Memory': 512}, 'roots': ['/home/a/.daecore'], 'issues': []}},
        tool_usage={'state': 'available', 'started_at': 1700000000, 'coverage': 'Recorded MCP calls only.',
                    'recent': {'calls': 0, 'tools': 0, 'complete_window': True},
                    'all_time': {'calls': 14, 'duration_ms': 1400.0, 'by_tool': rows, 'by_outcome': rows,
                                 'by_agent': rows}})
    stream = _Utf8()
    render_status(snapshot, verbose=True, stream=stream)
    lines = stream.getvalue().splitlines()
    plain = [' '.join(re.sub(r'\x1b\[[0-9;]*m', '', line).split()) for line in lines]
    # The Resources row carries the whole; Disk use lists its parts, largest first.
    assert any(line.startswith(stored) for line in plain)
    disk = plain.index('Disk use') + 1
    assert plain[disk:disk + 2] == ['Models 2 KiB', 'Memory 512 B']
    first = next(index for index, line in enumerate(plain) if line.startswith('MCP tool use')) + 1
    assert plain[first].startswith('total 14 calls since ')
    # A bold label and value set the whole apart from its dim parts.
    assert re.search(r'\x1b\[1m\s*total\s*\x1b\[0m\x1b\[1m', lines[first])
    assert '\x1b[1m' not in lines[first + 1]


@pytest.mark.parametrize(('scope', 'runtime', 'daemon', 'expected'), [
    ({}, {}, {}, 'online'),
    ({'user_disabled': True}, {}, {}, 'disabled'),
    ({'user_sentinel_state': 'unavailable'}, {}, {}, 'scope unavailable'),
    ({}, {'state': 'broken', 'repair_needed': True}, {}, 'runtime repair required'),
    ({}, {}, {'locked': True}, 'locked'),
    ({}, {}, {'state': 'stopped'}, 'stopped'),
    ({}, {}, {'recall_ready': False}, 'recall warming'),
    ({}, {}, {'readiness': {'phase': 'ready', 'posture': 'model-free'}}, 'setup not finished'),
    ({}, {'state': 'draining'}, {}, 'draining'),
    ({}, {'state': 'starting'}, {'state': 'stopped'}, 'starting'),
    ({}, {'state': 'orphan'}, {'state': 'stopped'}, 'runtime ownership unresolved'),
    ({}, {'state': 'down'}, {}, 'service running'),
])
def test_compact_state_preserves_exceptional_states(scope, runtime, daemon, expected, capsys):
    snapshot = status_snapshot()
    snapshot = replace(snapshot, workspace=replace(snapshot.workspace, **scope),
                       runtime=replace(snapshot.runtime, **runtime), daemon=replace(snapshot.daemon, **daemon))
    render_status(replace(snapshot, degradation=find_problems(snapshot, ())))
    rendered = capsys.readouterr().out
    assert expected in rendered
    assert 'runtime  up' not in rendered and 'scope  enabled' not in rendered


def test_status_names_the_uninstall_block_before_a_leftover_process_record(capsys):
    """After a reboot the block leaves a stale process record behind; the block is the cause to name."""
    snapshot = status_snapshot()
    snapshot = replace(
        snapshot, runtime=replace(snapshot.runtime, state='orphan'), daemon=replace(snapshot.daemon, state='stopped'),
        startup_block={'status': 'uninstalled',
                       'detail': 'Daecore is uninstalled; run `daecore setup` to install it again.'},
    )
    render_status(replace(snapshot, degradation=find_problems(snapshot, ())))
    rendered = capsys.readouterr().out
    assert 'startup blocked by an uninstall' in rendered
    assert 'runtime ownership unresolved' not in rendered
    assert 'run `daecore setup` to install it again' in rendered


@pytest.mark.parametrize('waiting', [True, False])
def test_status_says_what_a_warming_service_waits_for(waiting, capsys):
    snapshot = status_snapshot()
    readiness = ({'phase': 'warming', 'posture': None, 'detail': 'not enough free memory: needs 1,186 MiB, 325 MiB free'}
                 if waiting else {'phase': 'ready', 'posture': 'full', 'detail': None})
    render_status(replace(snapshot, daemon=replace(snapshot.daemon, readiness=readiness, recall_ready=not waiting)))
    rendered = capsys.readouterr().out
    if waiting:
        assert 'recall warming' in rendered
        assert re.search(r'warming\s+not enough free memory: needs 1,186 MiB, 325 MiB free', rendered)
    else:
        assert 'not enough free memory' not in rendered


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


def test_status_names_the_agent_memory_failures_the_service_observed(capsys):
    reason = 'MEMORY.md: unreadable text'
    render_status(replace(status_snapshot(), live_updates={'native_memory': {
        'state': 'active', 'failures': [reason], 'failure_count': 4,
    }}))
    out = ' '.join(capsys.readouterr().out.split())
    assert 'Agent memory sync failed' in out and reason in out
    assert '3 more not shown' in out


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
    assert 'workspace files embedding texts 1,200 of 4,000' in out
    assert 'started 10 min ago' in out


def test_background_indexing_shows_the_workspace_phase_and_file_the_live_row_shows(capsys):
    import time

    dot = term.glyph('·', sys.stdout)
    rebuild = {'started_at': time.time() - 180, 'stage': 'Indexing files', 'done': 14, 'total': 32, 'note': None,
               'tally': None, 'place': 'docs/install.md', 'heading': ['Handbook', 'workspace 1 of 2']}
    render_status(replace(status_snapshot(), live_updates={'corpus': {'index_rebuild': rebuild}}))
    out = ' '.join(capsys.readouterr().out.split())
    assert (f'workspace files Handbook {dot} workspace 1 of 2 {dot} indexing files 14 of 32 {dot} '
            f'docs/install.md {dot} started 3 min ago') in out

    counting = {**rebuild, 'stage': 'Finding files', 'done': 184, 'total': None, 'tally': 'found', 'place': 'docs/'}
    render_status(replace(status_snapshot(), live_updates={'corpus': {'index_rebuild': counting}}))
    assert f'finding files {dot} 184 found {dot} docs/' in ' '.join(capsys.readouterr().out.split())

    started = {'started_at': time.time() - 60, 'stage': None, 'done': None, 'total': None, 'note': None}
    render_status(replace(status_snapshot(), live_updates={'corpus': {'index_rebuild': started}}))
    assert f'workspace files running {dot} started' in ' '.join(capsys.readouterr().out.split())
