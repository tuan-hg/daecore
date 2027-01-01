"""Health reads current persisted facts without constructing serving resources."""
from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.health_readiness import HEALTH_READINESS_META_KEY
from daecore.inference import profile
from daecore.inference.profile import FLOOR_PROFILE, ActiveProfile
from daecore.memory.store import MemoryStore
from daecore.server.lifecycle import get_context
from daecore.server.tools.health import TELEMETRY, health
from daecore.storage.index import chunk_projection, connections, metadata, pointer, profiles
from daecore.storage.index.model_policy import EMBED_DIM
from tests._helpers.serving_index import create_index
from tests._server_test_helpers import _BASIC_TOML, configured_server


def _served(result):
    return json.loads('\n'.join(item.text for item in result.content if getattr(item, 'text', None)))


def surfaces(**arguments):
    result = health(**arguments)
    return _served(result), result.meta[HEALTH_READINESS_META_KEY]


@pytest.fixture
def configured(tmp_path, monkeypatch):
    configured_server(_BASIC_TOML)
    config = get_context().config()
    with closing(MemoryStore(config)) as store:
        assert not store.has_records()
    monkeypatch.setattr(profile, 'active_profile', lambda: ActiveProfile(profile.profile_for_mode('cuda'), 'record', None, None))
    monkeypatch.setattr('daecore.retrieval.prefix_selection.calibration_status', lambda: {'status': 'loaded'})
    return config


@pytest.fixture
def indexed(configured, monkeypatch):
    # A current generation, as a build publishes it under the configured profile,
    # served by a query model that has completed its first inference.
    create_index(configured.index_path)
    monkeypatch.setattr(get_context()._model_residency, 'query_serving', lambda: (True, None))
    return configured


def test_health_shows_its_index_and_fault_times_in_the_request_calendar(indexed, monkeypatch):
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone
    from daecore.observability import rolling

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    with closing(connections.open_db(indexed.index_path)) as conn:
        metadata.set_meta(conn, 'indexed_at', '1700000000')
        conn.commit()
    monkeypatch.setattr(rolling.time, 'time', lambda: 1700000600.5)
    rolling.FAULTS.record('provider_fault')
    packet, _readiness = surfaces(include=['telemetry'])
    # Stored as epoch seconds; shown to the second with the offset then in force.
    assert packet['index']['indexed_at'] == '2023-11-14T17:13:20-05:00'
    assert packet['faults']['last_at'] == '2023-11-14T17:23:20-05:00'


@pytest.mark.parametrize('provenance', ['unconfigured', 'pending-candidate', 'corrupt'])
def test_profile_provenance_is_not_confused_with_a_provider_fault(indexed, monkeypatch, provenance):
    monkeypatch.setattr(profile, 'active_profile', lambda: ActiveProfile(FLOOR_PROFILE, provenance, None, 'Profile provenance detail'))
    packet, _ = surfaces()
    codes = {notice['code'] for notice in packet.get('notices', [])}
    assert ('execution_profile_degraded' in codes) is (provenance == 'corrupt')


@pytest.mark.parametrize('state', ['live_fault', 'recent_fault'])
def test_reranker_distinguishes_live_faults_from_recent_failures(indexed, monkeypatch, state):
    from daecore.observability.rolling import health_windows

    windows = health_windows()
    windows['rerank_attempts']['objective']['breached'] = state != 'live_fault'
    monkeypatch.setattr('daecore.observability.rolling.health_windows', lambda: windows)
    if state == 'live_fault':
        monkeypatch.setattr(get_context(), 'rerank_degradation', lambda: SimpleNamespace(code='rerank_circuit_open', message='Reranking temporarily unavailable'))
    packet, _ = surfaces()
    assert packet['models']['reranker']['state'] == {
        'live_fault': 'degraded', 'recent_fault': 'recent_degradation',
    }[state]
    if state == 'live_fault':
        assert 'rerank_circuit_open' in {notice['code'] for notice in packet['notices']}


def _failure(model):
    """A model's standing failure without its times, once it says when the failure happened."""
    failure = dict(model['failure'])
    assert failure.pop('at')
    failure.pop('last_success_at', None)
    return failure


def _worker_fault(code='gpu_worker_suspect', generation=1):
    from daecore.inference.failures import AcceleratorError, FailureEvidence

    return AcceleratorError(code, provider='CUDAExecutionProvider', operation='run_session',
                            evidence=FailureEvidence(scope='worker', worker_generation=generation,
                                                     attempt_id=f'attempt-{generation}', recovery='unresolved'))


@pytest.mark.parametrize('stage', ['resident', 'construction'])
def test_a_query_embedder_failing_now_is_not_reported_ready(indexed, monkeypatch, stage):
    from daecore.server.reads.degradation import CORPUS_EMBEDDER_UNAVAILABLE, embed_query_or_degrade

    fault = _worker_fault()

    def refuse(*_args, **_kwargs):
        raise fault

    # A resident model failing, or one its worker will not build while it waits to recover.
    if stage == 'resident':
        monkeypatch.setattr(get_context(), 'embed', refuse)
    else:
        monkeypatch.setattr(get_context()._model_residency, 'query_model', refuse)
    assert embed_query_or_degrade('query')[1] == CORPUS_EMBEDDER_UNAVAILABLE
    packet, _ = surfaces()
    embedder = packet['models']['embedder']
    assert embedder['state'] == 'degraded' and packet['outcome'] == 'degraded'
    assert _failure(embedder) == {'route': 'query_embedding', 'code': 'gpu_worker_suspect',
                                  'provider': 'CUDAExecutionProvider'}
    assert 'gpu_worker_suspect' in {notice['code'] for notice in packet['notices']}


def test_a_late_success_from_an_older_worker_generation_cannot_clear_a_newer_failure(indexed):
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH

    ROLE_HEALTH.failed(ModelRole.RERANKING, _worker_fault(generation=2), provider='CUDAExecutionProvider')
    assert not ROLE_HEALTH.succeeded(ModelRole.RERANKING, 'CUDAExecutionProvider', session=('old', 1))
    evidence = ROLE_HEALTH.evidence(ModelRole.RERANKING)
    assert evidence.failure_on('CUDAExecutionProvider') is not None and evidence.success is None
    # Proof from the generation that failed, or a later one, clears it.
    assert ROLE_HEALTH.succeeded(ModelRole.RERANKING, 'CUDAExecutionProvider', session=('new', 2))
    assert ROLE_HEALTH.evidence(ModelRole.RERANKING).failure_on('CUDAExecutionProvider') is None


def test_only_real_inference_on_the_failed_route_clears_its_failure(indexed, monkeypatch):
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH
    from daecore.server.reads.degradation import embed_query_or_degrade

    def refuse(_query):
        raise _worker_fault()

    monkeypatch.setattr(get_context(), 'embed', refuse)
    embed_query_or_degrade('query')
    # A compatible CPU route serving meanwhile does not show the GPU recovered.
    ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, 'CPUExecutionProvider')
    packet, _ = surfaces()
    embedder = packet['models']['embedder']
    assert embedder['state'] == 'degraded'
    assert embedder['serving'] == {'query_embedding': 'CPUExecutionProvider'}
    # Beside the failure: when the route last served, here on the CPU.
    assert embedder['failure']['last_success_at']
    ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, 'CUDAExecutionProvider')
    packet, _ = surfaces()
    embedder = packet['models']['embedder']
    # Serving on its configured route again, the model shows no departure from it.
    assert embedder['state'] == 'ready' and not {'failure', 'serving'} & embedder.keys()


@pytest.mark.parametrize('code', ['gpu_queue_timeout', 'gpu_request_deadline', 'gpu_availability_timeout'])
def test_a_request_that_ran_out_of_its_own_time_leaves_its_model_ready(indexed, code):
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH

    ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, 'CUDAExecutionProvider')
    spent = AcceleratorError(code, provider='CUDAExecutionProvider')
    assert ROLE_HEALTH.failed(ModelRole.QUERY_EMBEDDING, spent, provider='CUDAExecutionProvider') is False
    embedder = surfaces()[0]['models']['embedder']
    assert embedder['state'] == 'ready' and 'failure' not in embedder


def _recovery_owner(monkeypatch, clock):
    """The worker's real recovery owner, read through the accessor health uses."""
    from daecore.inference.sessions import model_worker
    from daecore.inference.sessions._recovery import WorkerRecovery

    recovery = WorkerRecovery(SimpleNamespace(generation=1, generation_is_live=lambda generation: generation == 1),
                              clock=clock)
    monkeypatch.setattr(model_worker, 'recovery_snapshot',
                        lambda _provider, model=None: recovery.snapshot(model))
    return recovery


def test_an_unresolved_worker_fault_degrades_every_model_routed_to_that_worker(indexed, monkeypatch):
    recovery = _recovery_owner(monkeypatch, clock=lambda: 100.)
    # Background work met the fault; no recall has run since.
    recovery.observe_failure(_worker_fault('gpu_context_failed'))
    packet, _ = surfaces()
    for name in ('embedder', 'reranker'):
        model = packet['models'][name]
        assert model['state'] == 'degraded'
        # The next use may retry, which its phase says without a wait of 0 ms.
        assert model['recovery'] == {'worker': 'gpu', 'scope': 'worker', 'phase': 'next_use',
                                     'failure_code': 'gpu_context_failed', 'failed_recoveries': 0}
    assert packet['outcome'] == 'degraded'


@pytest.mark.parametrize('fallback_ranked', [False, True], ids=['alone', 'cpu-fallback-ranked'])
def test_a_model_waiting_out_its_own_fault_reports_that_wait_alone(indexed, monkeypatch, fallback_ranked):
    """A model whose fresh session failed waits on its own; the worker and the
    models it still serves stay ready. A CPU fallback that ranks meanwhile, from
    its own model file, does not hide that wait."""
    from daecore.inference.failures import AcceleratorError, FailureEvidence
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH

    recovery = _recovery_owner(monkeypatch, clock=lambda: 100.)
    model = 'reranker.onnx'

    def session_fault(attempt):
        return AcceleratorError('gpu_provider_failed', provider='CUDAExecutionProvider', operation='run_session',
                                evidence=FailureEvidence(worker_generation=1, session_id=attempt,
                                                         attempt_id=attempt))

    fault = recovery.observe_failure(session_fault('first'), model=model)

    def replacement_fails(_fault):
        raise session_fault('replacement')

    with pytest.raises(AcceleratorError):
        recovery.attempt(fault, replacement_fails, model=model)
    ROLE_HEALTH.failed(ModelRole.RERANKING, fault, provider='CUDAExecutionProvider', model=model)
    if fallback_ranked:
        ROLE_HEALTH.succeeded(ModelRole.RERANKING, 'CPUExecutionProvider', model='reranker-cpu.onnx',
                              realization='cpu-fp32')
    packet, _ = surfaces()
    reranker = packet['models']['reranker']
    assert reranker['state'] == 'degraded'
    assert _failure(reranker) == {'route': 'reranking', 'code': 'gpu_provider_failed',
                                  'provider': 'CUDAExecutionProvider'}
    # The route's latest success, here the CPU fallback's, shows beside the failure.
    assert ('last_success_at' in reranker['failure']) is fallback_ranked
    assert reranker['recovery'] == {'worker': 'gpu', 'scope': 'model', 'phase': 'waiting',
                                    'failure_code': 'gpu_provider_failed', 'failed_recoveries': 1,
                                    'retry_after_ms': 2000}
    assert packet['models']['embedder']['state'] == 'ready' and 'recovery' not in packet['models']['embedder']


def test_each_route_reads_the_worker_that_runs_it(indexed, monkeypatch):
    """A route that served on CPU reads the CPU worker, whose fault is worded for
    CPU work; a model whose routes all run on the GPU worker stays ready."""
    from daecore.inference.failures import AcceleratorError, FailureEvidence
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH
    from daecore.inference.sessions import model_worker
    from daecore.inference.sessions._recovery import WorkerRecovery

    def owner():
        return WorkerRecovery(SimpleNamespace(generation=1, generation_is_live=lambda generation: generation == 1),
                              clock=lambda: 100.)

    gpu, cpu = owner(), owner()
    monkeypatch.setattr(model_worker, 'recovery_snapshot', lambda provider, model=None: (
        cpu if provider == 'CPUExecutionProvider' else gpu).snapshot(model))
    # The query embedder served on its CPU route, whose worker then failed.
    ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, 'CPUExecutionProvider')
    cpu.observe_failure(AcceleratorError(
        'gpu_execution_timeout', provider='CPUExecutionProvider', operation='run_session',
        evidence=FailureEvidence(scope='worker', worker_generation=1, attempt_id='attempt-1')))
    packet, _ = surfaces()
    embedder = packet['models']['embedder']
    assert embedder['state'] == 'degraded'
    assert (embedder['recovery']['worker'], embedder['recovery']['scope'], embedder['recovery']['failure_code']) == (
        'cpu', 'worker', 'gpu_execution_timeout')
    assert packet['models']['reranker']['state'] == 'ready'
    message = next(notice['message'] for notice in packet['notices'] if notice['code'] == 'gpu_execution_timeout')
    assert message.startswith('The model worker exceeded its execution deadline.') and 'GPU' not in message


@pytest.fixture
def measured(indexed, monkeypatch):
    # Complete the real count before comparing two replies for the same observation.
    monkeypatch.setattr(get_context(), 'run_background', lambda name, task: task() is None)
    return indexed


def test_the_operator_figures_appear_only_on_request_while_their_notices_always_do(measured, monkeypatch):
    from daecore.observability.rolling import health_windows

    windows = health_windows()
    windows['rerank_attempts']['objective']['breached'] = True
    monkeypatch.setattr('daecore.observability.rolling.health_windows', lambda: windows)
    from daecore.memory.code_references import support

    reads, upkeep = [], support.read_names_upkeep
    monkeypatch.setattr(support, 'read_names_upkeep',
                        lambda *args, **kwargs: reads.append('names') or upkeep(*args, **kwargs))
    default, _ = surfaces()
    full, _ = surfaces(include=['telemetry'])
    assert not set(TELEMETRY) & default.keys()
    assert {'storage', 'capacity', 'index', 'recall_returns'} <= full.keys() <= {*default, *TELEMETRY}
    # The names figures come from a pass over every memory, so only a request for them reads it. Nothing
    # awaits a check and no check was inconclusive, so they leave the reply.
    assert reads == ['names'] and 'code_references' not in full
    assert {key: value for key, value in full.items() if key not in (*TELEMETRY, 'duration_ms')} == {
        key: value for key, value in default.items() if key != 'duration_ms'}
    # A problem the figures reveal is still named without them.
    assert 'rerank_degradation_objective_breached' in {notice['code'] for notice in default['notices']}


def test_health_reports_the_services_agent_memory_failure_count_without_private_details(measured, monkeypatch):
    from daecore.server.watch.native_sync import NativeSync

    before, readiness = surfaces()
    assert 'native_memory_sync_failed' not in {notice['code'] for notice in before.get('notices', ())}
    monkeypatch.setattr(NativeSync, 'sync_failures', lambda self: (['private-folder/note.md: private detail'], 7))
    packet, after = surfaces()
    notice = next(notice for notice in packet['notices'] if notice['code'] == 'native_memory_sync_failed')
    assert notice['count'] == 7 and notice['action'] == 'Run daecore doctor.'
    assert packet['outcome'] == 'degraded' and readiness == after
    assert 'private-folder' not in json.dumps(packet) and 'private detail' not in json.dumps(packet)


def test_searches_that_keep_running_out_of_time_make_health_degraded(measured):
    from daecore.observability import rolling

    rolling.record_search_timeout({'reranking_ms': 29_000.0})
    packet, _ = surfaces()
    assert 'search_timeouts_repeating' not in {notice['code'] for notice in packet.get('notices', ())}
    rolling.record_search_timeout({'reranking_ms': 29_000.0})
    packet, _ = surfaces()
    notice = next(notice for notice in packet['notices'] if notice['code'] == 'search_timeouts_repeating')
    assert notice == {'code': 'search_timeouts_repeating', 'action': 'Run daecore doctor.',
                      'message': '2 searches in a row ran out of time in the last 30 minutes, the last spending '
                                 'most of its time reranking.'}
    assert packet['outcome'] == 'degraded'


def test_telemetry_shows_whole_milliseconds_and_leaves_out_what_rounds_to_zero(indexed, monkeypatch):
    from daecore.observability import rolling

    monkeypatch.setattr(get_context(), 'run_background', lambda name, task: task() is None)
    for window in ('MCP_CALLS', 'RECALLS', 'RERANK_ATTEMPTS', 'WRITE_ATTRIBUTIONS', 'BACKGROUND_MODEL_HOLDS',
                   'STORE_LEASE_HOLDS'):
        monkeypatch.setattr(rolling, window, rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    idle = dict.fromkeys(('worker_wait_ms', 'reader_wait_ms', 'model_queue_wait_ms', 'query_embedding_ms',
                          'search_ms', 'reranking_ms', 'reply_ms', 'other_ms'), 0.)
    # A recall that ran its stages, one of them under half a millisecond, and a refused note that ran none.
    rolling.record_mcp_call('recall', 'completed', 120., stages={
        **idle, 'worker_wait_ms': .2, 'query_embedding_ms': 40.4, 'search_ms': 30.6, 'reranking_ms': 45.6,
        'reply_ms': 1.2, 'other_ms': 2.1})
    rolling.record_mcp_call('annotate_memory', 'refused:invalid_request', 9., stages={
        **idle, 'reply_ms': .4, 'other_ms': 8.6})
    rolling.record_recall(state='degraded', selection='unconfirmed', depth=20, duration_ms=110.,
                          stages={'dense_ms': 50.2, 'lexical_ms': .3, 'rerank_ms': 45.})
    rolling.record_rerank_attempt('served', 40.)
    rolling.record_rerank_attempt('timeout', 2000.)
    rolling.record_write_attribution('claude-code', 'caller_declared')
    rolling.record_background_model_hold('CUDAExecutionProvider', 'run_session', .0723, outcome='completed')
    rolling.record_background_model_hold('CUDAExecutionProvider', 'run_session', None, outcome='completed')
    rolling.record_store_lease_hold('canonical checkpoint', .0004)
    rolling.record_store_lease_hold('mcp remember', .0714)
    packet, _ = surfaces(include=['telemetry'])
    assert packet['performance'] == {
        'mcp_calls': {
            'count': 2, 'p50_ms': 9, 'p95_ms': 120, 'by_tool': {'annotate_memory': 1, 'recall': 1},
            'by_outcome': {'refused:invalid_request': 1},
            'stages_by_tool': {
                'annotate_memory': {'other': {'p50_ms': 9, 'p95_ms': 9}},
                'recall': {'query_embedding': {'p50_ms': 40, 'p95_ms': 40}, 'search': {'p50_ms': 31, 'p95_ms': 31},
                           'reranking': {'p50_ms': 46, 'p95_ms': 46}, 'reply': {'p50_ms': 1, 'p95_ms': 1},
                           'other': {'p50_ms': 2, 'p95_ms': 2}}}},
        'recalls': {'count': 1, 'p50_ms': 110, 'p95_ms': 110, 'by_state': {'degraded': 1},
                    'by_selection': {'unconfirmed': 1},
                    'stages': {'dense': {'p50_ms': 50, 'p95_ms': 50}, 'rerank': {'p50_ms': 45, 'p95_ms': 45}}},
        'rerank_attempts': {'degraded': 1, 'by_outcome': {'timeout': 1}},
        'write_attribution': {'count': 1, 'by_client': {'claude-code': {'caller_declared': 1}}},
        'background_model_holds': {'CUDAExecutionProvider': {
            'run_session': {'count': 2, 'p50_ms': 72, 'p95_ms': 72, 'max_ms': 72, 'unmeasured': 1}}},
        'store_lease_holds': {'count': 2, 'p95_ms': 71, 'by_operation': {'canonical checkpoint': 1, 'mcp remember': 1},
                              'longest_ms': {'mcp remember': 71}},
    }
    # The reranker attempt that timed out is the window's one fault.
    assert packet['faults'].keys() == {'by_kind', 'last_at'} and packet['faults']['by_kind'] == {'rerank:timeout': 1}


@pytest.mark.parametrize('blocked', [False, True])
def test_capacity_reports_what_the_searcher_measured(indexed, monkeypatch, blocked):
    observation = {'working_set_bytes': 1000, 'peak_working_set_bytes': 1200, 'capacity_bytes': 5000,
                   'budget_misses': 2 if blocked else 0, 'blocked': blocked}
    monkeypatch.setattr(get_context(), 'search_capacity', lambda: observation)
    packet, _ = surfaces(include=['telemetry'])
    assert packet['capacity'] == {'state': 'blocked' if blocked else 'within_budget', 'capacity_bytes': 5000,
                                  'working_set_bytes': 1000, 'peak_working_set_bytes': 1200,
                                  **({'budget_misses': 2} if blocked else {})}
    # A blocked search is a problem, so it is named without telemetry too.
    assert ('capacity_blocked' in {notice['code'] for notice in surfaces()[0].get('notices', ())}) is blocked


def test_health_names_a_breach_that_is_refusing_reads(indexed):
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.paths import home

    healthy, _ = surfaces()
    assert 'breach_active' not in {notice['code'] for notice in healthy.get('notices', ())}

    BreachWatcher(home()).record_page_integrity_failure('storage_breach_detected')
    refused, _ = surfaces()

    assert refused['outcome'] == 'unavailable'
    assert 'breach_active' in {notice['code'] for notice in refused['notices']}


def test_during_a_breach_health_reads_nothing_and_names_each_queue_it_could_not_read(indexed, monkeypatch):
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.paths import home

    BreachWatcher(home()).record_page_integrity_failure('storage_breach_detected')

    def refused(*_args, **_kwargs):
        raise AssertionError('health read memory or documents during a breach')

    monkeypatch.setattr(profiles, 'read_index_profile', refused)
    monkeypatch.setattr(get_context(), 'inspection_store', refused)
    packet, readiness = surfaces(include=['citations', 'code_references', 'telemetry'])

    codes = [notice['code'] for notice in packet['notices']]
    assert packet['outcome'] == 'unavailable' and codes[0] == 'breach_active'
    assert sorted(codes[1:]) == ['citation_queue_unavailable', 'code_reference_queue_unavailable']
    assert 'citations' not in packet and 'code_references' not in packet and 'next' not in packet
    assert (readiness['memory'], readiness['index']) == ('unavailable', 'unavailable')


def test_health_measures_the_resolved_index_volume(indexed, tmp_path, monkeypatch):
    current = replace(profiles.read_index_profile(indexed.index_path), resolved_index_path=tmp_path / 'mounted-volume' / 'generation.enc')
    monkeypatch.setattr(profiles, 'read_index_profile', lambda _path: current)
    probes = []
    monkeypatch.setattr('shutil.disk_usage', lambda path: (probes.append(path) or SimpleNamespace(free=12, total=34)))
    packet, _ = surfaces(include=['telemetry'])
    assert probes == [current.resolved_index_path.parent.resolve()]
    assert packet['storage'] == {'free_bytes': 12, 'total_bytes': 34}


def test_health_keeps_old_schema_diagnostics_but_refuses_install_readiness(indexed):
    from tests._helpers.chunks import make_chunk, project_chunks

    with closing(connections.open_db(indexed.index_path)) as conn:
        chunk = project_chunks([make_chunk('Corpus evidence', source='docs', source_path='docs/a.md', section_path='A',
                                           workspace_id='ws-test')], source_name='docs')[0]
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.] + [0.] * (EMBED_DIM - 1), now_epoch=1)
        metadata.set_meta(conn, 'schema_version', '1')
        conn.commit()
    packet, readiness = surfaces(include=['telemetry'])
    # The old layout still reads, and the reply says it must be rebuilt.
    assert 'indexed_at' in packet['index']
    assert 'index_schema_mismatch' in {notice['code'] for notice in packet['notices']}
    assert readiness['index'] == 'unavailable' and readiness['chunk_count'] == 0
    # An index recall cannot read gives no count of what recall can return.
    assert packet['content']['corpus_chunks'] is None
    assert packet['outcome'] == 'degraded'
    assert 'index_schema_mismatch' in {notice['code'] for notice in packet['notices']}


def test_an_index_fault_makes_health_report_daecore_unavailable_with_its_repair(indexed):
    fault = 'Index has chunks but no vec_chunks table. Run `daecore refresh --all` to rebuild.'
    get_context().readiness.record_index_fault(pointer.generation_token(indexed.index_path), fault)
    packet, readiness = surfaces()
    # Every content call refuses, memory included, so install readiness must not pass either.
    assert packet['outcome'] == 'unavailable'
    assert packet['readiness'] == {'memory': 'unavailable', 'index': 'unavailable'}
    assert (readiness['memory'], readiness['index'], readiness['chunk_count']) == ('unavailable', 'unavailable', 0)
    assert [notice for notice in packet['notices'] if notice['code'].startswith('index_')] == [
        {'code': 'index_fault', 'message': fault, 'action': 'Run daecore refresh --all.'}]


def test_health_separates_corpus_chunks_from_projected_memory_rows(indexed):
    from daecore.memory.index_projection import project_record
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.records import make_record

    with closing(connections.open_db(indexed.index_path)) as conn:
        chunk = project_chunks([make_chunk('Corpus evidence', source='docs', source_path='docs/a.md', section_path='A', workspace_id='ws-test')], source_name='docs')[0]
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.] + [0.] * (EMBED_DIM - 1), now_epoch=1)
        project_record(conn, make_record('Memory evidence'), [0., 1.] + [0.] * (EMBED_DIM - 2))
        conn.commit()
    packet, readiness = surfaces()
    assert packet['content']['corpus_chunks'] == 1
    assert readiness['chunk_count'] == 2 and readiness['index'] == 'ready'


def test_agent_health_counts_files_and_offers_cleanup_only_once(measured):
    from mcp.client.session import DEFAULT_CLIENT_INFO

    from daecore.documents.markdown_reader import read_markdown
    from daecore.relay_support.protocol import PROGRAM_META_KEY
    from daecore.storage.index import file_ledger
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown
    from tests._helpers.mcp_context import request_context

    with closing(connections.open_db(measured.index_path)) as conn:
        write_document(conn, measured_markdown('ws-test', 'guide.md', read_markdown(b'Short rule.', 'guide.md')))
        conn.commit()
        unsurveyed, = surfaces()[0]['content']['workspace_files']
        assert all(unsurveyed[state] is None for state in ('out_of_date', 'not_indexed_yet', 'left_out'))
        file_ledger.write_workspace(conn, file_ledger.LedgerWorkspace('ws-test', 'a'*64, '[]', True))
        file_ledger.write_files(conn, [file_ledger.LedgerFile('ws-test', 'waiting.md', 'discovered', pending='read',
                                                              queued_at='2026-12-01T00:00:00Z')])
        conn.commit()
    # Setup's readiness check and the installation verifier send the SDK's default name, and nobody reads what a
    # program is told. A zero count is left out, and the flagged count shows only beside the offer it supports.
    for ctx in (None, request_context(DEFAULT_CLIENT_INFO.name)[0],
                request_context('nightly-report', meta={PROGRAM_META_KEY: True})[0]):
        observed, = surfaces(ctx=ctx)[0]['content']['workspace_files']
        assert observed == {'workspace': 'test', 'not_indexed_yet': 1}
    # An agent app setup does not know by name still gets the offer.
    first, = surfaces(ctx=request_context('openai-mcp')[0])[0]['content']['workspace_files']
    assert first == {'workspace': 'test', 'not_indexed_yet': 1, 'flagged_files': 1, 'offer_cleanup': True}
    again, = surfaces(ctx=request_context('codex-mcp-client')[0])[0]['content']['workspace_files']
    assert again == {'workspace': 'test', 'not_indexed_yet': 1}


def test_an_unreadable_index_is_named_and_leaves_memory_readiness(configured, monkeypatch):
    def unreadable(_path):
        raise OSError('index is unreadable')
    monkeypatch.setattr(profiles, 'read_index_profile', unreadable)

    packet, readiness = surfaces(include=['telemetry'])

    assert packet['readiness'] == {'memory': 'ready', 'index': 'unavailable'} and readiness['index'] == 'unavailable'
    reasons = {notice['code']: notice.get('reason') for notice in packet['notices']}
    assert reasons['corpus_index_unavailable'] == 'index is unreadable'
    assert 'index' not in packet and 'capacity' not in packet


def test_health_names_a_rejected_calibration(indexed, monkeypatch):
    monkeypatch.setattr('daecore.retrieval.prefix_selection.calibration_status', lambda: {'status': 'rejected', 'reason': 'test policy mismatch'})
    packet, _ = surfaces()
    assert packet['selector']['state'] == 'rejected'
    assert 'test policy mismatch' in json.dumps(packet)


def test_health_names_models_as_status_does_and_leaves_out_settled_internals(indexed):
    from daecore.model_ids import EMBEDDER_MODEL_ID

    packet, _ = surfaces()
    models = packet['models']
    assert models['embedder']['model'] == EMBEDDER_MODEL_ID
    assert models.keys() == {'embedder', 'reranker'}
    assert models['embedder']['state'] == 'ready'
    # A model serving on its configured routes shows only its name, state and those routes.
    assert models['embedder'].keys() == {'model', 'state', 'routes'}
    assert set(models['embedder']['routes']) == {'corpus_embedding', 'query_embedding'}
    # A loaded selector and an empty search backlog say nothing an agent acts on.
    assert not {'selector', 'memory_search'} & packet.keys()


def test_health_proves_the_memory_plane_without_an_index(configured):
    packet, readiness = surfaces()
    assert 'index_missing' in {notice['code'] for notice in packet['notices']}
    assert packet['readiness']['memory'] == 'ready', json.dumps(packet)
    assert packet['content']['current_memories'] == 0
    assert readiness['memory'] == 'ready'
    assert readiness['index'] == 'missing' and readiness['chunk_count'] == 0
    assert not get_context().snapshot().searcher_resident
    assert not get_context().snapshot().embedder_resident


def test_a_home_with_no_workspace_needs_no_index(configured):
    """A memory-only setup has no corpus to index, so its missing index is normal."""
    from tests._helpers.workspace_registry import forget_workspaces

    forget_workspaces()
    packet, readiness = surfaces()
    assert 'index_missing' not in {notice['code'] for notice in packet.get('notices', ())}
    assert packet['outcome'] == 'healthy', json.dumps(packet)
    assert packet['content']['corpus_chunks'] == 0
    assert readiness['index'] == 'missing'


def test_a_home_with_no_workspace_and_no_memory_serves_nothing(configured, monkeypatch):
    """The memory-only setup's missing index is normal, never a lane that can serve, so with
    memory unavailable too the whole health is unavailable."""
    from contextlib import nullcontext

    from tests._helpers.workspace_registry import forget_workspaces

    forget_workspaces()
    monkeypatch.setattr(get_context(), 'inspection_store', lambda: nullcontext(None))
    packet, readiness = surfaces()
    assert (readiness['memory'], readiness['index']) == ('unavailable', 'missing')
    assert packet['outcome'] == 'unavailable', json.dumps(packet)
    assert {notice['code'] for notice in packet['notices']} == {'memory_store_unavailable'}


def test_health_names_an_unusable_workspace_list_because_tools_refuse_documents(indexed):
    from daecore.server.tools.browse import browse
    from tests._helpers.workspace_registry import damage_beyond_repair

    assert surfaces()[0]['outcome'] == 'healthy'
    damage_beyond_repair()

    refused = _served(browse(workspaces='all'))['error']['code']
    for arguments in ({}, {'queue': 'citations'}):
        packet, readiness = surfaces(**arguments)
        assert packet['outcome'] == 'degraded' and packet['notices'][0]['code'] == refused
        assert (readiness['memory'], readiness['index']) == ('ready', 'unavailable')
        # A count that could not be read is null, never zero.
        assert packet['content']['corpus_chunks'] is None


def test_without_a_usable_workspace_list_health_gives_no_step_for_the_index(configured):
    """No index was built, but `daecore refresh`, the step for that, cannot run before the list is repaired."""
    from tests._helpers.workspace_registry import damage_beyond_repair

    assert [notice['code'] for notice in surfaces()[0]['notices']] == ['index_missing']
    damage_beyond_repair()
    assert [notice['code'] for notice in surfaces()[0]['notices']] == ['workspace_registry_unavailable']


def test_health_reports_last_index_duration(indexed):
    from daecore.retrieval.build.global_build import LAST_INDEX_DURATION_MS_META

    with closing(connections.open_db(indexed.index_path)) as conn:
        metadata.set_meta(conn, LAST_INDEX_DURATION_MS_META, '1234.700')
        conn.commit()
    packet, _ = surfaces(include=['telemetry'])
    # Stored with a fraction, shown in whole milliseconds.
    assert packet['index']['last_index_duration_ms'] == 1235


@pytest.mark.usefixtures('generation_publication_authority')
def test_health_pins_the_resolved_generation(configured):
    from daecore.storage.index.generations.candidates import begin_generation
    from daecore.storage.index.generations.publication import commit_generation

    generation = begin_generation(configured.index_path)
    with closing(connections.open_db(generation)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        metadata.set_meta(conn, 'config_hash', 'build-config-abc123')
        metadata.set_meta(conn, 'indexed_at', '1700000000')
        conn.commit()
    commit_generation(configured.index_path, generation)
    packet, _ = surfaces(include=['telemetry'])
    assert str(generation) not in json.dumps(packet)
    # Read from the generation the pointer names: its build time, never its path or configuration.
    assert packet['index'] == {'indexed_at': '2023-11-14T22:13:20+00:00'}
    assert 'index_config_hash' not in packet
    # No search has measured its working set in this process yet.
    assert packet['capacity']['state'] == 'unmeasured'


def _counts(**found):
    """Every count the shared citation upkeep keeps, as the command line shows them: those ``found``, else zero."""
    counts = dict.fromkeys(('gone', 'changed', 'moved', 'unresolved', 'current', 'pending'), 0) | found
    flagged = sum(counts[status] for status in ('gone', 'changed', 'moved', 'unresolved'))
    return {'needs_rechecking': flagged, **counts, 'checked': flagged + counts['current']}


def _backlog(recheck=(), **found):
    """Health's citation block: how many need rechecking, then each problem count that is not zero."""
    counts = {key: value for key, value in _counts(**found).items()
              if key == 'needs_rechecking' or value and key not in ('current', 'checked')}
    if recheck:
        # Replies show the 16-character short id that inspect takes.
        counts['recheck'] = [{'memory_id': memory_id[:20], 'status': status} for memory_id, status in recheck]
    return counts


def _current_citations() -> int:
    """The citations the shared upkeep judged current, a count health leaves out."""
    from daecore.memory.review_queues import citation_queue

    context = get_context()
    profile = profiles.read_index_profile(context.config().index_path)
    with context.inspection_store() as store:
        return citation_queue(store, profile.resolved_index_path, config=context.config(), limit=0).counts['current']


# What an agent needs to repair the citation without reading the memory first.
_REPAIR_KEYS = {'status', 'memory_id', 'memory_revision', 'edge_id', 'target_id', 'tool'}


def _citations(packet=None):
    """Health's citation block, each recheck entry reduced to whom and how bad once it proves complete."""
    shown = (packet or surfaces(include=['citations'])[0])['citations']
    if 'recheck' not in shown:
        return shown
    for entry in shown['recheck']:
        assert _REPAIR_KEYS <= entry.keys(), entry
    return {**shown, 'recheck': [{'memory_id': entry['memory_id'], 'status': entry['status']}
                                 for entry in shown['recheck']]}


def _flagged_memories():
    """Twelve memories, every fourth one imported, and the flag of each: gone, changed or moved in turn."""
    from datetime import UTC, datetime, timedelta

    from daecore.memory.citation_upkeep import CitationJudgment
    from daecore.memory.records.coordinates import Origin
    from tests._helpers.records import make_record

    start = datetime(2026, 8, 1, tzinfo=UTC)
    records, flags = [], []
    for n in range(12):
        imported = n % 4 == 3
        # The first two gone memories tie on both dates, so only their IDs separate them.
        saved = start + timedelta(days=0 if n == 3 or n == 6 else n)
        record = make_record(f'Cited claim {n}.', created_at=saved, origin=Origin.IMPORTED if imported else Origin.AUTHORED,
                             **({'origin_subtype': 'codex'} if imported else {}))
        records.append(record)
        flags.append({'id': record.id, 'saved_at': saved.isoformat(),
                      'judgment': CitationJudgment(('gone', 'changed', 'moved')[n % 3]),
                      'entry': {'edge_id': 'edge_' + f'{n:02x}' * 8, 'target_id': records[0].id,
                                'target_binding': {'incarnation_id': records[0].incarnation_id,
                                                   'content_revision': records[0].correction_revision_identity}},
                      'more': False})
    return records, flags


def _every_recheck(packet):
    """Every row of the citation queue, through the call each page names."""
    (listing,) = packet['next']
    rows = []
    while listing:
        assert listing['tool'] == 'health' and listing['arguments']['queue'] == 'citations'
        page, _ = surfaces(**listing['arguments'])
        rows.extend(page['citations']['recheck'])
        listing = next(iter(page.get('next', ())), None)
    return rows


def _assert_returns(row, *, owned, returned, distinct):
    """A queue row says how often recall returned an owned memory, and nothing of the kind for an imported one."""
    if not owned:
        assert not {'last_returned_by_recall', 'times_returned_by_recall', 'distinct_returns'} & row.keys()
        return
    assert (row['times_returned_by_recall'], row['distinct_returns']) == (int(returned), int(distinct))
    assert (row['last_returned_by_recall'] is None) == (not returned)


@pytest.mark.usefixtures('canonical_store_authority')
def test_health_reports_immediate_upkeep_under_its_visibility(indexed, monkeypatch):
    from daecore.status.memory_health import build_memory_health
    from tests._helpers.evidence_ids import shown
    from tests._helpers.recall_returns import deliver
    from tests._helpers.records import commit_test_records

    assert _citations() == _backlog()
    observed = []
    records, flags = _flagged_memories()

    def count(store_conn, index_conn, *, scopes, roots, consent):
        assert roots['ws-test'] == (indexed.repo_root / 'workspace').as_posix()
        assert 'ws-test' in scopes and 'src_' + '0' * 32 not in scopes
        observed.append((store_conn, index_conn))
        return _counts(gone=4, changed=4, moved=4, pending=3, current=3), flags

    with closing(MemoryStore(indexed)) as store:
        commit_test_records(store.database, records)
        deliver(store, [records[0].id, records[6].id], name='tied', at='2026-09-01T00:00:00Z')
        deliver(store, [records[1].id], name='recent', at='2026-09-02T00:00:00Z', rank=20)
        monkeypatch.setattr('daecore.memory.citation_upkeep.citation_backlog', count)
        packet, _ = surfaces(include=['citations'])
        tied = sorted((0, 6), key=lambda n: records[n].id)
        expected = [*tied, 9, 1, 10, 4, 8, 5, 2, 3, 7, 11]
        assert _citations(packet) == {
            **_backlog(gone=4, changed=4, moved=4, pending=3),
            'recheck': [{'memory_id': shown(records[n].id), 'status': flags[n]['judgment'].status}
                        for n in expected[:5]],
            'recheck_more': 7,
        }
        assert len(observed) == 1
        assert 'citations' not in surfaces()[0] and len(observed) == 1
        rows = _every_recheck(packet)
        assert rows[:5] == packet['citations']['recheck']
        cli = build_memory_health(store=store)['citations']['memories']
        assert [item['id'] for item in cli] == [records[n].id for n in expected]
        assert [row['memory_id'] for row in rows] == [shown(item['id']) for item in cli]
        keys = ('last_returned_by_recall', 'times_returned_by_recall', 'distinct_returns')
        for n, item, row in zip(expected, cli, rows, strict=True):
            assert {k: item[k] for k in keys if k in item} == {k: row[k] for k in keys if k in row}
            _assert_returns(row, owned=records[n].is_owned, returned=n in (0, 1, 6), distinct=n in (0, 6))
        # The same totals, records and delivery revision, but the index now flags different repairs.
        flags[0]['judgment'], flags[1]['judgment'] = flags[1]['judgment'], flags[0]['judgment']
        assert _served(health(**packet['next'][0]['arguments']))['error']['code'] == 'cursor_stale'
        flags[0]['judgment'], flags[1]['judgment'] = flags[1]['judgment'], flags[0]['judgment']
        deliver(store, [records[9].id], name='new', at='2026-10-02T00:00:00Z')
        assert _served(health(**packet['next'][0]['arguments']))['error']['code'] == 'cursor_stale'


def test_an_unreadable_citation_count_leaves_the_rest_of_health(indexed, monkeypatch):
    def unreadable(*_args, **_kwargs):
        raise RuntimeError('no status cache')

    monkeypatch.setattr('daecore.memory.citation_upkeep.citation_backlog', unreadable)
    packet, _ = surfaces(include=['citations'])
    assert 'citations' not in packet and packet['readiness']['index'] == 'ready'
    # The queue is named, and the service it describes stays as healthy as it is.
    assert [(notice['code'], notice['reason']) for notice in packet['notices']] == [
        ('citation_queue_unavailable', 'no status cache')]
    assert packet['outcome'] == surfaces()[0]['outcome']


def test_a_recheck_entry_is_enough_to_repair_its_citation(indexed):
    """Health names the citation, its repair tool and every token that tool needs, so no inspect comes first."""
    import hashlib

    from daecore.documents.identity import document_id
    from daecore.documents.outline import outline_document
    from daecore.memory import index_projection
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.records.annotations import MORE_NOTES_HINT
    from daecore.memory.records.citations import CitationInput
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.server.tools.citations import update_citations
    from daecore.storage.index.document_writers import (
        IndexedDocument,
        delete_document,
        write_document,
    )
    from tests._helpers.document_targets import document_target
    from tests._helpers.memory_revisions import reviewed_revisions

    text = '# Guide\n\nVerify the deployment.\n'
    with closing(MemoryStore(indexed)) as store:
        record = store.remember(
            'A deployment rule.',
            citations=(CitationInput(document_id('ws-test', 'guide.md'), target_quote='Verify the deployment.'),),
            corpus_resolver=lambda reference: document_target(reference, text, scope='ws-test', path='guide.md'),
        ).record
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            annotate_record(store, record.id, content='The rule predates the guide move.',
                            expected_revisions=reviewed_revisions(store, record.id))
        record = store.get(record.id)
        with closing(connections.open_db(indexed.index_path)) as conn:
            write_document(conn, IndexedDocument(
                workspace_id='ws-test', source_path='guide.md', corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
            index_projection.project_record(conn, record, [0.25] * EMBED_DIM)
            delete_document(conn, 'ws-test', 'guide.md')
            conn.commit()
    packet, _ = surfaces(include=['citations'])
    (entry,) = packet['citations']['recheck']
    assert (entry['status'], entry['tool']) == ('gone', 'update_citations')
    # The reply's next call lists the whole queue, and fetch_stats counts the same citations.
    from daecore.server.tools.browse import fetch_stats

    (listing,) = packet['next']
    assert listing['tool'] == 'health'
    listed = _served(health(**listing['arguments']))
    assert listed['citations']['recheck'] == [entry]
    counted = _served(fetch_stats(query={'where': {'id_prefix': ['mem_', 'imp_']}, 'reports': ['links']},
                                  workspaces='all'))['links']['citations']
    # Health leaves out a zero count and the current citations, which need nothing done.
    problems = ('gone', 'changed', 'moved', 'unresolved', 'pending')
    assert {status: counted.get(status, 0) for status in problems} == {
        status: packet['citations'].get(status, 0) for status in problems}
    assert counted.get('current', 0) == _current_citations()
    # The memory's note count travels with its repair; inspect shows the note.
    assert entry['annotations'] == {'total': 1, 'hint': MORE_NOTES_HINT}
    result = update_citations(id=entry['memory_id'], memory_revision=entry['memory_revision'],
                              remove=[entry['edge_id']],
                              model='claude-test')
    packet = json.loads('\n'.join(item.text for item in result.content if getattr(item, 'text', None)))
    assert packet['outcome'] == 'updated', packet
    assert _citations() == _backlog()


def test_health_filters_held_citations_before_projection_and_restores_them_on_release(indexed):
    import hashlib

    from daecore.documents.identity import document_id
    from daecore.documents.outline import outline_document
    from daecore.memory import index_projection
    from daecore.memory.canonical.record_holds import (
        PayloadFailure,
        create_hold,
        payload_sha256,
        release_hold,
        runtime_identity,
    )
    from daecore.memory.records.citations import CitationInput
    from daecore.storage.index.document_writers import (
        IndexedDocument,
        delete_document,
        write_document,
    )
    from tests._helpers.document_targets import document_target

    text = '# Guide\n\nVerify the deployment.\n'
    target = document_id('ws-test', 'guide.md')
    with closing(MemoryStore(indexed)) as store:
        record = store.remember(
            'A deployment rule.', citations=(CitationInput(target, target_quote='Verify the deployment.'),),
            corpus_resolver=lambda reference: document_target(reference, text, scope='ws-test', path='guide.md'),
        ).record
        with closing(connections.open_db(indexed.index_path)) as conn:
            write_document(conn, IndexedDocument(
                workspace_id='ws-test', source_path='guide.md', corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
            index_projection.project_record(conn, record, [0.25] * EMBED_DIM)
            delete_document(conn, 'ws-test', 'guide.md')
            conn.commit()
        expected = _backlog(gone=1, recheck=[(record.id, 'gone')])
        assert _citations() == expected
        canonical = store.database._connection()
        payload = canonical.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()[0]
        identity = runtime_identity()
        assert create_hold(canonical, record_id=record.id, raw_payload=payload,
                           failure=PayloadFailure('payload_schema_invalid', record.schema_version),
                           current_runtime_identity=identity)
        canonical.commit()
        assert _citations() == _backlog()
        release_hold(canonical, record_id=record.id, raw_hash=payload_sha256(payload), current_runtime_identity=identity)
        canonical.commit()
        assert _citations() == expected


@pytest.mark.usefixtures('canonical_store_authority')
def test_health_marks_citations_into_a_disconnected_source_unresolved_until_reconnected(indexed, tmp_path):
    """An owned memory cites an imported memory, in its note file of an import
    source. While the source is disconnected, whether that file is present or
    long gone changes nothing health reports; reconnected, the citation counts
    again."""
    import hashlib
    from unittest.mock import patch

    from daecore.documents.outline import outline_document
    from daecore.evidence_identity import EvidenceKind, derive
    from daecore.memory import index_projection
    from daecore.memory.consent import consent_state, record_import_complete
    from daecore.memory.native_import import NativeMemorySource
    from daecore.memory.records.citations import (
        CitationTarget,
        DocumentTarget,
        build_citation_entry,
    )
    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.origin_rights import (
        IMPORTED_SOURCE_UID_KEY,
        SOURCE_CONSENT_KEY,
        SOURCE_ID_KEY,
        SOURCE_PATH_KEY,
        SOURCE_RELATIVE_PATH_KEY,
    )
    from daecore.storage.index.document_writers import (
        IndexedDocument,
        delete_document,
        write_mirrored_document,
    )
    from daecore.sync.consent import (
        apply_connect,
        apply_disconnect,
        grant_install_sources,
        plan_connect,
        plan_disconnect,
    )
    from daecore.sync.discovery import persist_native_discovery
    from daecore.time_utils import utc_now
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    root = tmp_path / 'codex' / 'memories'
    root.mkdir(parents=True)
    source = NativeMemorySource(kind='codex', consent_key='imported:codex', workspace_id=None, path=root,
                                files=(), segment_key='', readable=True, scan_complete=True)
    persist_native_discovery([source], complete_scan=True)
    grant_install_sources([source])
    assert record_import_complete([source], imported_count=0)
    scope = consent_state()['imported:codex']['source_id']
    text = '# Notes\n\nDeploys rebuild first.\n'
    (root / 'notes.md').write_bytes(text.encode())
    digest, words = hashlib.sha256(text.encode()).hexdigest(), (0, len(text.encode()))
    outline = outline_document(text, markdown=True)
    imported = make_record(text, id=derive(EvidenceKind.IMPORTED, 'deploy-note'), origin=Origin.IMPORTED,
                           origin_subtype='codex', metadata={
        IMPORTED_SOURCE_UID_KEY: 'deploy-note', SOURCE_ID_KEY: scope, SOURCE_CONSENT_KEY: 'imported:codex',
        SOURCE_RELATIVE_PATH_KEY: 'notes.md', SOURCE_PATH_KEY: str(root / 'notes.md'),
    })

    def mirror(present):
        with closing(connections.open_db(indexed.index_path)) as conn:
            if present:
                write_mirrored_document(conn, IndexedDocument(
                    workspace_id=scope, source_path='notes.md', corpus_state='live', origin='imported',
                    input_sha256=digest, outline=outline,
                ), [(imported.id, *words)])
            else:
                delete_document(conn, scope, 'notes.md')
            conn.commit()

    with closing(MemoryStore(indexed)) as store:
        store.database.commit_native_file(
            [imported], [], source_id=scope, path='notes.md', digest=digest, imported_at=1.0,
            members=[SimpleNamespace(record_id=imported.id, incarnation_id=imported.incarnation_id,
                                     passage_digest=digest, words_start=words[0], words_end=words[1])],
            awaiting=[])
        record = make_record('Deploys rebuild first, as the notes say.')
        record = replace(record, citations=[build_citation_entry(
            source_record=record, source_quote=None, target_quote='Deploys rebuild first.', now=utc_now(),
            target=CitationTarget(id=imported.id, content=text, document=DocumentTarget(
                scope, 'notes.md', outline, digest, passage=words)))])
        set_exact_record_state(store, [record])
        mirror(True)
        with closing(connections.open_db(indexed.index_path)) as conn:
            index_projection.project_record(conn, record, [0.25] * EMBED_DIM)
            conn.commit()
    assert _citations() == _backlog() and _current_citations() == 1
    with (patch('daecore.memory.native_import.native_mirror_record_ids', return_value=()),
          patch('daecore.memory.native_import.remove_native_mirror')):
        assert apply_disconnect(plan_disconnect('codex')).reconciled
    present = _citations()
    mirror(False)
    assert present == _citations() == _backlog(unresolved=1, recheck=[(record.id, 'unresolved')])
    with patch('daecore.memory.native_import.refresh_native_memory_source', return_value=source):
        apply_connect(plan_connect('codex'))
    # Reconnected before its mirror is rebuilt: the citation is the reader's again, waiting for search to place
    # the memory it cites.
    assert _citations() == _backlog(pending=1)
    mirror(True)
    assert _citations() == _backlog() and _current_citations() == 1


@pytest.mark.parametrize('access', ['disabled', 'unregistered'])
def test_health_reports_inaccessible_citation_targets_as_unresolved_and_recovers(indexed, access):
    import hashlib

    from daecore.documents.identity import document_id
    from daecore.documents.outline import outline_document
    from daecore.memory import index_projection
    from daecore.memory.records.citations import CitationInput
    from daecore.storage.index.document_writers import (
        IndexedDocument,
        delete_document,
        write_document,
    )
    from daecore.workspace.registry import load_registry
    from tests._helpers.document_targets import document_target
    from tests._helpers.workspace_registry import save_registry

    text = '# Guide\n\nVerify the deployment.\n'
    target = document_id('ws-test', 'guide.md')
    with closing(MemoryStore(indexed)) as store:
        record = store.remember(
            'Deployment needs verification.', citations=(CitationInput(target, target_quote='Verify the deployment.'),),
            corpus_resolver=lambda ref: document_target(ref, text, scope='ws-test', path='guide.md'),
        ).record
        with closing(connections.open_db(indexed.index_path)) as conn:
            write_document(conn, IndexedDocument(
                workspace_id='ws-test', source_path='guide.md', corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
            index_projection.project_record(conn, record, [0.25] * EMBED_DIM)
            conn.commit()
        assert _citations() == _backlog() and _current_citations() == 1
        registry = load_registry()
        hidden = (tuple(replace(entry, disabled=True) for entry in registry.workspaces)
                  if access == 'disabled' else ())
        save_registry(replace(registry, workspaces=hidden))
        assert _citations() == _backlog(unresolved=1, recheck=[(record.id, 'unresolved')])
        with closing(connections.open_db(indexed.index_path)) as conn:
            delete_document(conn, 'ws-test', 'guide.md')
            conn.commit()
        assert _citations() == _backlog(unresolved=1, recheck=[(record.id, 'unresolved')])
        save_registry(registry)
        assert _citations() == _backlog(gone=1, recheck=[(record.id, 'gone')])


def test_health_counts_only_the_passages_recall_can_return(indexed):
    """A disabled or unregistered workspace's passages can stay indexed, but
    recall cannot return them, so health does not count them."""
    from dataclasses import replace

    from daecore.workspace.registry import load_registry
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.workspace_registry import save_registry

    with closing(connections.open_db(indexed.index_path)) as conn:
        for workspace in ('ws-test', 'ws-unregistered'):
            (chunk,) = project_chunks([make_chunk(f'A passage of {workspace}.', source_path='docs/a.md',
                                                  workspace_id=workspace)])
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.25] * EMBED_DIM, now_epoch=0)
        conn.commit()
    assert surfaces()[0]['content']['corpus_chunks'] == 1
    registry = load_registry()
    save_registry(replace(registry, workspaces=tuple(replace(entry, disabled=True) for entry in registry.workspaces)))
    assert surfaces()[0]['content']['corpus_chunks'] == 0


def test_a_passive_citation_count_does_not_recreate_a_missing_index(indexed, monkeypatch):
    read_profile = profiles.read_index_profile

    def disappears(path):
        profile = read_profile(path)
        assert profile.resolved_index_path.resolve() == indexed.index_path.resolve()
        profile.resolved_index_path.unlink()
        return profile

    monkeypatch.setattr(profiles, 'read_index_profile', disappears)
    packet, _ = surfaces(include=['citations'])
    assert 'citations' not in packet
    assert 'citation_queue_unavailable' in {notice['code'] for notice in packet['notices']}
    assert not indexed.index_path.exists()


def test_a_model_warms_until_its_recall_route_first_serves_and_warming_is_no_fault(configured, monkeypatch):
    from daecore.daemon.status import not_serving_models
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH

    create_index(configured.index_path)
    packet, _ = surfaces()
    embedder = packet['models']['embedder']
    assert embedder['state'] == 'warming' and 'semantic_retrieval' not in embedder
    assert _models()['embedder']['semantic_retrieval'] is None
    # Doctor and status name a model only while it fails or recovers.
    assert not_serving_models(_models()) == ()
    monkeypatch.setattr(get_context()._model_residency, 'query_serving', lambda: (True, None))
    ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, 'CUDAExecutionProvider', realization='fp32-cuda')
    embedder = surfaces()[0]['models']['embedder']
    assert embedder['state'] == 'ready' and 'semantic_retrieval' not in embedder
    assert _models()['embedder']['semantic_retrieval'] is True


@pytest.mark.parametrize('fallback', ['refused', 'serving', 'failing', 'worker-fenced'])
def test_semantic_retrieval_is_available_only_on_a_view_that_serves_now(indexed, monkeypatch, fallback):
    """A primed GPU query model that then fails leaves semantic retrieval
    unavailable unless an approved fallback serves without a failure of its own
    or an open fault on its worker."""
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH

    ROLE_HEALTH.failed(ModelRole.QUERY_EMBEDDING, _worker_fault(), provider='CUDAExecutionProvider')
    if fallback != 'refused':
        monkeypatch.setattr(get_context()._model_residency, 'query_serving',
                            lambda: (True, ('fp32-cpu', 'CPUExecutionProvider')))
        ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, 'CPUExecutionProvider', realization='fp32-cpu')
    if fallback == 'failing':
        ROLE_HEALTH.failed(ModelRole.QUERY_EMBEDDING, AcceleratorError(
            'gpu_provider_failed', provider='CPUExecutionProvider', operation='run_session'),
            provider='CPUExecutionProvider')
    if fallback == 'worker-fenced':
        _fenced_cpu_worker(monkeypatch)
    assert _models()['embedder']['semantic_retrieval'] is (fallback == 'serving')
    embedder = surfaces()[0]['models']['embedder']
    # Health names lost semantic retrieval only while it is lost.
    assert embedder.get('semantic_retrieval') is (None if fallback == 'serving' else False)
    # The configured route's failure stays visible either way.
    assert embedder['state'] == 'degraded' and embedder['failure']['provider'] == 'CUDAExecutionProvider'


def test_a_primed_query_view_whose_worker_another_model_fenced_cannot_embed_now(indexed, monkeypatch):
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH

    recovery = _recovery_owner(monkeypatch, clock=lambda: 100.)
    ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, 'CUDAExecutionProvider', realization='fp32-cuda')
    # The reranker's fault fenced the GPU worker the primed query view runs in.
    recovery.observe_failure(_worker_fault('gpu_context_failed'))
    embedder = surfaces()[0]['models']['embedder']
    assert (embedder['state'], embedder['semantic_retrieval']) == ('degraded', False)


def _models():
    """Every model's full entry, as `daecore status` shows it, from the producer health shares."""
    from daecore.server.model_health import model_states

    return model_states(get_context().model_serving())[0]


def test_status_keeps_each_routes_outcomes_while_health_shows_only_departures(indexed, monkeypatch):
    from datetime import UTC

    from daecore import time_utils
    from daecore.inference.failures import AcceleratorError, FailureEvidence
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH
    from daecore.local_zone import tzinfo_zone

    monkeypatch.setattr(time_utils, 'calendar', lambda: time_utils.LocalCalendar(tzinfo_zone(UTC)))
    monkeypatch.setattr(ROLE_HEALTH, 'wall', lambda: 1700000000.0)
    ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, 'CPUExecutionProvider', realization='fp32-cpu',
                          session=('cpu-session', 3))
    ROLE_HEALTH.failed(ModelRole.QUERY_EMBEDDING, AcceleratorError(
        'gpu_worker_failed', provider='CUDAExecutionProvider', operation='run_session',
        evidence=FailureEvidence(scope='worker', worker_generation=2, session_id='gpu-session')),
        provider='CUDAExecutionProvider')
    shown = surfaces()[0]['models']['embedder']
    # Health: the configured routes once, the route that served elsewhere, and the failure with its times.
    assert shown == {
        'model': shown['model'], 'state': 'degraded',
        'routes': {'corpus_embedding': 'CUDAExecutionProvider fp32-cuda',
                   'query_embedding': 'CUDAExecutionProvider fp32-cuda'},
        'serving': {'query_embedding': 'CPUExecutionProvider fp32-cpu'},
        'semantic_retrieval': False,
        'failure': {'route': 'query_embedding', 'code': 'gpu_worker_failed', 'provider': 'CUDAExecutionProvider',
                    'at': '2023-11-14T22:13:20+00:00', 'last_success_at': '2023-11-14T22:13:20+00:00'},
    }
    embedder = _models()['embedder']
    assert embedder['configured_realizations'] == {'corpus_embedding': 'fp32-cuda', 'query_embedding': 'fp32-cuda'}
    assert embedder['serving_realizations'] == {'corpus_embedding': None, 'query_embedding': 'fp32-cpu'}
    assert embedder['outcomes'] == {
        'corpus_embedding': {'success': None, 'failure': None},
        'query_embedding': {
            'success': {'provider': 'CPUExecutionProvider', 'realization': 'fp32-cpu', 'at': '2023-11-14T22:13:20+00:00',
                        'session': {'id': 'cpu-session', 'worker_generation': 3}},
            'failure': {'provider': 'CUDAExecutionProvider', 'code': 'gpu_worker_failed',
                        'at': '2023-11-14T22:13:20+00:00', 'session': {'id': 'gpu-session', 'worker_generation': 2}}},
    }


def _fenced_cpu_worker(monkeypatch):
    """Another role's fault fences the CPU worker; the GPU worker stays clear."""
    from daecore.inference.failures import AcceleratorError, FailureEvidence
    from daecore.inference.sessions import model_worker
    from daecore.inference.sessions._recovery import WorkerRecovery

    def owner():
        return WorkerRecovery(SimpleNamespace(generation=1, generation_is_live=lambda generation: generation == 1),
                              clock=lambda: 100.)

    gpu, cpu = owner(), owner()
    monkeypatch.setattr(model_worker, 'recovery_snapshot', lambda provider, model=None: (
        cpu if provider == 'CPUExecutionProvider' else gpu).snapshot(model))
    cpu.observe_failure(AcceleratorError(
        'gpu_execution_timeout', provider='CPUExecutionProvider', operation='run_session',
        evidence=FailureEvidence(scope='worker', worker_generation=1, attempt_id='attempt-1')))


def test_status_reads_the_serving_rerankers_pace_and_agent_health_leaves_it_out(indexed, monkeypatch):
    """Status compares how fast searches rank with what setup's GPU timing predicted."""
    from daecore.retrieval.reranking import RerankerLifetime
    from tests._helpers.reranking import RerankerSession, serving_reranker

    class Timed(RerankerSession):
        def measured_pace(self):
            return 2.34567

    serving = get_context()
    monkeypatch.setattr(serving, '_reranker', serving_reranker(monkeypatch, Timed()))
    assert _models()['reranker']['pace'] == 2.346
    assert 'pace' not in surfaces()[0]['models']['reranker']
    # Before a session has ranked anything there is no pace to compare.
    monkeypatch.setattr(serving, '_reranker', RerankerLifetime())
    assert 'pace' not in _models()['reranker']


@pytest.mark.parametrize('case', ['warming', 'served', 'degraded', 'fallback', 'fallback-failed',
                                  'fallback-worker-fenced'])
def test_calibrated_reranking_is_available_only_after_the_configured_reranker_serves(indexed, monkeypatch, case):
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH

    serving = get_context()
    reranker = SimpleNamespace(status='cold', degradation=None, scorer='fused_cuda', measured_pace=lambda: None)
    monkeypatch.setattr(serving, '_reranker', reranker)
    if case != 'warming':
        reranker.status = 'warm'
        ROLE_HEALTH.succeeded(ModelRole.RERANKING, 'CUDAExecutionProvider', realization='cuda-fp16')
    if case != 'warming' and case != 'served':
        reranker.degradation = SimpleNamespace(code='rerank_circuit_open', message='Reranking temporarily unavailable')
    if case.startswith('fallback'):
        # The approved CPU realization ranks in the failed GPU route's place.
        monkeypatch.setattr(serving._rerank_fallback, 'serving_route', lambda: ('cpu-fp32', 'CPUExecutionProvider'))
        ROLE_HEALTH.succeeded(ModelRole.RERANKING, 'CPUExecutionProvider', realization='cpu-fp32')
    if case == 'fallback-failed':
        ROLE_HEALTH.failed(ModelRole.RERANKING, AcceleratorError('gpu_worker_failed', provider='CPUExecutionProvider'),
                           provider='CPUExecutionProvider')
    if case == 'fallback-worker-fenced':
        # The fallback ranked, then another model's fault fenced the CPU worker it runs in.
        _fenced_cpu_worker(monkeypatch)
    state, calibrated = {
        'warming': ('warming', None), 'served': ('ready', True), 'degraded': ('degraded', False),
        'fallback': ('degraded', True), 'fallback-failed': ('degraded', False),
        'fallback-worker-fenced': ('degraded', False)}[case]
    assert (_models()['reranker']['state'], _models()['reranker']['calibrated_reranking']) == (state, calibrated)
    # Health names reduced ranking only while it is reduced.
    model = surfaces()[0]['models']['reranker']
    assert (model['state'], model.get('calibrated_reranking')) == (state, False if calibrated is False else None)
    if case == 'served':
        assert model['scorer'] == 'fused_cuda'
        reranker.scorer = 'original'
        assert surfaces()[0]['models']['reranker']['scorer'] == 'original'
    else:
        assert 'scorer' not in model
