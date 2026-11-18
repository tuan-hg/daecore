"""The installed worker-loss scenario judges recovery from health and results, and touches only the sandbox."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from installation_verifier import profiles, sandbox, worker_recovery

CUDA, CPU = 'CUDAExecutionProvider', 'CPUExecutionProvider'


def _search(references=('docs/zarvintel-protocol.md#1', 'docs/marbeck-index.md#1'), status='confident', notices=(),
            excerpt='The zarvintel handshake reconciles quorum drift'):
    return {'selection': {'status': status, 'depth': len(references)},
            'items': [{'reference': reference, 'excerpt': excerpt} for reference in references],
            'notices': [{'code': code} for code in notices]}


def _fresh(status='low_confidence_best_available', notices=(), excerpt='The marbeck coefficient measures spread'):
    return _search(('docs/marbeck-index.md#1',), status=status, notices=notices, excerpt=excerpt)


def _status(generation, *, provider=CUDA, failure=None, state='ready', recovery=None):
    def model(route):
        return {'state': state, 'configured_routes': {route: CUDA}, 'recovery': recovery,
                'outcomes': {route: {'success': {'provider': provider, 'session': {'id': 's', 'worker_generation': generation}},
                                     'failure': failure}}}
    entries = {'embedder': model('query_embedding'), 'reranker': model('reranking')}
    for entry in entries.values():
        if entry['recovery'] is None:
            del entry['recovery']
    return {'daemon': {'models': entries}}


def test_full_results_from_newer_gpu_workers_pass():
    assert worker_recovery.recovery_problems(_status(1), _status(2), _search(), _fresh(), _search()) == []


@pytest.mark.parametrize(('after_status', 'judged', 'repeated', 'reason'), [
    # A CPU fallback answering keeps the GPU's last success on the old worker.
    (_status(1, provider=CPU), _fresh(), _search(), 'last served on CPUExecutionProvider'),
    # Cached rerank scores answer without running the reranker, so its generation stays put.
    (_status(1), _fresh(), _search(), 'newer worker generation'),
    (_status(2, failure={'provider': CUDA, 'code': 'gpu_worker_failed'}), _fresh(), _search(), 'still holds a failure'),
    (_status(2, state='degraded', recovery={'phase': 'waiting'}), _fresh(), _search(), 'is degraded'),
    (_status(2), _fresh(status='ranking_degraded'), _search(), 'not fully ranked: ranking_degraded'),
    (_status(2), _fresh(excerpt='The zarvintel handshake'), _search(), 'did not find the seeded marbeck'),
    (_status(2), _fresh(notices=('corpus_embedder_unavailable',)), _search(), 'degraded: corpus_embedder_unavailable'),
    (_status(2), _fresh(), _search(references=('docs/marbeck-index.md#1', 'docs/zarvintel-protocol.md#1')),
     'different results or order'),
    (_status(2), _fresh(), _search(status='low_confidence_best_available'), 'changed ranking status'),
], ids=['cpu-fallback', 'old-worker', 'standing-failure', 'recovering', 'judged-unranked', 'judged-off-target',
        'judged-lexical', 'repeat-reordered', 'repeat-rank-changed'])
def test_anything_short_of_a_full_recovery_fails(after_status, judged, repeated, reason):
    problems = worker_recovery.recovery_problems(_status(1), after_status, _search(), judged, repeated)
    assert any(reason in problem for problem in problems), problems


def test_a_reply_without_a_selection_status_fails_rather_than_matching():
    """Two replies that both lack the status must not count as the same full ranking."""
    unranked = {key: value for key, value in _search().items() if key != 'selection'}
    problems = worker_recovery.recovery_problems(_status(1), _status(2), unranked, _fresh(), unranked)
    assert any('before the kill was not fully ranked: None' in problem for problem in problems), problems


def test_a_route_with_no_success_before_the_kill_proves_nothing():
    before = _status(1)
    before['daemon']['models']['reranker']['outcomes']['reranking']['success'] = None
    problems = worker_recovery.recovery_problems(before, _status(2), _search(), _fresh(), _search())
    assert problems == ['reranking had no worker success before the kill']


def test_the_judged_search_is_fresh_text_and_health_is_read_before_the_repeat(monkeypatch):
    """A repeated query can be answered from cached vectors and scores, which
    prove nothing about the new workers, and a status read after the repeat
    could credit the repeat with the judged search's recovery."""
    calls, recorded = [], []
    replies = iter([_search(), _status(1), _fresh(), _status(2), _search()])

    class Drive:
        box = SimpleNamespace()

        def run(self, *args, timeout):
            calls.append(args)
            return SimpleNamespace(stdout=json.dumps(next(replies)))

        def record(self, name, **evidence):
            recorded.append((name, evidence['status']))

        def retain_for_diagnosis(self, outcome):
            pass

    monkeypatch.setattr(worker_recovery, 'model_worker_trees', lambda box: [['worker']])
    monkeypatch.setattr(worker_recovery, '_end', lambda trees: (calls.append(('kill',)), {
        'ended_pids': [1], 'still_alive': []})[1])
    assert worker_recovery.exercise(Drive())
    assert calls == [('search', worker_recovery.QUERY, '--json'), ('status', '--json'), ('kill',),
                     ('search', worker_recovery.FRESH_QUERY, '--json'), ('status', '--json'),
                     ('search', worker_recovery.QUERY, '--json')]
    assert worker_recovery.FRESH_QUERY != worker_recovery.QUERY
    assert recorded == [(profiles.WORKER_RECOVERY_SCENARIO, 'passed')]


class _Process:
    def __init__(self, pid, exe, *, children=(), maps=()):
        self.pid, self._exe, self._children = pid, exe, list(children)
        self._maps = [SimpleNamespace(path=path) for path in maps]

    def exe(self):
        return str(self._exe)

    def children(self, recursive=False):
        found = []
        for child in self._children:
            found.append(child)
            if recursive:
                found.extend(child.children(recursive=True))
        return found

    def memory_maps(self, grouped=True):
        return self._maps


def test_only_sandbox_children_running_the_model_runtime_are_model_workers(tmp_path, monkeypatch):
    import psutil

    root = tmp_path / 'box'
    python = root / 'runtime' / 'Scripts' / 'python.exe'
    base = root / 'python' / 'python.exe'
    worker = _Process(11, python, children=[_Process(12, base, maps=['C:/x/onnxruntime.dll'])])
    console = _Process(13, Path('C:/Windows/System32/conhost.exe'), maps=['C:/x/onnxruntime.dll'])
    helper = _Process(14, python, maps=['C:/x/sqlite3.dll'])
    daemon = _Process(10, python, children=[worker, console, helper])
    monkeypatch.setattr(sandbox, 'owned_daemon_health', lambda _box: {'pid': 10})
    monkeypatch.setattr(psutil, 'Process', lambda pid: {10: daemon}[pid])
    trees = worker_recovery.model_worker_trees(SimpleNamespace(root=root))
    assert [[process.pid for process in tree] for tree in trees] == [[11, 12]]


def test_an_unidentified_daemon_is_refused(monkeypatch):
    monkeypatch.setattr(sandbox, 'owned_daemon_health', lambda _box: None)
    with pytest.raises(RuntimeError, match='not identified'):
        worker_recovery.model_worker_trees(SimpleNamespace(root=Path('box')))


@pytest.mark.parametrize(('profile', 'accelerator', 'owed'), [
    (profiles.UPDATE, 'cuda', True), (profiles.UPDATE, 'vulkan', True), (profiles.UPDATE, 'cpu', False),
    (profiles.UPDATE, 'metal', False), (profiles.QUICK, 'cuda', False), (profiles.RELEASE, 'cuda', False),
])
def test_accelerated_update_runs_owe_the_worker_recovery(profile, accelerator, owed):
    required = profiles.resolve(profile).required_scenarios(crash_at=None, macos_keychain=False,
                                                            accelerator=accelerator)
    assert (profiles.WORKER_RECOVERY_SCENARIO in required) is owed
