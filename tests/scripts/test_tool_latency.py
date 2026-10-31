"""The latency harness times only answered calls and compares two runs by their p95."""
from __future__ import annotations

import importlib.util
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import anyio

ROOT = Path(__file__).resolve().parents[2]
# `installation_verifier` is a package under `scripts/`, which is not itself a package.
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))


def _harness():
    spec = importlib.util.spec_from_file_location('tool_latency', ROOT / 'scripts' / 'tool_latency.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Session:
    """Answers a first page with a cursor and refuses its continuation, as a stale cursor would."""

    def __init__(self):
        self.calls = []

    async def call_tool(self, tool, arguments):
        self.calls.append(dict(arguments))
        failed = 'cursor' in arguments
        body = {'code': 'cursor_stale'} if failed else {'items': [{'id': 'mem_1'}], 'cursor': 'next'}
        return SimpleNamespace(is_error=failed, content=[SimpleNamespace(text=json.dumps(body))])


def test_a_refused_page_is_counted_never_timed_and_ends_its_walk():
    session = _Session()
    case = {'name': 'walk', 'tool': 'browse', 'arguments': {'filters': {}}, 'pages': 2}

    result = anyio.run(partial(_harness()._measure, session, case, repeat=3, warmup=1))

    first, second = result['latency_ms']
    assert first['samples'] == first['reached'] == 3 and second['samples'] == second['reached'] == 0
    assert result['failures'] == {'cursor_stale': 3} and result['first_page_ids'] == ['mem_1']
    assert session.calls[:3] == [{'filters': {}}, {'filters': {}}, {'filters': {}, 'cursor': 'next'}]


def test_compare_rejects_pages_missing_from_either_run(tmp_path, capsys):
    harness = _harness()

    def report(name, pages):
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps({'cases': {'browse': {
            'latency_ms': [{'page': index + 1, 'p95': p95} for index, p95 in enumerate(pages)],
            'failures': {}}}}), encoding='utf-8')
        return path

    two = report('two', [20.0, 20.0])
    assert harness._compare(two, report('same', [21.0, 21.0]), 1.25) == 0
    assert harness._compare(two, report('fewer', [21.0]), 1.25) == 1
    assert harness._compare(report('one', [20.0]), report('more', [21.0, 21.0]), 1.25) == 1
    assert harness._compare(two, report('none-after', []), 1.25) == 1
    assert harness._compare(report('none-before', []), report('measured', [21.0]), 1.25) == 1
    assert harness._compare(report('empty', []), report('also-empty', []), 1.25) == 1
    assert 'NO: unmeasured' in capsys.readouterr().out


def test_compare_passes_only_measured_pages_within_the_limit_or_the_small_path_allowance(tmp_path, capsys):
    harness = _harness()

    def report(name, p95, *, failures=None, case='browse'):
        # A second, unchanged case follows, so each verdict holds beyond the first case read.
        cases = {case: {'latency_ms': [{'page': 1, 'p95': p95}], 'failures': failures or {}},
                 'recall': {'latency_ms': [{'page': 1, 'p95': 50.0}], 'failures': {}}}
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps({'cases': cases}), encoding='utf-8')
        return path

    baseline = report('baseline', 20.0)
    assert harness._compare(baseline, report('within', 25.0), 1.25) == 0
    assert harness._compare(baseline, report('slower', 30.0), 1.25) == 1
    assert '| browse | 1 | 20.0 | 30.0 | 1.50 | NO |' in capsys.readouterr().out
    assert harness._compare(baseline, report('small', 30.0), 1.25, added_ms=10, below_ms=50) == 0
    assert '| 1.50 | yes, +10.0 ms |' in capsys.readouterr().out
    assert harness._compare(report('large', 60.0), report('added', 70.0), 1.1, added_ms=10, below_ms=50) == 1
    # Failed or unmeasured calls never pass, however fast the answered ones were.
    assert harness._compare(baseline, report('failing', 10.0, failures={'retrieval_changed': 1}), 1.25) == 1
    assert 'NO: 1 failed calls' in capsys.readouterr().out
    assert harness._compare(baseline, report('silent', None, failures={'invalid_request': 40}), 1.25) == 1
    assert harness._compare(baseline, report('unmeasured', None), 1.25) == 1
    assert harness._compare(baseline, report('renamed', 20.0, case='timeline'), 1.25) == 1
    # A path the baseline could not answer is reported alone and must still answer every call.
    unanswered = report('old', None, failures={'invalid_request': 40})
    assert harness._compare(unanswered, report('new', 30.0), 1.25) == 0
    assert '| browse | 1 |  | 30.0 | new | new path |' in capsys.readouterr().out
    # So is one whose baseline answers a different question, when the run names it.
    assert harness._compare(baseline, report('changed', 90.0), 1.25, new_paths=('browse',)) == 0
    assert harness._compare(report('first', 20.0, case='a'), report('second', 90.0, case='a'), 1.25,
                            new_paths=('recall',)) == 1, 'a named path never excuses another case'
    # A named path read after another case counts as new too.
    slower_recall = tmp_path / 'slower-recall.json'
    slower_recall.write_text(json.dumps({'cases': {
        'browse': {'latency_ms': [{'page': 1, 'p95': 20.0}], 'failures': {}},
        'recall': {'latency_ms': [{'page': 1, 'p95': 90.0}], 'failures': {}}}}), encoding='utf-8')
    assert harness._compare(baseline, slower_recall, 1.25, new_paths=('recall',)) == 0
    assert harness._compare(baseline, slower_recall, 1.25) == 1
