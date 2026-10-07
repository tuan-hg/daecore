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


def test_compare_fails_only_when_a_p95_exceeds_the_limit(tmp_path, capsys):
    harness = _harness()

    def report(name, p95):
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps({'cases': {'browse': {'latency_ms': [{'page': 1, 'p95': p95}]}}}),
                        encoding='utf-8')
        return path

    baseline = report('baseline', 100.0)
    assert harness._compare(baseline, report('within', 125.0), 1.25) == 0
    assert harness._compare(baseline, report('slower', 126.0), 1.25) == 1
    assert '| browse | 1 | 100.0 | 126.0 | 1.26 | NO |' in capsys.readouterr().out
