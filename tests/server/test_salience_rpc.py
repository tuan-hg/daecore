"""POST /salience/evaluate + /salience/reset — route decision logic.

Per the house convention (test_server_health): the Starlette closures are a
thin wrapper over JSONResponse; the testable surface is the module-level
``_salience_evaluate_sync`` / ``_salience_reset_sync`` decision helpers and the
``_recall_path_is_warm`` predicate.

Also carries the prereq-gate contract: warm recall p99 < 3s but the
cold-start tail reaches minutes, so a cold daemon must SKIP (``daemon_cold``)
rather than block a host event, and it must start a background warmup.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import server  # noqa: E402
from daecore.salience.engine import SalienceResult  # noqa: E402
from daecore.server import transport as server_daemon  # noqa: E402


def _cfg(enabled=True):
    return types.SimpleNamespace(salience=types.SimpleNamespace(enabled=enabled))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_salience_audit(tmp_path, monkeypatch):
    """Redirect the fire/nudge/skip audit log to a per-test tmp path so the
    route helper never writes the live ~/.daecore store during these tests."""
    monkeypatch.setenv('DAECORE_SALIENCE_LOG', '1')
    monkeypatch.setenv('DAECORE_SALIENCE_LOG_PATH', str(tmp_path / 'sal.jsonl'))


class _FakeEngine:
    def __init__(self, result):
        self._result = result
        self.reset_calls = []
        self.last_situation = None

    def evaluate(self, situation):
        self.last_situation = situation
        return self._result

    def reset_session(self, session_id):
        self.reset_calls.append(session_id)


def test_disabled_returns_disabled_skip(monkeypatch):
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=False))
    out = server_daemon._salience_evaluate_sync({'prompt': 'x'})
    assert out['skipped'] is True and out['skip_reason'] == 'disabled'
    assert out['system_reminder'] == '' and out['fired_rule_ids'] == []


def test_cold_daemon_skips_and_starts_warmup(monkeypatch):
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(server, '_recall_path_is_warm', lambda: False)
    started = []
    monkeypatch.setattr(server, '_start_salience_warm', lambda: started.append(True))
    out = server_daemon._salience_evaluate_sync({'prompt': 'x'})
    assert out['skip_reason'] == 'daemon_cold' and out['skipped'] is True
    assert started == [True], 'a cold skip must start exactly one background warmup'


def test_warm_enabled_fires_and_returns_shape(monkeypatch):
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(server, '_recall_path_is_warm', lambda: True)
    started = []
    monkeypatch.setattr(server, '_start_salience_warm', lambda: started.append(True))
    result = SalienceResult(
        system_reminder='<system-reminder>\n- [canonical] x\n</system-reminder>',
        fired_record_ids=('m1',), token_cost=12, reasons=(), decision='fire',
    )
    fake = _FakeEngine(result)
    monkeypatch.setattr(server, '_get_salience_engine', lambda: fake)
    out = server_daemon._salience_evaluate_sync({'prompt': 'verify decimal', 'session_id': 's1'})
    assert out['system_reminder'].startswith('<system-reminder>')
    assert out['fired_rule_ids'] == [] and out['fired_record_ids'] == ['m1']
    assert out['decision'] == 'fire'
    assert out['token_cost'] == 12 and out['skipped'] is False
    assert fake.last_situation.prompt == 'verify decimal'
    assert fake.last_situation.session_id == 's1'
    assert started == [], 'the warm path must not start another warmup'


def test_fs_refusal_degrades_to_explicit_skip_instead_of_http_failure(monkeypatch):
    from daecore.storage.fs_safety import StoreFsUnsafeError

    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(
        'daecore.storage.fs_safety.ensure_active_config_filesystems',
        lambda _config: (_ for _ in ()).throw(
            StoreFsUnsafeError('rule=cloud-tag; relocate first'),
        ),
        raising=False,
    )

    out = server_daemon._salience_evaluate_sync({'prompt': 'x'})

    assert out['skipped'] is True
    assert out['skip_reason'] == 'store_fs_unsafe'
    assert 'cloud-tag' in out['reasons'][0]


def test_audit_row_records_fired_ids_and_duration(monkeypatch):
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(server, '_recall_path_is_warm', lambda: True)
    monkeypatch.setattr(server, '_start_salience_warm', lambda: None)
    result = SalienceResult(
        system_reminder='<system-reminder>\n- [canonical] x\n</system-reminder>',
        fired_record_ids=('m1', 'm2'), token_cost=12, reasons=(), decision='fire',
    )
    monkeypatch.setattr(server, '_get_salience_engine', lambda: _FakeEngine(result))
    server_daemon._salience_evaluate_sync({'prompt': 'verify decimal', 'session_id': 's1'})
    from daecore.observability import salience_audit
    row = salience_audit.read_entries(limit=1)[0]
    assert row['fired_record_ids'] == ['m1', 'm2']
    assert isinstance(row['duration_ms'], int) and row['duration_ms'] >= 0


def test_audit_row_records_corpus_workspace_unresolved(monkeypatch):
    # The engine's audit signal must reach the salience_decisions.jsonl row —
    # proves transport forwards SalienceResult.corpus_workspace_unresolved,
    # not just that the engine populates it (that's test_engine.py's job).
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(server, '_recall_path_is_warm', lambda: True)
    monkeypatch.setattr(server, '_start_salience_warm', lambda: None)
    result = SalienceResult(
        system_reminder='<system-reminder>\n- [canonical] x\n</system-reminder>',
        fired_record_ids=('m1',), token_cost=12, reasons=(), decision='fire',
        corpus_workspace_unresolved=True,
    )
    monkeypatch.setattr(server, '_get_salience_engine', lambda: _FakeEngine(result))
    server_daemon._salience_evaluate_sync({'prompt': 'verify decimal', 'session_id': 's1'})
    from daecore.observability import salience_audit
    row = salience_audit.read_entries(limit=1)[0]
    assert row['corpus_workspace_unresolved'] is True


def test_audit_row_omits_corpus_workspace_unresolved_when_resolved(monkeypatch):
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(server, '_recall_path_is_warm', lambda: True)
    monkeypatch.setattr(server, '_start_salience_warm', lambda: None)
    result = SalienceResult(
        system_reminder='<system-reminder>\n- [canonical] x\n</system-reminder>',
        fired_record_ids=('m1',), token_cost=12, reasons=(), decision='fire',
    )
    monkeypatch.setattr(server, '_get_salience_engine', lambda: _FakeEngine(result))
    server_daemon._salience_evaluate_sync({'prompt': 'verify decimal', 'session_id': 's1'})
    from daecore.observability import salience_audit
    row = salience_audit.read_entries(limit=1)[0]
    assert 'corpus_workspace_unresolved' not in row


def test_audit_row_omits_fired_record_ids_on_skip(monkeypatch):
    # duration_ms is measured for every real outcome (fire/nudge/skip alike);
    # fired_record_ids is only meaningful on a fire and is omitted otherwise.
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(server, '_recall_path_is_warm', lambda: True)
    monkeypatch.setattr(server, '_start_salience_warm', lambda: None)
    result = SalienceResult(
        reasons=('context_pressure_skip',), skipped=True, skip_reason='context_pressure_skip',
    )
    monkeypatch.setattr(server, '_get_salience_engine', lambda: _FakeEngine(result))
    server_daemon._salience_evaluate_sync({'prompt': 'x'})
    from daecore.observability import salience_audit
    row = salience_audit.read_entries(limit=1)[0]
    assert 'fired_record_ids' not in row
    assert 'duration_ms' in row


def test_nudge_decision_passes_through(monkeypatch):
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(server, '_recall_path_is_warm', lambda: True)
    monkeypatch.setattr(server, '_start_salience_warm', lambda: None)
    result = SalienceResult(
        system_reminder='<system-reminder>\n- Consider: query Daecore\n</system-reminder>',
        token_cost=20, decision='nudge',
    )
    monkeypatch.setattr(server, '_get_salience_engine', lambda: _FakeEngine(result))
    out = server_daemon._salience_evaluate_sync({'prompt': 'x'})
    assert out['decision'] == 'nudge'
    assert out['fired_record_ids'] == []
    assert out['system_reminder'].startswith('<system-reminder>')


def test_engine_skip_envelope_passes_through(monkeypatch):
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(server, '_recall_path_is_warm', lambda: True)
    monkeypatch.setattr(server, '_start_salience_warm', lambda: None)
    result = SalienceResult(
        reasons=('context_pressure_skip',), skipped=True, skip_reason='context_pressure_skip',
    )
    monkeypatch.setattr(server, '_get_salience_engine', lambda: _FakeEngine(result))
    out = server_daemon._salience_evaluate_sync({'prompt': 'x'})
    assert out['skipped'] is True and out['skip_reason'] == 'context_pressure_skip'


def test_non_dict_payload_is_safe(monkeypatch):
    monkeypatch.setattr(server, '_get_config', lambda: _cfg(enabled=True))
    monkeypatch.setattr(server, '_recall_path_is_warm', lambda: True)
    monkeypatch.setattr(server, '_start_salience_warm', lambda: None)
    monkeypatch.setattr(server, '_get_salience_engine', lambda: _FakeEngine(SalienceResult()))
    out = server_daemon._salience_evaluate_sync(['not', 'a', 'dict'])
    assert 'system_reminder' in out  # coerced to {} → empty situation, no crash


def test_reset_noop_when_engine_unbuilt(monkeypatch):
    monkeypatch.setattr(server._state, '_salience_engine', None, raising=False)
    out = server_daemon._salience_reset_sync('s1')
    assert out == {'ok': True, 'session_id': 's1'}


def test_reset_clears_session_when_engine_present(monkeypatch):
    fake = _FakeEngine(SalienceResult())
    monkeypatch.setattr(server._state, '_salience_engine', fake, raising=False)
    out = server_daemon._salience_reset_sync('s9')
    assert fake.reset_calls == ['s9'] and out['session_id'] == 's9'


def test_locked_reset_is_inert(monkeypatch):
    from daecore.security import lock_state

    fake = _FakeEngine(SalienceResult())
    monkeypatch.setattr(server._state, '_salience_engine', fake, raising=False)
    lock_state.set_locked('test key unavailable')
    try:
        out = server_daemon._salience_reset_sync('s9')
    finally:
        lock_state.clear_locked()

    assert out == {
        'ok': False,
        'session_id': 's9',
        'skipped': True,
        'skip_reason': 'store_locked',
    }
    assert fake.reset_calls == []


class _SyncThread:
    """Runs the target synchronously on .start() for deterministic warmup tests."""
    def __init__(self, *, target, name=None, daemon=None):
        self._target = target

    def start(self):
        self._target()


def test_warm_start_resets_flag_on_failure(monkeypatch):
    # A transient warm failure must not permanently strand salience in
    # legacy-only mode. The single-start guard resets so a later cold skip retries.
    from daecore.server import lifecycle

    def _boom():
        raise RuntimeError('warm boom')

    monkeypatch.setattr(server._state, '_salience_warm_start_started', False, raising=False)
    monkeypatch.setattr(lifecycle, '_get_searcher', _boom)
    monkeypatch.setattr(lifecycle.threading, 'Thread', _SyncThread)
    server._start_salience_warm()
    assert server._state._salience_warm_start_started is False  # retryable after failure


def test_warm_start_runs_once_on_success(monkeypatch):
    from daecore.server import lifecycle
    calls = []
    monkeypatch.setattr(server._state, '_salience_warm_start_started', False, raising=False)
    monkeypatch.setattr(lifecycle, '_get_searcher', lambda: calls.append('s'))
    monkeypatch.setattr(lifecycle, '_get_model', lambda: calls.append('m'))
    monkeypatch.setattr(lifecycle.threading, 'Thread', _SyncThread)
    server._start_salience_warm()
    server._start_salience_warm()  # second call is a no-op while the guard holds
    assert calls == ['s', 'm']  # warmed exactly once
    assert server._state._salience_warm_start_started is True


def test_recall_warmth_predicate_fail_closed(monkeypatch):
    # Fresh daemon: both singletons None -> cold. Warm requires BOTH the query
    # embedder and searcher.
    monkeypatch.setattr(server._state, '_model', None, raising=False)
    monkeypatch.setattr(server._state, '_searcher', None, raising=False)
    assert server._recall_path_is_warm() is False
    monkeypatch.setattr(server._state, '_model', object(), raising=False)
    assert server._recall_path_is_warm() is False  # searcher still cold
    monkeypatch.setattr(server._state, '_searcher', object(), raising=False)
    assert server._recall_path_is_warm() is True
