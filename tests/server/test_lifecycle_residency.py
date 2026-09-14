"""The daemon defers builds that need an exclusive maintenance window."""
from __future__ import annotations

import json

import pytest

from daecore.inference.residency import (
    BuildClass,
    ResidencyDecision,
    ResidencyEscalationRequired,
    ResidencyMode,
)
from daecore.observability import query_log
from daecore.operations import resource_posture as rp
from daecore.retrieval import rebuild
from daecore.server.lifecycle import ServingContext
from tests._helpers.serving_index import config_for_index


def decision(mode: ResidencyMode) -> ResidencyDecision:
    return ResidencyDecision(
        mode=mode,
        rule="test-rule",
        reason="test reason for the operator",
        build_class=BuildClass.FULL,
        vram_total_mb=4096.0,
        vram_free_mb=128.0,
        ram_total_mb=8192.0,
        ram_available_mb=2048.0,
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        quantized_free_mb=0.0,
        profile_used=False,
        override=None,
    )


@pytest.mark.parametrize('mode', ['before-build', 'during-build', 'success', 'failure'])
def test_rebuild_preserves_or_clears_the_durable_deferral(tmp_path, monkeypatch, mode):
    config = config_for_index(tmp_path / 'index.db')
    rp.record_daemon_residency_skip(config, decision(ResidencyMode.OFFLINE_REQUIRED))
    calls = []

    def build(*_args, **_kwargs):
        calls.append(True)
        if mode == 'during-build':
            raise ResidencyEscalationRequired(decision(ResidencyMode.OFFLINE_REQUIRED))
        if mode == 'failure':
            raise OSError('publication failed')
        return {'chunk_count': 5}

    monkeypatch.setattr(rebuild, 'rebuild_while_leased', build)
    monkeypatch.setattr(rp, 'decide_daemon_build_residency', lambda _c: decision(
        ResidencyMode.OFFLINE_REQUIRED if mode == 'before-build' else ResidencyMode.SEQUENTIAL,
    ))
    with ServingContext(config) as serving:
        assert serving.rebuild() is (mode == 'success')
    assert len(calls) == (0 if mode == 'before-build' else 1)
    record = rp.read_daemon_residency_skip(config)
    assert (record is None) is (mode == 'success')
    if record is not None:
        assert record['mode'] == 'offline-required'
    log = query_log.reindex_log_path()
    events = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
    assert [row['error'] for row in events] == (['build failed: OSError'] if mode == 'failure' else [])


def test_daemon_reports_when_the_durable_skip_cannot_be_written(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rp, 'decide_daemon_build_residency', lambda _c: decision(ResidencyMode.OFFLINE_REQUIRED))
    monkeypatch.setattr(rp, 'record_daemon_residency_skip', lambda *_a: False)
    monkeypatch.setattr(rebuild, 'rebuild_while_leased', lambda *_a: pytest.fail('deferred build executed'))
    with ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        assert serving.rebuild() is False
    assert 'residency skip marker could not be recorded' in capsys.readouterr().err
