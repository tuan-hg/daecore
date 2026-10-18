"""Only a past snapshot within the capture interval can suppress detection."""
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from daecore.daemon import drift_state


@pytest.mark.parametrize('age,refresh', [(-3600, True), (0, False), (599, False), (600, True)])
@pytest.mark.parametrize('naive', [False, True])
def test_cli_capture_uses_only_recent_past_snapshots(tmp_path, monkeypatch, age, refresh, naive):
    now = datetime(2026, 10, 17, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(drift_state, 'datetime', Clock)
    captured = now - timedelta(seconds=age)
    if naive:
        captured = captured.replace(tzinfo=None)
    path = tmp_path / 'drift-state.json'
    path.write_text(json.dumps({'captured_at': captured.isoformat()}))
    capture = Mock(return_value=drift_state.DriftSnapshot(now.isoformat(), 'cli'))
    monkeypatch.setattr(drift_state, 'capture', capture)
    config = object()

    result = drift_state.capture_cli_preamble(config, path=path)

    if refresh:
        capture.assert_called_once_with(config, source='cli', include_store_axis=False, environ=None, path=path)
        assert result is capture.return_value
    else:
        capture.assert_not_called()
        assert result.captured_at == captured.isoformat()


@pytest.mark.parametrize('captured', ['invalid timestamp', None, 123])
def test_cli_capture_replaces_unusable_timestamps(tmp_path, monkeypatch, captured):
    path = tmp_path / 'drift-state.json'
    path.write_text(json.dumps({'captured_at': captured}))
    capture = Mock(return_value=None)
    monkeypatch.setattr(drift_state, 'capture', capture)
    assert drift_state.capture_cli_preamble(object(), path=path) is None
    capture.assert_called_once()
