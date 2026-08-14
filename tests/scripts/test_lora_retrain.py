"""Production-script integration checks for the global configuration API."""
from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_negative_mining_resolves_the_global_authority_with_keyword_intent(
    tmp_path, monkeypatch,
):
    from daecore import config as config_module
    from daecore import storage
    from scripts import lora_retrain

    pairs = tmp_path / 'pairs.jsonl'
    pairs.write_text('', encoding='utf-8')
    monkeypatch.setattr(lora_retrain, 'PAIRS_PATH', pairs)

    class _Connection:
        def execute(self, *_args, **_kwargs):
            return self

        def fetchall(self):
            return []

        def close(self):
            return None

    monkeypatch.setattr(storage, 'open_db', lambda _path: _Connection())
    captured = {}

    class _StopAfterConfig(Exception):
        pass

    def load_config(*args, **kwargs):
        captured['args'] = args
        captured['kwargs'] = kwargs
        raise _StopAfterConfig

    monkeypatch.setattr(config_module, 'load_config', load_config)

    with pytest.raises(_StopAfterConfig):
        lora_retrain.cmd_mine_neg(SimpleNamespace())

    assert captured == {
        'args': (),
        'kwargs': {'repo_root': lora_retrain.REPO_ROOT},
    }
