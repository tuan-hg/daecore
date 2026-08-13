"""Isolation for config-loader tests.

``load_config`` reads ``DAECORE_HOME`` and a small set of runtime controls.
This fixture selects a fresh installation and clears current or retired names
that individual negative tests may set so cases stay independent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import paths  # noqa: E402

_CLEARED_ENV = (
    'DAECORE_CONFIG',
    'DAECORE_INDEX',
    'DAECORE_EMBED_MODEL',
    'DAECORE_RERANKER',
    'DAECORE_MEMORY_HOME',
    'DAECORE_SALIENCE_ENABLED',
    'DAECORE_ADVISORY_TOKEN_BUDGET',
    'DAECORE_NUDGE_COOLDOWN_SECONDS',
)


@pytest.fixture(autouse=True)
def _isolate_config_env(monkeypatch, tmp_path):
    home = tmp_path / 'daecore_home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    for name in _CLEARED_ENV:
        monkeypatch.delenv(name, raising=False)
    assert paths.paths_equal(paths.home(), home), (
        f'DAECORE_HOME isolation failed: {paths.home()!r} != {home!r}'
    )
    yield home
