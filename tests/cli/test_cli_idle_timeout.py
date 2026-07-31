"""Item 10 — idle-timeout env+config precedence and 8h default."""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        mod = types.ModuleType('sqlite_vec')
        mod.load = lambda _conn: None
        mod.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = mod


_stub_sqlite_vec()

# The canonical argparse default — validated against the built parser below.
_EXPECTED_DEFAULT = 28800


class ArgparseDefaultTests:
    def test_default_constant_is_28800(self):
        """The built parser's --idle-timeout-sec argparse default is 28800."""
        import argparse

        from daecore.cli.parser import build_parser

        root = build_parser()
        sub = next(
            action for action in root._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        serve = sub.choices['serve']
        idle_action = next(
            action for action in serve._actions
            if action.dest == 'idle_timeout_sec'
        )
        assert idle_action.default == _EXPECTED_DEFAULT, (
            "Expected argparse default=28800 for --idle-timeout-sec"
        )

    def test_resolve_returns_argparse_default_when_no_overrides(self, monkeypatch, tmp_path):
        """_resolve_idle_timeout falls through to argparse default when nothing overrides."""
        monkeypatch.delenv('DAECORE_IDLE_TIMEOUT_SEC', raising=False)
        # Point config at a missing file so load_config falls back gracefully.
        monkeypatch.setenv('DAECORE_CONFIG', str(tmp_path / 'missing.toml'))
        from daecore.cli import _resolve_idle_timeout
        result = _resolve_idle_timeout(_EXPECTED_DEFAULT)
        assert result == _EXPECTED_DEFAULT


class EnvOverrideTests:
    def test_env_beats_argparse_default(self, monkeypatch, tmp_path):
        """DAECORE_IDLE_TIMEOUT_SEC overrides argparse default."""
        monkeypatch.setenv('DAECORE_IDLE_TIMEOUT_SEC', '7200')
        monkeypatch.setenv('DAECORE_CONFIG', str(tmp_path / 'missing.toml'))

        from daecore.cli import _resolve_idle_timeout
        result = _resolve_idle_timeout(28800)
        assert result == 7200

    def test_env_beats_config_value(self, monkeypatch, tmp_path):
        """Env var wins even when daecore.toml has [daemon].idle_timeout_sec."""
        toml_content = (
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "docs"\n'
            '[daemon]\nidle_timeout_sec = 3600\n'
        )
        cfg_path = tmp_path / 'daecore.toml'
        cfg_path.write_text(toml_content, encoding='utf-8')
        monkeypatch.setenv('DAECORE_IDLE_TIMEOUT_SEC', '9999')
        monkeypatch.setenv('DAECORE_CONFIG', str(cfg_path))

        from daecore.cli import _resolve_idle_timeout
        result = _resolve_idle_timeout(28800)
        assert result == 9999


class ConfigOverrideTests:
    def test_config_beats_argparse_default(self, monkeypatch, tmp_path):
        """[daemon].idle_timeout_sec overrides argparse default when no env var."""
        toml_content = (
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "docs"\n'
            '[daemon]\nidle_timeout_sec = 14400\n'
        )
        cfg_path = tmp_path / 'daecore.toml'
        cfg_path.write_text(toml_content, encoding='utf-8')
        monkeypatch.delenv('DAECORE_IDLE_TIMEOUT_SEC', raising=False)
        monkeypatch.setenv('DAECORE_CONFIG', str(cfg_path))

        from daecore.cli import _resolve_idle_timeout
        result = _resolve_idle_timeout(28800)
        assert result == 14400

    def test_zero_in_config_disables(self, monkeypatch, tmp_path):
        """idle_timeout_sec = 0 in toml disables idle shutdown."""
        toml_content = (
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "docs"\n'
            '[daemon]\nidle_timeout_sec = 0\n'
        )
        cfg_path = tmp_path / 'daecore.toml'
        cfg_path.write_text(toml_content, encoding='utf-8')
        monkeypatch.delenv('DAECORE_IDLE_TIMEOUT_SEC', raising=False)
        monkeypatch.setenv('DAECORE_CONFIG', str(cfg_path))

        from daecore.cli import _resolve_idle_timeout
        result = _resolve_idle_timeout(28800)
        assert result == 0


class EnvEdgeCaseTests:
    def test_zero_in_env_disables(self, monkeypatch, tmp_path):
        """DAECORE_IDLE_TIMEOUT_SEC=0 disables idle shutdown."""
        monkeypatch.setenv('DAECORE_IDLE_TIMEOUT_SEC', '0')
        monkeypatch.setenv('DAECORE_CONFIG', str(tmp_path / 'missing.toml'))
        from daecore.cli import _resolve_idle_timeout
        assert _resolve_idle_timeout(28800) == 0

    def test_invalid_env_warns_and_falls_through(self, monkeypatch, tmp_path, capsys):
        """Non-integer env value WARNs and falls through to lower-precedence sources."""
        monkeypatch.setenv('DAECORE_IDLE_TIMEOUT_SEC', 'not-a-number')
        monkeypatch.setenv('DAECORE_CONFIG', str(tmp_path / 'missing.toml'))
        from daecore.cli import _resolve_idle_timeout
        result = _resolve_idle_timeout(28800)
        # Must fall through to argparse default, not crash.
        assert result == 28800
        captured = capsys.readouterr()
        # WARN emitted to stderr or stdout (production code prints to stderr).
        assert 'DAECORE_IDLE_TIMEOUT_SEC' in (captured.err + captured.out)
