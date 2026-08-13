"""Test-only schema-v1 Config factory.

Production has one configuration loader: the schema-v2 installation
authority.  Tests that exercise lower-level Config parsing or build behavior
still need compact, isolated Config objects; this helper keeps that fixture
surface out of the shipped package.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

from daecore.config.loader import _build_config
from daecore.config.schema import ConfigError


def load_test_config(
    config_path: str | Path,
    *,
    repo_root: str | Path | None = None,
):
    target = Path(config_path).expanduser().resolve()
    try:
        with target.open('rb') as stream:
            data = tomllib.load(stream)
    except FileNotFoundError as exc:
        raise ConfigError(f'test config not found at {target}') from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f'{target}: invalid TOML: {exc}') from exc
    explicit_root = Path(repo_root) if repo_root is not None else None
    return _build_config(data, target, explicit_root)
