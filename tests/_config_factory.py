"""Test-only schema-v1 Config factory.

Production has one configuration loader: the installation
authority.  Tests that exercise lower-level Config parsing or build behavior
still need compact, isolated Config objects; this helper keeps that fixture
surface out of the shipped package.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

from daecore.config import (
    SOURCE_CONFIG_SCHEMA_VERSION,
    ConfigError,
    config_from_source_payload,
)


def config_section(name: str, section: dict):
    """One table of a source payload, as the config loader parses it."""
    payload = {
        'schema_version': SOURCE_CONFIG_SCHEMA_VERSION,
        'sources': [{'name': 'docs', 'path': 'docs'}],
        name: section,
    }
    return getattr(config_from_source_payload(payload, repo_root=Path('.')), name)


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
    return config_from_source_payload(data, config_path=target, repo_root=repo_root)
