"""Adopter setup config — `[setup.*]` blocks in `daecore.toml`.

The adopter's `daecore.toml` may carry a `[setup.daemon]` block. When the
file is absent or the block is missing, defaults ship with the package so
fresh installs work without forcing the adopter to author a config.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SetupConfig:
    """Parsed `[setup.*]` block from `daecore.toml`, with defaults applied."""

    daemon_port: int = 7424
    daemon_bind_host: str = '127.0.0.1'


def load_setup_config(path: Path | None = None) -> SetupConfig:
    """Read `daecore.toml` and return a `SetupConfig` with defaults filled.

    `path` may be omitted; when omitted the file is searched at
    `./daecore.toml` relative to CWD. Missing file → defaults.
    """
    target = path if path is not None else Path('daecore.toml')
    if not target.exists():
        return SetupConfig()

    raw = target.read_bytes()
    try:
        data = tomllib.loads(raw.decode('utf-8'))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(
            f'Failed to parse {target}: {exc}',
        ) from exc

    setup_section = data.get('setup', {}) if isinstance(data, dict) else {}
    daemon_section = setup_section.get('daemon', {})
    return SetupConfig(
        daemon_port=int(daemon_section.get('port', 7424)),
        daemon_bind_host=str(daemon_section.get('bind_host', '127.0.0.1')),
    )
