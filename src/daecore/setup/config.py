"""Adopter setup config — `[setup.*]` blocks in `daecore.toml`.

The adopter's `daecore.toml` may carry `[setup.risk_domains]` /
`[setup.injector]` blocks (§6 of the design pin). When the file is
absent or the blocks are missing, defaults ship with the package so
fresh installs work without forcing the adopter to author a config.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover — Python <3.11 not supported by daecore but kept for clarity
    import tomli as tomllib  # type: ignore[no-redef]


DEFAULT_RISK_DOMAINS: dict[str, list[str]] = {
    'money_movement': ['webhook', 'ledger', 'payout', 'refund', 'settlement', 'transfer'],
    'auth_session': ['auth', 'session', 'jwt', 'cookie', 'csrf', 'guard', 'permission'],
    'data_schema': ['migration', 'schema', 'rls', 'trigger', 'partition', 'index', 'column'],
    'external_apis': ['stripe', 'plaid', 'twilio', 'sumsub', 'kyc', 'webhook'],
    'concurrency': ['lock', 'mutex', 'race', 'transaction', 'isolation', 'deadlock'],
}


@dataclass(frozen=True)
class InjectorConfig:
    """Toggles consumed by the per-prompt injection hook."""

    fire_on_planning: bool = True
    fire_on_actionable: bool = True


@dataclass(frozen=True)
class SetupConfig:
    """Parsed `[setup.*]` block from `daecore.toml`, with defaults applied."""

    risk_domains: dict[str, list[str]] = field(default_factory=lambda: dict(DEFAULT_RISK_DOMAINS))
    injector: InjectorConfig = field(default_factory=InjectorConfig)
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
    risk_section = setup_section.get('risk_domains', {})
    if isinstance(risk_section, dict) and risk_section:
        risk_domains = {
            str(k): [str(x) for x in v]
            for k, v in risk_section.items()
            if isinstance(v, list)
        }
    else:
        risk_domains = dict(DEFAULT_RISK_DOMAINS)

    injector_section = setup_section.get('injector', {})
    injector = InjectorConfig(
        fire_on_planning=bool(injector_section.get('fire_on_planning', True)),
        fire_on_actionable=bool(injector_section.get('fire_on_actionable', True)),
    )

    daemon_section = setup_section.get('daemon', {})
    return SetupConfig(
        risk_domains=risk_domains,
        injector=injector,
        daemon_port=int(daemon_section.get('port', 7424)),
        daemon_bind_host=str(daemon_section.get('bind_host', '127.0.0.1')),
    )
