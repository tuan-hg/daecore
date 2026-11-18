"""Plan file (YAML) — declarative spec for non-interactive setup.

Unknown keys raise rather than silent-ignore so a
typo in a plan file is caught immediately instead of disabling a host
without notice.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
except ImportError as exc:  # pragma: no cover — package extra not installed
    raise ImportError(
        'PyYAML is required for `--plan`. Install with `pip install daecore[setup]` '
        'or `pip install pyyaml` directly.'
    ) from exc

from .hosts import HOST_KEYS

KNOWN_TOP_LEVEL = {'version', 'hosts'}
KNOWN_HOST_KEYS = {'enabled'}


@dataclass
class ParsedPlan:
    """Result of reading + validating a plan YAML."""

    version: int = 1
    enabled_hosts: dict[str, bool] = field(default_factory=dict)


def load_plan_file(path: Path) -> ParsedPlan:
    """Read + validate a plan YAML from `path` (or stdin when `path == Path('-')`).

    Unknown keys raise `ValueError` so typos surface immediately.
    """
    if str(path) == '-':
        raw = sys.stdin.read()
    else:
        raw = path.read_text(encoding='utf-8')
    return _parse_plan_text(raw)


def _parse_plan_text(text: str) -> ParsedPlan:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError('Plan file root must be a mapping.')

    _reject_unknown_keys(data, KNOWN_TOP_LEVEL, where='root')

    version = int(data.get('version', 1))
    if version != 1:
        raise ValueError(f'Unsupported plan version: {version} (expected 1).')

    plan = ParsedPlan(version=version)

    hosts = data.get('hosts', {})
    if not isinstance(hosts, dict):
        raise ValueError('`hosts:` must be a mapping.')
    for host, host_cfg in hosts.items():
        if host not in HOST_KEYS:
            raise ValueError(f'Unknown host {host!r}; expected one of {sorted(HOST_KEYS)}.')
        if not isinstance(host_cfg, dict):
            raise ValueError(f'`hosts.{host}` must be a mapping.')
        _reject_unknown_keys(host_cfg, KNOWN_HOST_KEYS, where=f'hosts.{host}')
        enabled = host_cfg.get('enabled', True)
        if not isinstance(enabled, bool):
            raise ValueError(f'`hosts.{host}.enabled` must be a YAML boolean: use true or false without quotes.')
        plan.enabled_hosts[host] = enabled

    return plan


def _reject_unknown_keys(d: dict, allowed: set[str], *, where: str) -> None:
    extras = set(d.keys()) - allowed
    if extras:
        raise ValueError(
            f'Unknown keys in {where}: {sorted(extras)}. '
            f'Allowed: {sorted(allowed)}.'
        )
