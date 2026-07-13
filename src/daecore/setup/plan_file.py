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


KNOWN_TOP_LEVEL = {'version', 'hosts', 'agents_md'}
KNOWN_HOST_KEYS = {'enabled', 'scope'}
KNOWN_HOSTS = {'claude', 'codex', 'cursor', 'copilot'}
KNOWN_AGENTS_MD = {'enabled', 'on_singular_conflict'}


@dataclass
class ParsedPlan:
    """Result of reading + validating a plan YAML."""

    version: int = 1
    enabled_hosts: dict[str, bool] = field(default_factory=dict)
    host_scopes: dict[str, str] = field(default_factory=dict)
    agents_md_strategy: str = 'prefer-plural'


SAMPLE_PLAN_YAML = """# daecore setup plan v1
version: 1

hosts:
  claude:
    enabled: true
    scope: project
  codex:
    enabled: true
    scope: user
  cursor:
    enabled: false
    scope: project
  copilot:
    enabled: true

agents_md:
  enabled: true
  on_singular_conflict: prefer-plural
"""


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
        if host not in KNOWN_HOSTS:
            raise ValueError(f'Unknown host {host!r}; expected one of {sorted(KNOWN_HOSTS)}.')
        if not isinstance(host_cfg, dict):
            raise ValueError(f'`hosts.{host}` must be a mapping.')
        _reject_unknown_keys(host_cfg, KNOWN_HOST_KEYS, where=f'hosts.{host}')
        plan.enabled_hosts[host] = bool(host_cfg.get('enabled', True))
        plan.host_scopes[host] = str(host_cfg.get('scope', 'project'))

    agents_md = data.get('agents_md', {})
    if agents_md:
        _reject_unknown_keys(agents_md, KNOWN_AGENTS_MD, where='agents_md')
        # Presence of the block enables agents_md planning (parity with the
        # `hosts:` convention: listed → enabled unless `enabled: false`).
        # Without this the strategy below is unreachable — agents_md cannot be
        # turned on from a plan file otherwise.
        plan.enabled_hosts['agents_md'] = bool(agents_md.get('enabled', True))
        strategy = str(agents_md.get('on_singular_conflict', 'prefer-plural'))
        if strategy not in {'prefer-plural', 'mtime', 'all'}:
            raise ValueError(
                f'`agents_md.on_singular_conflict` must be one of '
                f'prefer-plural | mtime | all; got {strategy!r}.'
            )
        plan.agents_md_strategy = strategy

    return plan


def _reject_unknown_keys(d: dict, allowed: set[str], *, where: str) -> None:
    extras = set(d.keys()) - allowed
    if extras:
        raise ValueError(
            f'Unknown keys in {where}: {sorted(extras)}. '
            f'Allowed: {sorted(allowed)}.'
        )
