"""Plan file (YAML) — declarative spec for non-interactive setup.

See design pin §3.5. Unknown keys raise rather than silent-ignore so a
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


KNOWN_TOP_LEVEL = {'version', 'hosts', 'agents_md', 'daemon', 'risk_domains', 'post_install'}
KNOWN_HOST_KEYS = {'enabled', 'scope'}
KNOWN_HOSTS = {'claude', 'codex', 'cursor', 'copilot'}
KNOWN_AGENTS_MD = {'preferred_filename', 'on_singular_conflict'}
KNOWN_DAEMON = {'port', 'bind_host'}
KNOWN_RISK = {'source', 'inline'}
KNOWN_POST = {'start_daemon_check'}


@dataclass
class ParsedPlan:
    """Result of reading + validating a plan YAML."""

    version: int = 1
    enabled_hosts: dict[str, bool] = field(default_factory=dict)
    host_scopes: dict[str, str] = field(default_factory=dict)
    agents_md_strategy: str = 'prefer-plural'
    daemon_port: int = 7424
    daemon_bind_host: str = '127.0.0.1'
    risk_source: str = 'daecore.toml'
    inline_risk_domains: dict[str, list[str]] | None = None
    start_daemon_check: bool = True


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
  preferred_filename: AGENTS.md
  on_singular_conflict: prefer-plural

daemon:
  port: 7424
  bind_host: 127.0.0.1

risk_domains:
  source: daecore.toml

post_install:
  start_daemon_check: true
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
        strategy = str(agents_md.get('on_singular_conflict', 'prefer-plural'))
        if strategy not in {'prefer-plural', 'mtime', 'all'}:
            raise ValueError(
                f'`agents_md.on_singular_conflict` must be one of '
                f'prefer-plural | mtime | all; got {strategy!r}.'
            )
        plan.agents_md_strategy = strategy

    daemon = data.get('daemon', {})
    if daemon:
        _reject_unknown_keys(daemon, KNOWN_DAEMON, where='daemon')
        plan.daemon_port = int(daemon.get('port', 7424))
        plan.daemon_bind_host = str(daemon.get('bind_host', '127.0.0.1'))

    risk = data.get('risk_domains', {})
    if risk:
        _reject_unknown_keys(risk, KNOWN_RISK, where='risk_domains')
        source = str(risk.get('source', 'daecore.toml'))
        if source not in {'daecore.toml', 'inline'}:
            raise ValueError(
                f'`risk_domains.source` must be `daecore.toml` or `inline`; got {source!r}.'
            )
        plan.risk_source = source
        if source == 'inline':
            inline = risk.get('inline', {})
            if not isinstance(inline, dict):
                raise ValueError('`risk_domains.inline` must be a mapping when source=inline.')
            plan.inline_risk_domains = {
                str(k): [str(x) for x in v]
                for k, v in inline.items()
                if isinstance(v, list)
            }

    post = data.get('post_install', {})
    if post:
        _reject_unknown_keys(post, KNOWN_POST, where='post_install')
        plan.start_daemon_check = bool(post.get('start_daemon_check', True))

    return plan


def _reject_unknown_keys(d: dict, allowed: set[str], *, where: str) -> None:
    extras = set(d.keys()) - allowed
    if extras:
        raise ValueError(
            f'Unknown keys in {where}: {sorted(extras)}. '
            f'Allowed: {sorted(allowed)}.'
        )
