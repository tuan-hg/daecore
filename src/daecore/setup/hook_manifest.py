"""One authority for every managed executable hook file.

`daecore setup` copies a small set of Node hook scripts into the host
directories of Claude Code, Cursor, and Codex. Six surfaces need to agree on
that set — deployment, host registration teardown, project-copy detection,
install orphan repair, Doctor sentinel inspection, and the drift audit's
filename heuristic — and each one used to restate it. This module holds the
set once. Consumers derive filesystem paths through :func:`hook_path`;
nothing else may restate a filename.

Host patch templates keep ownership of registration *syntax* — which event a
hook binds to, its matcher, and its timeout. What lives here is the
registration's *identity*: the sentinel a teardown removes by, and the
document coordinate it sits at. `tests/setup/test_hook_manifest.py` proves the
two agree as exact sets.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

HOSTS: tuple[str, ...] = ('claude', 'cursor', 'codex')
SCOPES: tuple[str, ...] = ('user', 'project')


@dataclass(frozen=True, slots=True)
class HookRegistration:
    """How a host config refers to one hook, as identity rather than syntax.

    ``pointer`` is the JSON pointer the entry lives at for JSON hosts, and
    ``None`` for Codex, whose sentinel-marked TOML blocks are located by
    sentinel alone.
    """

    sentinel: str
    pointer: str | None = None


@dataclass(frozen=True, slots=True)
class ManagedHook:
    """One managed executable hook file.

    ``source`` is a packaged template path relative to the setup template
    root. Shared template bytes may realise more than one host target — the
    Claude session banner, the Cursor bind hook, and the Codex bind hook all
    render from ``shared/host-context-bind.js`` under different ownership keys.
    """

    host: str
    target: str
    """Installed path relative to the host root, POSIX-separated."""
    ownership_key: str
    """The `_daecore_owned` key the installed file carries, without `@version`."""
    scopes: tuple[str, ...]
    source: str
    registration: HookRegistration | None = None

    @property
    def subdir(self) -> str:
        """Directory component below the host hooks root (`''` when flat)."""
        parts = self.target.split('/')
        return '/'.join(parts[1:-1])

    @property
    def filename(self) -> str:
        return self.target.rsplit('/', 1)[-1]


_CLAUDE_HOOKS = 'hooks'
_SHARED_BIND = 'shared/host-context-bind.js'
_CLAUDE_TEMPLATES = 'claude-code/hooks'
_BOTH_SCOPES = ('user', 'project')

ACTIVE_HOOKS: tuple[ManagedHook, ...] = (
    ManagedHook(
        host='claude',
        source=_SHARED_BIND,
        target=f'{_CLAUDE_HOOKS}/session/session-daecore-first-banner.js',
        ownership_key='claude.hooks.session-start-banner',
        scopes=_BOTH_SCOPES,
        registration=HookRegistration(
            'claude.hooks.session-start-banner@1', '/hooks/SessionStart',
        ),
    ),
    ManagedHook(
        host='claude',
        source=f'{_CLAUDE_TEMPLATES}/session/session-start-daecore-daemon.js',
        target=f'{_CLAUDE_HOOKS}/session/session-start-daecore-daemon.js',
        ownership_key='claude.hooks.session-daemon-autostart',
        scopes=_BOTH_SCOPES,
        registration=HookRegistration(
            'claude.hooks.session-daemon-autostart@1', '/hooks/SessionStart',
        ),
    ),
    ManagedHook(
        host='claude',
        source=f'{_CLAUDE_TEMPLATES}/pre/pre-daecore-subagent-reminder.js',
        target=f'{_CLAUDE_HOOKS}/pre/pre-daecore-subagent-reminder.js',
        ownership_key='claude.hooks.pre-agent-daecore-reminder',
        scopes=_BOTH_SCOPES,
        registration=HookRegistration(
            'claude.hooks.pre-agent-daecore-reminder@1', '/hooks/PreToolUse',
        ),
    ),
    ManagedHook(
        host='cursor',
        source=_SHARED_BIND,
        target='hooks/daecore-context-bind.js',
        ownership_key='cursor.hooks.session-context-bind',
        scopes=_BOTH_SCOPES,
        registration=HookRegistration(
            'cursor.hooks.session-context-bind@1', '/hooks/sessionStart',
        ),
    ),
    # Codex is user-scope only: setup repairs an existing project-local Codex
    # config but never creates one, so no project-scope hook is ever deployed.
    ManagedHook(
        host='codex',
        source=_SHARED_BIND,
        target='hooks/daecore-context-bind.js',
        ownership_key='codex.hooks.session-context-bind',
        scopes=('user',),
        registration=HookRegistration('codex.hooks.session-context-bind@1'),
    ),
)

def active_hooks(host: str, *, scope: str | None = None) -> tuple[ManagedHook, ...]:
    """Every active entry for ``host``, optionally narrowed to one scope."""
    return _select(ACTIVE_HOOKS, host, scope)


def _select(
    entries: tuple[ManagedHook, ...], host: str, scope: str | None,
) -> tuple[ManagedHook, ...]:
    if host not in HOSTS:
        raise ValueError(f'unknown managed-hook host {host!r}; expected {HOSTS}')
    if scope is not None and scope not in SCOPES:
        raise ValueError(f'unknown scope {scope!r}; expected {SCOPES}')
    return tuple(
        entry for entry in entries
        if entry.host == host and (scope is None or scope in entry.scopes)
    )


def host_root(host: str, *, scope: str, project_root: Path | None = None) -> Path:
    """Directory the host reads its hooks from, for one install scope.

    Codex resolves through ``paths.codex_config_home`` rather than a hardcoded
    ``~/.codex``: with ``CODEX_HOME`` set, that is the only directory Codex
    itself reads, and a teardown aimed at the default would leave the hook it
    installed behind.
    """
    if host not in HOSTS:
        raise ValueError(f'unknown managed-hook host {host!r}; expected {HOSTS}')
    if scope not in SCOPES:
        raise ValueError(f'unknown scope {scope!r}; expected {SCOPES}')
    if host == 'codex':
        if scope != 'user':
            raise ValueError('Codex hooks are user-scope only')
        from daecore.paths import codex_config_home
        return codex_config_home()
    if scope == 'user':
        base = Path.home()
    elif project_root is None:
        raise ValueError('project scope requires a project_root')
    else:
        base = Path(project_root)
    return base / ('.claude' if host == 'claude' else '.cursor')


def hook_path(
    entry: ManagedHook, *, scope: str, project_root: Path | None = None,
) -> Path:
    """Absolute installed path of one managed hook at one scope."""
    if scope not in entry.scopes:
        raise ValueError(
            f'{entry.host} hook {entry.target!r} has no {scope}-scope target',
        )
    root = host_root(entry.host, scope=scope, project_root=project_root)
    return root.joinpath(*entry.target.split('/'))


def source_path(entry: ManagedHook) -> Path:
    """Packaged template file that realises ``entry``."""
    from . import template_root
    return template_root().joinpath(*entry.source.split('/'))


def registrations(host: str) -> tuple[tuple[ManagedHook, HookRegistration], ...]:
    """Every managed hook of ``host`` that the host config registers."""
    return tuple(
        (entry, entry.registration)
        for entry in active_hooks(host)
        if entry.registration is not None
    )


def _validate() -> None:
    """Fail loudly at import on a malformed entry.

    Data-shape only. Whether each declared source exists in the packaged
    template tree is proven by a test: import-time filesystem I/O in a shipped
    module turns a packaging problem into an unimportable package.
    """
    from daecore.sentinel.types import SentinelKey

    seen: set[tuple[str, str, str]] = set()
    seen_filenames: set[tuple[str, str]] = set()
    for entry in ACTIVE_HOOKS:
        if entry.host not in HOSTS:
            raise ValueError(f'managed hook has unknown host {entry.host!r}')
        if not entry.scopes or any(scope not in SCOPES for scope in entry.scopes):
            raise ValueError(f'managed hook {entry.target!r} has invalid scopes')
        parts = entry.target.split('/')
        if not entry.target or any(part in ('', '.', '..') for part in parts):
            raise ValueError(
                f'managed hook target {entry.target!r} escapes the host root',
            )
        if Path(entry.target).is_absolute() or '\\' in entry.target:
            raise ValueError(
                f'managed hook target {entry.target!r} must be a relative '
                'POSIX path',
            )
        if len(parts) < 2 or parts[0] != 'hooks':
            raise ValueError(
                f'managed hook target {entry.target!r} must be below hooks/'
            )
        if SentinelKey.parse(entry.ownership_key) is None:
            raise ValueError(
                f'managed hook {entry.target!r} has an unparseable ownership '
                f'key {entry.ownership_key!r}',
            )
        filename_key = (entry.host, entry.filename)
        if filename_key in seen_filenames:
            raise ValueError(
                f'duplicate managed hook filename for {filename_key}'
            )
        seen_filenames.add(filename_key)
        for scope in entry.scopes:
            key = (entry.host, scope, entry.target)
            if key in seen:
                raise ValueError(f'duplicate managed hook target for {key}')
            seen.add(key)


_validate()


__all__ = [
    'ACTIVE_HOOKS',
    'HOSTS',
    'SCOPES',
    'HookRegistration',
    'ManagedHook',
    'active_hooks',
    'hook_path',
    'host_root',
    'registrations',
    'source_path',
]
