"""Daecore lifecycle: enable/disable sentinel + status reporting.

Durable sentinel-file mechanism: silenced state survives shell reboot, new
sessions, and toolchain restarts. The sentinel is the source of truth for
whether hooks, the MCP stdio server, and operational CLI verbs should run.

Two scopes:

- `user` — sentinel at `$DAECORE_HOME/disabled` (or `~/.daecore/disabled` if
  the env var is unset). Silences every Daecore hook + the MCP stdio
  server across every project for this user.
- `project` — one marker per disabled workspace under
  `$DAECORE_HOME/disabled-workspaces/`, named for the workspace folder, so
  nothing is written in the workspace. Silences only inside that project.
  Composed with user scope: hooks/MCP go quiet when EITHER sentinel exists.

The CLI enforces the same state at its dispatch boundary: while either
sentinel is set, an operation runs only if the operations registry declares it
exempt (`daecore.operations.registry.WHILE_DISABLED_POLICY`), and the
help/no-command screens return before the gate. Exemption is granted per leaf
by declared effect, so an inspection verb that grows a mutating mode loses its
exemption for that mode rather than carrying its name past the fence. There is
no per-invocation override: an operator who wants the installation to act runs
`daecore enable`. Without that gate the switch would only be as strong as the
set of entry points that happen to consult it, and an uncovered trigger — a
scheduled refresh, a host adapter — would keep acting on a workspace the
operator had fenced. `serve` is the one verb read against user scope alone: it
is the cross-workspace singleton, and a project sentinel governs that project,
not the daemon every other workspace shares.

The dispatch gate reads the sentinel through the three-state probes below and
FAILS CLOSED when the state is indeterminate: a fence that cannot be read
cannot be ruled out, so non-exempt commands refuse rather than act on a
workspace the operator may have fenced. The exempt inspection and lifecycle
operations stay reachable, so a filesystem fault can never lock an operator
out of inspecting or repairing the state. The serving path — the MCP
launcher/relay, the stdio transport, and the daemon spawn guard — fails closed
the same way: the daemon those gates admit serves mutation tools and runs
entry-path forget sweeps, so "indeterminate" must refuse the spawn, not start
it. The boolean `is_disabled*` probes, which read indeterminate as "not
disabled", remain only for callers whose whole action is display or staying
quiet (status rendering, transition UX), where a probe fault silencing an
integration would be the worse outcome.

The global memory store (`$DAECORE_HOME/projects/default/store.enc`) is never touched
by these operations — disable is a host-integration toggle, not a memory
wipe. That's `daecore uninstall --purge` territory.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from daecore import exception_text
from daecore.relay_support.identity import (
    disable_sentinel_state,
    project_sentinel_path,
    user_sentinel_path,
)

Scope = Literal['user', 'project']
ScopeOrAll = Literal['user', 'project', 'all']
SentinelState = Literal['enabled', 'disabled', 'indeterminate']


def user_daecore_home() -> Path:
    """Resolve the user-scope Daecore home dir.

    Thin wrapper over :func:`daecore.paths.home`; kept as a public name
    because callers in this module read it as a scope-typed accessor.
    """
    from daecore.paths import home
    return home()


def sentinel_path(scope: Scope, project_root: Path | None = None) -> Path:
    """Path to the disable sentinel for a single scope."""
    if scope == 'user':
        return user_sentinel_path(user_daecore_home())
    if scope == 'project':
        if project_root is None:
            raise ValueError("project scope requires project_root")
        return project_sentinel_path(user_daecore_home(), project_root)
    raise ValueError(f"unknown scope: {scope!r}")


def sentinel_state(*, scope: Scope, project_root: Path | None = None) -> SentinelState:
    """Three-state probe of one scope's sentinel.

    The probe is the relay's
    :func:`daecore.relay_support.identity.disable_sentinel_state`, so
    the launcher, the relay, and the CLI read one rule: an absent path is
    ``enabled``, a present one ``disabled``, and a path the filesystem refuses
    to answer for ``indeterminate``. Callers guarding mutations treat
    indeterminate as fenced (the CLI dispatch gate fails closed on it);
    callers whose only power is to stay quiet may read it as enabled via
    :func:`is_disabled`.
    """
    return disable_sentinel_state([sentinel_path(scope, project_root)])


def sentinel_state_any(*, project_root: Path | None = None) -> SentinelState:
    """Composed three-state probe across user and (optional) project scope.

    A readable ``disabled`` anywhere is a definite fence regardless of the
    other scope. Otherwise one unreadable scope leaves the composition
    ``indeterminate``: the fence the operator may have set there cannot be
    ruled out by the scope that did read cleanly.
    """
    states = [sentinel_state(scope='user')]
    if project_root is not None:
        states.append(sentinel_state(scope='project', project_root=project_root))
    if 'disabled' in states:
        return 'disabled'
    if 'indeterminate' in states:
        return 'indeterminate'
    return 'enabled'


def is_disabled(*, scope: Scope, project_root: Path | None = None) -> bool:
    """Return True if the named scope's sentinel is definitely present.

    Boolean view for display/UX callers only: an indeterminate probe reads
    as "not disabled". Anything that guards a spawn, a serve, or a mutation
    uses :func:`sentinel_state` / :func:`sentinel_state_any` and fails
    closed on indeterminate instead — the launcher, the stdio transport,
    and the daemon spawn guard all do.
    """
    return sentinel_state(scope=scope, project_root=project_root) == 'disabled'


def is_disabled_any(*, project_root: Path | None = None) -> bool:
    """Composed boolean view: quiet when EITHER scope is definitely fenced.

    Same display/stay-quiet contract as :func:`is_disabled`; gates on the
    serving path use :func:`sentinel_state_any` and fail closed instead.
    """
    if is_disabled(scope='user'):
        return True
    if project_root is not None and is_disabled(scope='project', project_root=project_root):
        return True
    return False


@dataclass
class SentinelResult:
    """Single-scope outcome of a disable/enable call."""

    scope: Scope
    target_path: Path
    status: Literal['created', 'removed', 'noop', 'error']
    detail: str = ''


@dataclass
class StatusReport:
    """Output of `daecore status`."""

    user_disabled: bool
    user_sentinel: Path
    project_disabled: bool | None  # None when no project scope was queried
    project_sentinel: Path | None
    daecore_home: Path
    memory_store_present: bool
    notes: list[str] = field(default_factory=list)
    # Tri-state per scope ('enabled' / 'disabled' / 'indeterminate'). The
    # booleans above stay the compatibility view; these exist so status can
    # NAME a sentinel read fault instead of reporting "enabled" while every
    # gated command is failing closed on the same probe.
    user_sentinel_state: SentinelState = 'enabled'
    project_sentinel_state: SentinelState | None = None


def _resolve_scopes(scope: ScopeOrAll) -> list[Scope]:
    if scope == 'all':
        return ['user', 'project']
    if scope in ('user', 'project'):
        return [scope]  # type: ignore[list-item]
    raise ValueError(f"invalid scope: {scope!r}")


def _require_project_root(scopes: list[Scope], project_root: Path | None) -> None:
    """Fail loud when a project-scoped operation has no project_root.

    Mirrors :func:`sentinel_path`, which raises for project scope without a
    root. The CLI always supplies ``cwd()`` as the root; this guards the
    programmatic API, where omitting it would otherwise silently drop the
    project leg (a `user`-only result for ``scope='all'``) and contradict
    the documented contract.
    """
    if 'project' in scopes and project_root is None:
        raise ValueError(
            "project_root is required when scope includes 'project' or 'all'"
        )


def _sentinel_body(workspace: Path | None) -> str:
    payload = {
        'disabled_at': datetime.now(UTC).isoformat(timespec='seconds'),
        '_daecore_owned': 'lifecycle.disable-sentinel@1',
    }
    if workspace is not None:
        # The marker's name is a digest; the body says which folder it fences.
        payload['workspace'] = str(workspace.resolve())
    return json.dumps(payload, indent=2) + '\n'


def _change_sentinel(target: Path, *, disabled: bool, workspace: Path | None = None) -> str:
    """Mutate only the selected physical directory entry, without following links."""
    import os
    import stat

    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.private_files import control_directory, open_private

    if disabled:
        require_operation_authority(Authority.CONTROL_PLANE, Effect.MUTATE)
    try:
        with control_directory(target.parent, create=disabled) as parent:
            name = target if os.name == 'nt' else target.name
            if disabled:
                try:
                    fd = (open_private(target) if os.name == 'nt' else os.open(
                        name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600, dir_fd=parent,
                    ))
                except FileExistsError:
                    pass
                else:
                    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                        stream.write(_sentinel_body(workspace))
                        stream.flush()
                        os.fsync(stream.fileno())
                    return 'created'
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or getattr(info, 'st_file_attributes', 0) & 0x400):
                raise OSError(f'sentinel is not a single regular file: {target}')
            if disabled:
                return 'noop'
            require_operation_authority(Authority.CONTROL_PLANE, Effect.MUTATE)
            os.unlink(name, dir_fd=parent)
            return 'removed'
    except FileNotFoundError:
        if disabled:
            raise
        return 'noop'


def disable(
    *,
    scope: ScopeOrAll,
    project_root: Path | None = None,
) -> list[SentinelResult]:
    """Create the disable sentinel for the requested scope(s).

    Idempotent: a second disable on the same scope is a `noop`.

    Raises ``ValueError`` when ``scope`` includes ``project`` or ``all``
    but ``project_root`` is None — the project leg cannot be located, so
    the call fails loud rather than silently disabling only user scope.
    """
    results: list[SentinelResult] = []
    scopes = _resolve_scopes(scope)
    _require_project_root(scopes, project_root)

    for sc in scopes:
        target = sentinel_path(sc, project_root)
        try:
            changed = _change_sentinel(target, disabled=True,
                                       workspace=project_root if sc == 'project' else None)
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status=changed,
                    detail='sentinel written' if changed == 'created' else 'sentinel already present',
                )
            )
        except OSError as exc:
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='error',
                    detail=exception_text.reason(exc),
                )
            )
    return results


def enable(
    *,
    scope: ScopeOrAll,
    project_root: Path | None = None,
) -> list[SentinelResult]:
    """Remove the disable sentinel for the requested scope(s).

    Idempotent: enabling an already-enabled scope is a `noop`.

    Raises ``ValueError`` when ``scope`` includes ``project`` or ``all``
    but ``project_root`` is None, symmetric with :func:`disable`.
    """
    results: list[SentinelResult] = []
    scopes = _resolve_scopes(scope)
    _require_project_root(scopes, project_root)

    for sc in scopes:
        target = sentinel_path(sc, project_root)
        try:
            changed = _change_sentinel(target, disabled=False)
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status=changed,
                    detail='sentinel removed' if changed == 'removed' else 'no sentinel present',
                )
            )
        except OSError as exc:
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='error',
                    detail=exception_text.reason(exc),
                )
            )
    return results


def status(
    *,
    project_root: Path | None = None,
) -> StatusReport:
    """Build a status snapshot for `daecore status`.

    When `project_root` is None, the project-scope fields are None and
    only user-scope state is reported.
    """
    home = user_daecore_home()
    user_sentinel = sentinel_path('user')
    # The same tri-state probe every gate reads: `.exists()` here let status
    # report "enabled" while the dispatch gate, launcher, and daemon were all
    # failing closed on an unreadable sentinel — the one diagnostic the
    # refusals point at was the one surface contradicting them.
    user_state = sentinel_state(scope='user')
    user_off = user_state == 'disabled'

    project_off: bool | None = None
    project_sentinel: Path | None = None
    project_state: SentinelState | None = None
    notes: list[str] = []
    if project_root is not None:
        project_sentinel = sentinel_path('project', project_root)
        project_state = sentinel_state(scope='project', project_root=project_root)
        project_off = project_state == 'disabled'
    for scope_name, scope_state, scope_path in (
        ('user', user_state, user_sentinel),
        ('project', project_state, project_sentinel),
    ):
        if scope_state == 'indeterminate':
            notes.append(
                f'The {scope_name}-scope disable sentinel could not be read '
                f'({scope_path}): permission or I/O fault. Gated commands, '
                f'the launcher, and Daecore are FAILING CLOSED until the '
                f'filesystem answers — fix access to that path.'
            )

    from daecore.paths import memory_store_present
    memory_present = memory_store_present(home)

    if user_off and project_off:
        notes.append(
            'Daecore is disabled installation-wide AND this workspace is '
            'individually disabled.'
        )
    elif user_off:
        notes.append(
            'Daecore is disabled installation-wide. Hooks + MCP server stay '
            'quiet in every workspace. Inspection, uninstall, and explicit '
            'update or repair remain available; other actions refuse. Run '
            '`daecore enable` to restore normal operation.'
        )
    elif project_off:
        notes.append(
            'This workspace is disabled. Hooks + MCP server stay quiet here '
            'and CLI verbs that would act refuse here; other workspaces are '
            'unaffected. Run `daecore enable <workspace>` to restore.'
        )
    if not memory_present:
        notes.append(
            f'No memory store under {home / "projects"}. '
            'First `daecore remember` will create it.'
        )

    return StatusReport(
        user_disabled=user_off,
        user_sentinel=user_sentinel,
        project_disabled=project_off,
        project_sentinel=project_sentinel,
        daecore_home=home,
        memory_store_present=memory_present,
        notes=notes,
        user_sentinel_state=user_state,
        project_sentinel_state=project_state,
    )


__all__ = [
    'Scope',
    'ScopeOrAll',
    'SentinelResult',
    'SentinelState',
    'StatusReport',
    'user_daecore_home',
    'sentinel_path',
    'sentinel_state',
    'sentinel_state_any',
    'is_disabled',
    'is_disabled_any',
    'disable',
    'enable',
    'status',
]
