"""Command-surface taxonomy: visibility classes, group policies, disclosure.

Two questions about every command are answered here and nowhere else: does its
row render in help, and — when it does not — where does a person learn the
exact spelling? :mod:`daecore.cli.parser.surface` walks the built parser and
enforces both against the tree that actually shipped.

Classification is closed. An unknown name raises rather than defaulting to
visible, because the failure mode that matters is a command published by
omission.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

_UNSTABLE_JSON_NOTICE = (
    'JSON output is best-effort and not part of the machine contract '
    '(shape may change).'
)

_WHILE_DISABLED_FLAG = '--while-disabled'

# Default-deny gate: while a lifecycle sentinel holds Daecore off, only the
# verbs that report or repair that state itself stay reachable. Everything
# else — indexing, serving, mutating, host wiring — stops at dispatch, because
# a kill switch is only as strong as its least-covered entry point. `--help`
# and the bare screens return before the gate; the MCP stdio path is a
# separate console script and never reaches this parser at all. The allowlist
# is LEAF-AWARE: `doctor` and `reports` pass only in their read-only modes —
# their mutating leaves refuse via `_disabled_blocked_leaf` in dispatch.
# The daemon is a cross-workspace singleton, so one project's sentinel must
# not decide whether it may run: project scope means "stay quiet in this
# project", never "stop the daemon every other workspace shares". These verbs
# therefore read user scope alone; everything else composes both scopes.
_USER_SCOPE_ONLY_COMMANDS: frozenset[str] = frozenset({'serve'})


class CommandSurfaceError(RuntimeError):
    """The built parser declares less than the surface contract requires."""


def _unstable_json_help(default: str | None = None) -> str:
    lead = f'Output format (default: {default}).' if default else 'Output format.'
    return f'{lead} {_UNSTABLE_JSON_NOTICE}'


class VisibilityClass(str, Enum):
    OPERATOR = 'operator'
    DEV_ONLY = 'dev_only'
    INTERNAL = 'internal'


# Surface taxonomy: a small operator core stays top-level; the long tail nests
# under noun groups. DEV_ONLY gates dev machinery out of default help (it still
# runs; shown under DAECORE_SHOW_DEV). Every registered name needs a row —
# there is no default class.
_TOP_LEVEL_VISIBILITY: dict[str, VisibilityClass] = {
    # Indexing & workspace intake
    'sync': VisibilityClass.OPERATOR,
    'refresh': VisibilityClass.OPERATOR,
    'absorb': VisibilityClass.OPERATOR,
    'use': VisibilityClass.OPERATOR,
    # Retrieval & memory core
    'search': VisibilityClass.OPERATOR,
    'remember': VisibilityClass.OPERATOR,
    # Install lifecycle & kill-switch
    'setup': VisibilityClass.OPERATOR,
    'install': VisibilityClass.OPERATOR,
    'uninstall': VisibilityClass.OPERATOR,
    'enable': VisibilityClass.OPERATOR,
    'disable': VisibilityClass.OPERATOR,
    # Versioning, update & daemon
    'version': VisibilityClass.OPERATOR,
    'update': VisibilityClass.OPERATOR,
    'restart': VisibilityClass.OPERATOR,
    # Diagnostics
    'status': VisibilityClass.OPERATOR,
    'doctor': VisibilityClass.OPERATOR,
    # Noun groups
    'memory': VisibilityClass.OPERATOR,
    'store': VisibilityClass.OPERATOR,
    'reports': VisibilityClass.OPERATOR,
    'runtime': VisibilityClass.OPERATOR,
    'models': VisibilityClass.OPERATOR,
    # Recovery remains invocable by exact name from Doctor/refusal guidance,
    # but it is installation machinery rather than a command family users
    # should learn from the general or developer help inventory.
    'maintenance': VisibilityClass.INTERNAL,
    # Hidden (DEV_ONLY): serve is launcher-spawned (name FROZEN);
    # verify is governance machinery an operator rarely drives directly.
    'serve': VisibilityClass.DEV_ONLY,
    'verify': VisibilityClass.DEV_ONLY,
    # Host adapters invoke this exact-runtime bridge. It is machinery, not an
    # operator or developer command, and never appears in help.
    '_context-bind': VisibilityClass.INTERNAL,
    '_drift-plan': VisibilityClass.INTERNAL,
    '_config-migrate': VisibilityClass.INTERNAL,
}

_STORE_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'backup': VisibilityClass.OPERATOR,
    'restore': VisibilityClass.OPERATOR,
    'export': VisibilityClass.OPERATOR,
    'import': VisibilityClass.OPERATOR,
    'forget': VisibilityClass.OPERATOR,
    'recover': VisibilityClass.OPERATOR,
    'prune': VisibilityClass.OPERATOR,
    'relocate': VisibilityClass.OPERATOR,
}

# `store import` is a group of its own. It had no policy until the surface
# census required one, which is why its help rendered argparse's brace wall.
_STORE_IMPORT_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'archive': VisibilityClass.OPERATOR,
    'list': VisibilityClass.OPERATOR,
    'detach': VisibilityClass.OPERATOR,
}

_REPORTS_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'stats': VisibilityClass.OPERATOR,
    'audit': VisibilityClass.OPERATOR,
    'monitoring': VisibilityClass.OPERATOR,
    'ingestion': VisibilityClass.OPERATOR,
    'explain': VisibilityClass.OPERATOR,
    'inspect': VisibilityClass.OPERATOR,
    # Tuning instrumentation (DEV_ONLY): a model-diagnostics view over the
    # query log. Callable by exact name; hidden from operator help.
    'telemetry': VisibilityClass.DEV_ONLY,
}

_RUNTIME_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'rollback': VisibilityClass.OPERATOR,
    'versions': VisibilityClass.OPERATOR,
    # DEV_ONLY escape hatch: `hosts` remains the targeted `--host-config`
    # repair path doctor's remediation names.
    'hosts': VisibilityClass.DEV_ONLY,
}

_MODELS_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'status': VisibilityClass.OPERATOR,
    'prepare': VisibilityClass.OPERATOR,
}

_MAINTENANCE_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'status': VisibilityClass.INTERNAL,
    'recover': VisibilityClass.INTERNAL,
}

_VERIFY_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'events': VisibilityClass.OPERATOR,
    'chain': VisibilityClass.OPERATOR,
    'inclusion': VisibilityClass.OPERATOR,
    'checkpoint': VisibilityClass.OPERATOR,
    'anchor': VisibilityClass.OPERATOR,
}

_MEMORY_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'search': VisibilityClass.OPERATOR,
    'assess': VisibilityClass.OPERATOR,
    'erase-query': VisibilityClass.OPERATOR,
    'tier': VisibilityClass.OPERATOR,
    'revive': VisibilityClass.OPERATOR,
    'reclassify': VisibilityClass.OPERATOR,
    'map': VisibilityClass.OPERATOR,
    'sync-native': VisibilityClass.OPERATOR,
    # Agent-protocol + governance-internal surfaces (DEV_ONLY).
    'revert-correction': VisibilityClass.DEV_ONLY,
    'maintain': VisibilityClass.DEV_ONLY,
}

# Which policy governs the members of each command group, keyed by the group's
# own path (``()`` is the top level). The surface walk resolves a group's
# policy from this map, so a group registered without a row fails construction
# instead of publishing its members by default.
_GROUP_VISIBILITY: Mapping[tuple[str, ...], Mapping[str, VisibilityClass]] = {
    (): _TOP_LEVEL_VISIBILITY,
    ('store',): _STORE_COMMAND_VISIBILITY,
    ('store', 'import'): _STORE_IMPORT_COMMAND_VISIBILITY,
    ('reports',): _REPORTS_COMMAND_VISIBILITY,
    ('runtime',): _RUNTIME_COMMAND_VISIBILITY,
    ('models',): _MODELS_COMMAND_VISIBILITY,
    ('maintenance',): _MAINTENANCE_COMMAND_VISIBILITY,
    ('verify',): _VERIFY_COMMAND_VISIBILITY,
    ('memory',): _MEMORY_COMMAND_VISIBILITY,
}


class DiscoveryKind(str, Enum):
    """How the exact spelling of a hidden command reaches whoever needs it."""

    FINDING = 'finding'
    """A production message prints the complete runnable command."""

    CALLER = 'caller'
    """A production caller invokes the route; no human types it."""

    DEVELOPER_HELP = 'developer_help'
    """Listed once developer help exposes its nearest hidden parent."""


@dataclass(frozen=True, slots=True)
class RecoveryDisclosure:
    """Where a command hidden from normal help is nevertheless discoverable.

    ``owner`` is a path under ``src/daecore`` and ``evidence`` is the literal
    text that must appear in it, so the declaration is checked against the real
    source rather than restating itself.
    """

    kind: DiscoveryKind
    why: str
    owner: str | None = None
    evidence: str | None = None


_RECOVERY_DISCLOSURE: Mapping[str, RecoveryDisclosure] = {
    'serve': RecoveryDisclosure(
        DiscoveryKind.CALLER,
        'The daemon spawn guard and MCP launcher start this child route.',
        owner='daemon/spawn_guard.py',
        evidence="'daecore.cli', 'serve'",
    ),
    '_context-bind': RecoveryDisclosure(
        DiscoveryKind.CALLER,
        'Host session adapters bind context through this exact-runtime bridge.',
        owner='setup/templates/shared/host-context-bind.js',
        evidence="['_context-bind']",
    ),
    '_drift-plan': RecoveryDisclosure(
        DiscoveryKind.CALLER,
        'Update probes the new runtime for package-owned data migrations.',
        owner='cli/update_commands.py',
        evidence="'_drift-plan'",
    ),
    '_config-migrate': RecoveryDisclosure(
        DiscoveryKind.CALLER,
        'Update runs the configuration authority migration in a child process.',
        owner='cli/update_commands.py',
        evidence="'_config-migrate', '--apply'",
    ),
    'maintenance status': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Operation admission refusal prints it when a barrier blocks work.',
        owner='operations/admission.py',
        evidence='daecore maintenance status',
    ),
    'maintenance recover': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Operation admission refusal prints it when recovery is required.',
        owner='operations/admission.py',
        evidence='daecore maintenance recover',
    ),
    'memory revert-correction': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'A failed correction reversal prints the exact retry command.',
        owner='cli/memory_commands/verbs.py',
        evidence='daecore memory revert-correction',
    ),
    'memory maintain': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Memory inventory findings print the candidate-creation command.',
        owner='cli/memory_commands/verbs.py',
        evidence='daecore memory maintain --apply-safe',
    ),
    'runtime hosts': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'The daemon host-config repair action names it as the manual step.',
        owner='assurance/repair/actions/daemon.py',
        evidence='daecore runtime hosts --apply',
    ),
    'reports telemetry': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'A mode usage error prints the exact telemetry invocation.',
        owner='cli/retrieval_commands/reports.py',
        evidence='daecore reports telemetry',
    ),
    'verify events': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Memory inventory prints it as the transparency-log follow-up.',
        owner='cli/memory_commands/inventory.py',
        evidence='daecore verify events',
    ),
    'verify chain': RecoveryDisclosure(
        DiscoveryKind.DEVELOPER_HELP,
        'Listed by `daecore verify --help` once the dev inventory shows verify.',
    ),
    'verify inclusion': RecoveryDisclosure(
        DiscoveryKind.DEVELOPER_HELP,
        'Listed by `daecore verify --help` once the dev inventory shows verify.',
    ),
    'verify checkpoint': RecoveryDisclosure(
        DiscoveryKind.DEVELOPER_HELP,
        'Listed by `daecore verify --help` once the dev inventory shows verify.',
    ),
    'verify anchor': RecoveryDisclosure(
        DiscoveryKind.DEVELOPER_HELP,
        'Listed by `daecore verify --help` once the dev inventory shows verify.',
    ),
}

_TRUTHY_ENV = {'1', 'true', 'yes', 'on'}


def _show_dev_commands() -> bool:
    return os.environ.get('DAECORE_SHOW_DEV', '').strip().lower() in _TRUTHY_ENV


def classification_for(
    name: str,
    visibility: Mapping[str, VisibilityClass],
) -> VisibilityClass:
    """The declared class for ``name``, or a construction failure.

    There is deliberately no default: an unclassified command would otherwise
    become operator-visible by omission.
    """
    try:
        return visibility[name]
    except KeyError:
        raise CommandSurfaceError(
            f'command {name!r} has no visibility classification; add it to the '
            'owning group policy in daecore.cli.parser.visibility'
        ) from None


def _is_visible(
    name: str,
    show_dev: bool,
    visibility: Mapping[str, VisibilityClass],
) -> bool:
    classification = classification_for(name, visibility)
    return classification is VisibilityClass.OPERATOR or (
        show_dev and classification is VisibilityClass.DEV_ONLY
    )
