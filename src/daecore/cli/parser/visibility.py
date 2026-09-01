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

# The daemon is a cross-workspace singleton, so one project's sentinel must
# not decide whether it may run: project scope means "stay quiet in this
# project", never "stop the daemon every other workspace shares". These verbs
# therefore read user scope alone at the lifecycle gate; everything else
# composes both scopes.
_USER_SCOPE_ONLY_COMMANDS: frozenset[str] = frozenset({'serve'})


class CommandSurfaceError(RuntimeError):
    """The built parser declares less than the surface contract requires."""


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
    'refresh': VisibilityClass.INTERNAL,
    'absorb': VisibilityClass.OPERATOR,
    # Retrieval & memory core
    'search': VisibilityClass.OPERATOR,
    'remember': VisibilityClass.OPERATOR,
    'forget': VisibilityClass.OPERATOR,
    # Install lifecycle & kill-switch
    'setup': VisibilityClass.OPERATOR,
    'install': VisibilityClass.OPERATOR,
    'uninstall': VisibilityClass.OPERATOR,
    'enable': VisibilityClass.OPERATOR,
    'disable': VisibilityClass.OPERATOR,
    # Versioning, update & daemon
    'version': VisibilityClass.OPERATOR,
    'update': VisibilityClass.OPERATOR,
    # Daemon lifetime is demand-driven: hosts start it, `update`/`sync` replace
    # it, and Doctor names `restart` when diagnosis proves it is needed. The
    # command stays invocable by exact name, but an operator who learns it from help
    # inventory is being handed the daemon to manage by hand.
    'restart': VisibilityClass.DEV_ONLY,
    # Diagnostics
    'status': VisibilityClass.OPERATOR,
    'doctor': VisibilityClass.OPERATOR,
    # Noun groups
    'memory': VisibilityClass.OPERATOR,
    'store': VisibilityClass.OPERATOR,
    'reports': VisibilityClass.OPERATOR,
    # Model custody is automatic: install and update prepare bundles, status
    # summarizes serving readiness, and Doctor owns the evidence. The group
    # survives only to carry the exact hidden recovery leaf, so it never
    # appears in any help inventory.
    'models': VisibilityClass.INTERNAL,
    # `serve` is the daemon body itself, spawned by the launcher and relay
    # (name FROZEN). Nobody types it: a hand-started daemon bypasses the spawn
    # guard and the lifecycle lease, so it never appears in any help mode.
    'serve': VisibilityClass.INTERNAL,
    # Update probes this exact-runtime bridge. It is machinery, not an
    # operator or developer command, and never appears in help.
    '_drift-plan': VisibilityClass.INTERNAL,
}

_STORE_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'backup': VisibilityClass.OPERATOR,
    'restore': VisibilityClass.OPERATOR,
    'export': VisibilityClass.OPERATOR,
    'import': VisibilityClass.OPERATOR,
    # Cleanup and whole-home movement are recovery operations, not routine
    # storage management. The daily janitor and post-refresh sweep own normal
    # cleanup, and nothing but a filesystem-safety refusal should move a home.
    # Both stay invocable by exact name; the failure that establishes the need
    # prints the complete runnable command.
    'prune': VisibilityClass.INTERNAL,
    'relocate': VisibilityClass.INTERNAL,
}

# `store import` is a group of its own. It had no policy until the surface
# census required one, which is why its help rendered argparse's brace wall.
_STORE_IMPORT_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'archive': VisibilityClass.OPERATOR,
}

_REPORTS_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'stats': VisibilityClass.OPERATOR,
    'sources': VisibilityClass.OPERATOR,
    'memory': VisibilityClass.OPERATOR,
    'audit': VisibilityClass.OPERATOR,
    # Assurance and retrieval instrumentation remain callable for internal
    # diagnosis but do not expand the operator command inventory.
    'monitoring': VisibilityClass.DEV_ONLY,
    'telemetry': VisibilityClass.DEV_ONLY,
}

_MODELS_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    # Exact recovery: Doctor findings and readiness refusals print the full
    # runnable spelling; no help mode, completion, or suggestion offers it.
    'prepare': VisibilityClass.INTERNAL,
}

_MEMORY_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'tier': VisibilityClass.DEV_ONLY,
    'reclassify': VisibilityClass.DEV_ONLY,
    'revert-correction': VisibilityClass.OPERATOR,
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
    ('models',): _MODELS_COMMAND_VISIBILITY,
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
    'refresh': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Source-state, publication, and configuration findings print the '
        'exact repair command.',
        owner='cli/sync_catchup.py',
        evidence='daecore refresh',
    ),
    'restart': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Sync, refresh, and runtime findings print it when the live daemon '
        'still carries superseded state.',
        owner='cli/sync_commands.py',
        evidence='daecore restart',
    ),
    'serve': RecoveryDisclosure(
        DiscoveryKind.CALLER,
        'The daemon spawn guard and MCP launcher start this child route.',
        owner='daemon/spawn_guard.py',
        evidence="'daecore.cli', 'serve'",
    ),
    '_drift-plan': RecoveryDisclosure(
        DiscoveryKind.CALLER,
        'Update probes the new runtime for package-owned data migrations.',
        owner='cli/update_commands.py',
        evidence="'_drift-plan'",
    ),
    'memory reclassify': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Classifier drift findings print the exact journal recovery command.',
        owner='reconcile/__init__.py',
        evidence="command=['memory', 'reclassify']",
    ),
    'memory tier': RecoveryDisclosure(
        DiscoveryKind.DEVELOPER_HELP,
        'Listed by `daecore memory --help` when developer commands are shown.',
    ),
    'models prepare': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Doctor model findings and daemon readiness refusals print the '
        'complete runnable command.',
        owner='server/readiness.py',
        evidence='daecore models prepare',
    ),
    'reports monitoring': RecoveryDisclosure(
        DiscoveryKind.DEVELOPER_HELP,
        'Listed by `daecore reports --help` when developer commands are shown.',
    ),
    'store prune': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'A disk-space refusal that blocks progress prints the exact command '
        'for reclaiming superseded recovery artifacts.',
        owner='cli/models_commands.py',
        evidence='daecore store prune',
    ),
    'store relocate': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Every filesystem-safety refusal that establishes the need prints the '
        'exact command, including install, backup, restore, import, and MCP.',
        owner='storage/fs_safety.py',
        evidence='daecore store relocate',
    ),
    'reports telemetry': RecoveryDisclosure(
        DiscoveryKind.DEVELOPER_HELP,
        'Listed by `daecore reports --help` when developer commands are shown.',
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
