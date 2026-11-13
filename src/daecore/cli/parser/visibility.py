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

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

# The daemon is a cross-workspace singleton, so one project's sentinel must
# not decide whether it may run: project scope means "stay quiet in this
# project", never "stop the daemon every other workspace shares". These verbs
# therefore read user scope alone at the lifecycle gate; everything else
# composes both scopes.
_USER_SCOPE_ONLY_COMMANDS: frozenset[str] = frozenset({'serve', 'setup', 'update'})


class CommandSurfaceError(RuntimeError):
    """The built parser declares less than the surface contract requires."""


class VisibilityClass(str, Enum):
    OPERATOR = 'operator'
    INTERNAL = 'internal'


# Surface taxonomy: a small operator core stays top-level; the long tail nests
# under noun groups. Internal commands stay callable but hidden from help.
# Every registered name needs a row —
# there is no default class.
_TOP_LEVEL_VISIBILITY: dict[str, VisibilityClass] = {
    # Indexing & workspace intake
    'sync': VisibilityClass.OPERATOR,
    'refresh': VisibilityClass.INTERNAL,
    'add': VisibilityClass.OPERATOR,
    'remove': VisibilityClass.OPERATOR,
    # Retrieval & memory core
    'search': VisibilityClass.OPERATOR,
    'remember': VisibilityClass.OPERATOR,
    'forget': VisibilityClass.OPERATOR,
    # Install lifecycle & kill-switch
    'setup': VisibilityClass.OPERATOR,
    'uninstall': VisibilityClass.OPERATOR,
    # Whole-home movement is a recovery operation, not routine storage
    # management: nothing but a filesystem-safety refusal should move a home.
    # It stays invocable by exact name; the refusal that establishes the need
    # prints the complete runnable command.
    'relocate': VisibilityClass.INTERNAL,
    'enable': VisibilityClass.OPERATOR,
    'disable': VisibilityClass.OPERATOR,
    # Versioning, update & daemon
    'update': VisibilityClass.OPERATOR,
    # Hosts start the daemon on demand and `update`/`sync` replace it, but
    # settings read at daemon start take effect only after `restart`, so it is
    # listed beside `enable` and `disable` (operator ruling, 2026-10-17).
    'restart': VisibilityClass.OPERATOR,
    # Diagnostics
    'status': VisibilityClass.OPERATOR,
    'sources': VisibilityClass.OPERATOR,
    'doctor': VisibilityClass.OPERATOR,
    # Noun groups
    'memory': VisibilityClass.OPERATOR,
    # `serve` is the daemon body itself, spawned by the launcher and relay
    # (name FROZEN). Nobody types it: a hand-started daemon bypasses the spawn
    # guard and the lifecycle lease, so it never appears in any help mode.
    'serve': VisibilityClass.INTERNAL,
    # Update probes this exact-runtime bridge. It is machinery, not an
    # operator or developer command, and never appears in help.
    '_drift-plan': VisibilityClass.INTERNAL,
}

_MEMORY_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'health': VisibilityClass.OPERATOR,
    'backup': VisibilityClass.OPERATOR,
    'restore': VisibilityClass.INTERNAL,
    'send': VisibilityClass.OPERATOR,
    'receive': VisibilityClass.OPERATOR,
    'reclassify': VisibilityClass.OPERATOR,
    'rebuild-word-index': VisibilityClass.INTERNAL,
    'correct': VisibilityClass.OPERATOR,
    'revert': VisibilityClass.OPERATOR,
}

# Which policy governs the members of each command group, keyed by the group's
# own path (``()`` is the top level). The surface walk resolves a group's
# policy from this map, so a group registered without a row fails construction
# instead of publishing its members by default.
_GROUP_VISIBILITY: Mapping[tuple[str, ...], Mapping[str, VisibilityClass]] = {
    (): _TOP_LEVEL_VISIBILITY,
    ('memory',): _MEMORY_COMMAND_VISIBILITY,
}


class DiscoveryKind(str, Enum):
    """How the exact spelling of a hidden command reaches whoever needs it."""

    FINDING = 'finding'
    """A production message prints the complete runnable command."""

    CALLER = 'caller'
    """A production caller invokes the route; no human types it."""


@dataclass(frozen=True, slots=True)
class RecoveryDisclosure:
    """Where a command hidden from normal help is nevertheless discoverable.

    ``owner`` is a path under ``src/daecore`` and ``evidence`` is the literal
    text that must appear in it, so the declaration is checked against the real
    source rather than restating itself.
    """

    kind: DiscoveryKind
    why: str
    owner: str
    evidence: str


_RECOVERY_DISCLOSURE: Mapping[str, RecoveryDisclosure] = {
    'memory reclassify': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Classifier installation and labeling findings disclose the catch-up command when it is available.',
        owner='cli/commands/memory/reclassify.py', evidence='daecore memory reclassify',
    ),
    'refresh': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Source-state, publication, and configuration findings print the '
        'exact repair command.',
        owner='sync/catchup.py',
        evidence='daecore refresh',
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
        owner='cli/update_reconcile.py',
        evidence="'_drift-plan'",
    ),
    'relocate': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Every filesystem-safety refusal that establishes the need prints the '
        'exact command, including install, backup, restore, import, and MCP.',
        owner='storage/database/fs_safety.py',
        evidence='daecore relocate',
    ),
    'memory restore': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'Integrity findings disclose the exact emergency recovery command; it also works when Doctor cannot run.',
        owner='doctor/guidance.py', evidence='daecore memory restore',
    ),
    'memory rebuild-word-index': RecoveryDisclosure(
        DiscoveryKind.FINDING,
        'The Doctor finding that the word index and the stored memories disagree prints the repair command.',
        owner='doctor/guidance.py', evidence='daecore memory rebuild-word-index',
    ),
}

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
    visibility: Mapping[str, VisibilityClass],
) -> bool:
    classification = classification_for(name, visibility)
    return classification is VisibilityClass.OPERATOR


def listed_with_all_help(spelling: str) -> bool:
    """Whether ``daecore --help --all`` lists this hidden command.

    A command a finding tells people to run is listed there; one only programs
    start, such as ``serve``, never appears in any help.
    """
    disclosure = _RECOVERY_DISCLOSURE.get(spelling)
    return disclosure is not None and disclosure.kind is DiscoveryKind.FINDING
