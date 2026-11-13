"""One traversal owns the command surface: classification, handlers, and help.

``build_parser`` wires the tree; this module reads it back. Every fact about a
route — whether it can be invoked, which handler owns it, whether help renders
it, and how a person is told it exists — is derived here from the parser that
actually shipped, so a new command cannot be half-registered.

Three failure modes drove this out of ``builder``:

- help finalization was a positional call per group, so a group added without a
  matching call kept argparse's ``{a,b,c}`` brace wall (a retired nested store
  group did);
- a leaf under a group whose parent carries a ``*_func`` default inherited that
  handler, so an unwired leaf silently dispatched to its sibling; and
- an unclassified command defaulted to operator-visible, so forgetting a
  visibility row published a route rather than failing.

:func:`finalize_surface` runs once at the end of construction and refuses to
return a parser with any of those holes. :func:`command_routes` is the census
the contract tests, the operation registry check, and the machine manifest all
read, so none of them re-derives the tree.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum

from daecore.cli.parser.visibility import (
    _GROUP_VISIBILITY,
    CommandSurfaceError,
    VisibilityClass,
    _is_visible,
    classification_for,
    listed_with_all_help,
)

_HANDLER_DEFAULT_SUFFIX = '_func'


class RouteKind(str, Enum):
    """What one node in the parser tree is for."""

    LEAF = 'leaf'
    """A terminal command. Owns a handler."""

    GROUP = 'group'
    """A pure dispatcher. Its own invocation is a usage error."""


@dataclass(frozen=True, slots=True)
class CommandRoute:
    """One addressable command path and everything declared about it."""

    path: tuple[str, ...]
    kind: RouteKind
    visibility: VisibilityClass
    ancestry: tuple[VisibilityClass, ...]
    handler: Callable[[argparse.Namespace], int] | None
    parser: argparse.ArgumentParser

    @property
    def spelling(self) -> str:
        return ' '.join(self.path)

    @property
    def invocable(self) -> bool:
        """True when argv can reach this route's handler.

        A pure group is not invocable: its subcommand is required, so bare
        invocation is a usage error rather than a dispatch.
        """
        return self.kind is RouteKind.LEAF

    @property
    def in_normal_help(self) -> bool:
        """True when this route reaches default help under its whole ancestry.

        A route classified OPERATOR under a hidden group is still absent from
        normal help, so discoverability is judged on the chain, not the row.
        """
        return all(
            cls is VisibilityClass.OPERATOR
            for cls in (*self.ancestry, self.visibility)
        )

def _subparser_actions(
    parser: argparse.ArgumentParser,
) -> list[argparse._SubParsersAction]:
    return [
        action
        for action in parser._actions  # noqa: SLF001
        if isinstance(action, argparse._SubParsersAction)  # noqa: SLF001
    ]


def _own_handler(parser: argparse.ArgumentParser, path: tuple[str, ...]):
    """The handler this parser declares itself — never a parent's.

    argparse layers a child's ``set_defaults`` over its parent's, so reading
    the merged namespace could let a leaf pass by inheriting a misplaced group
    default. Only an own declaration counts.

    The key must also be the one its own group dispatches. Every route under a
    group — nested ones included, so ``memory restore`` uses
    ``memory_func`` — is invoked as ``args.<group>_func``, so a leaf wired with
    a sibling group's key (an easy copy-paste) is registered nowhere: accepting
    any ``*_func`` spelling would pass construction and raise ``AttributeError``
    at dispatch instead.
    """
    expected = f'{path[0]}{_HANDLER_DEFAULT_SUFFIX}' if path else None
    own_keys = getattr(parser, '_dc_own_default_keys', set())
    found = [
        key for key in own_keys
        if key.endswith(_HANDLER_DEFAULT_SUFFIX)
    ]
    wrong = [key for key in found if key != expected]
    if wrong:
        where = ' '.join(path) or '<root>'
        raise CommandSurfaceError(
            f'{where} declares {sorted(wrong)} but is dispatched through '
            f'{expected!r}; the handler would never be called'
        )
    return parser._defaults[expected] if expected in found else None  # noqa: SLF001


def _validate_subparser_action(
    action: argparse._SubParsersAction,
    path: tuple[str, ...],
) -> None:
    """Reject parser shapes the surface contract cannot represent safely."""
    where = ' '.join(path) or '<root>'
    if not action.choices:
        raise CommandSurfaceError(
            f'command group {where!r} has no subcommands'
        )
    by_parser: dict[int, str] = {}
    aliases: list[tuple[str, str]] = []
    for name, child in action.choices.items():
        prior = by_parser.setdefault(id(child), name)
        if prior != name:
            aliases.append((prior, name))
    if aliases:
        rendered = ', '.join(f'{name!r}/{alias!r}' for name, alias in aliases)
        raise CommandSurfaceError(
            f'command aliases are unsupported in group {where!r}: {rendered}'
        )


def _policy_for(path: tuple[str, ...], *, classifier_installed: bool = False) -> Mapping[str, VisibilityClass]:
    policy = _GROUP_VISIBILITY.get(path)
    if policy is None:
        where = ' '.join(path) or '<root>'
        raise CommandSurfaceError(
            f'command group {where!r} has no visibility policy; add one to '
            '_GROUP_VISIBILITY so its members cannot default to visible'
        )
    if path == ('memory',) and not classifier_installed:
        return {**policy, 'reclassify': VisibilityClass.INTERNAL}
    return policy


def command_routes(
    parser: argparse.ArgumentParser,
    *,
    top_level_handlers: Mapping[str, Callable] | None = None,
) -> tuple[CommandRoute, ...]:
    """Every addressable route under ``parser``, in registration order.

    ``top_level_handlers`` supplies the deferred table that owns the top-level
    verbs (they carry no ``*_func`` default); it is resolved from dispatch when
    omitted.
    """
    if top_level_handlers is None:
        from daecore.cli.handlers import _build_command_handlers

        top_level_handlers = _build_command_handlers()

    routes: list[CommandRoute] = []
    classifier_installed = getattr(parser, '_dc_classifier_installed', False)

    def walk(
        node: argparse.ArgumentParser,
        path: tuple[str, ...],
        ancestry: tuple[VisibilityClass, ...],
    ) -> None:
        children = _subparser_actions(node)
        visibility = (
            classification_for(path[-1], _policy_for(path[:-1], classifier_installed=classifier_installed)) if path
            else VisibilityClass.OPERATOR
        )
        if not children:
            kind = RouteKind.LEAF
        else:
            if not all(action.required for action in children):
                where = ' '.join(path) or '<root>'
                raise CommandSurfaceError(
                    f'{where} has an optional subcommand; groups must require '
                    'an explicit leaf'
                )
            kind = RouteKind.GROUP
        handler = _own_handler(node, path)
        if len(path) == 1 and kind is RouteKind.LEAF and handler is None:
            handler = top_level_handlers.get(path[0])
        if path:
            routes.append(
                CommandRoute(
                    path=path,
                    kind=kind,
                    visibility=visibility,
                    ancestry=ancestry,
                    handler=handler,
                    parser=node,
                )
            )
        for action in children:
            _validate_subparser_action(action, path)
            for name, child in action.choices.items():
                walk(child, (*path, name), (*ancestry, visibility) if path else ())

    walk(parser, (), ())
    return tuple(routes)


def _finalize_group(
    action: argparse._SubParsersAction,
    path: tuple[str, ...],
    *, classifier_installed: bool = False,
) -> None:
    policy = _policy_for(path, classifier_installed=classifier_installed)
    # Usage lines name a placeholder; the inventory lives in the designed help
    # screens, grouped and aligned. Without this a nested group renders the
    # argparse brace wall.
    action.metavar = '<command>'
    action._choices_actions = [  # noqa: SLF001 - argparse exposes no public hook
        choice
        for choice in action._choices_actions  # noqa: SLF001
        if _is_visible(choice.dest, policy)
    ]
    # A group can nest inside a broader group. Keep this group's policy on its
    # own action and children so outer finalization cannot overwrite the
    # typo-suggestion policy a nested level needs.
    action._dc_subcommand_visibility = policy  # noqa: SLF001
    for child in action.choices.values():
        child._dc_subcommand_visibility = policy  # noqa: SLF001


def _inherit_description(parser: argparse.ArgumentParser) -> None:
    """Use each live command's inventory help as its default help preface.

    Argparse consumes ``add_parser(..., help=...)`` for the parent command list
    but does not reuse it on ``command --help``. That left most leaf help
    screens as a bare usage line plus flags. Explicit descriptions still win.
    """
    for action in _subparser_actions(parser):
        help_by_name = {
            choice.dest: choice.help
            for choice in action._choices_actions  # noqa: SLF001
            if choice.help is not argparse.SUPPRESS
        }
        for name, child in action.choices.items():
            if not (child.description or '').strip():
                text = help_by_name.get(name)
                if text:
                    child.description = text


def finalize_surface(parser: argparse.ArgumentParser, *, classifier_installed: bool = False) -> None:
    """Finalize help for every group and refuse an incompletely wired tree.

    Called once at the end of ``build_parser``. Walking the built tree means a
    new group is finalized because it exists, not because someone remembered
    to add a call.
    """

    parser._dc_classifier_installed = classifier_installed  # noqa: SLF001 -- one parser's frozen surface choice

    def walk(node: argparse.ArgumentParser, path: tuple[str, ...]) -> None:
        _inherit_description(node)
        for action in _subparser_actions(node):
            _validate_subparser_action(action, path)
            _finalize_group(action, path, classifier_installed=classifier_installed)
            for name, child in action.choices.items():
                walk(child, (*path, name))

    walk(parser, ())
    _require_owned_handlers(parser)


def _require_owned_handlers(parser: argparse.ArgumentParser) -> None:
    from daecore.cli.handlers import _build_command_handlers

    table = _build_command_handlers()
    routes = command_routes(parser, top_level_handlers=table)
    missing = [
        route.spelling
        for route in routes
        if route.invocable and route.handler is None
    ]
    if missing:
        raise CommandSurfaceError(
            'invocable command routes without an owned handler: '
            + ', '.join(sorted(missing))
        )
    top_level = {route.path[0] for route in routes if len(route.path) == 1}
    unrouted = sorted(top_level - set(table))
    if unrouted:
        raise CommandSurfaceError(
            'top-level commands with no dispatch entry: ' + ', '.join(unrouted)
        )
    stale = sorted(set(table) - top_level)
    if stale:
        raise CommandSurfaceError(
            'dispatch entries for commands the parser does not register: '
            + ', '.join(stale)
        )


def hidden_invocable_routes(
    routes: tuple[CommandRoute, ...],
) -> tuple[CommandRoute, ...]:
    """Invocable routes that never reach default help under their ancestry."""
    return tuple(r for r in routes if r.invocable and not r.in_normal_help)


def advanced_routes(
    routes: tuple[CommandRoute, ...],
) -> tuple[CommandRoute, ...]:
    """Hidden routes that ``daecore --help --all`` lists: those a finding names."""
    return tuple(r for r in hidden_invocable_routes(routes) if listed_with_all_help(r.spelling))


def advanced_members(group_parser: argparse.ArgumentParser, group: tuple[str, ...]) -> list[str]:
    """The hidden members of one group that ``daecore <group> --help --all`` lists."""
    return [
        name
        for action in _subparser_actions(group_parser)
        for name in action.choices
        if not _is_visible(name, action._dc_subcommand_visibility)  # noqa: SLF001
        and listed_with_all_help(' '.join((*group, name)))
    ]


__all__ = [
    'CommandRoute',
    'RouteKind',
    'advanced_members',
    'advanced_routes',
    'command_routes',
    'finalize_surface',
    'hidden_invocable_routes',
]
