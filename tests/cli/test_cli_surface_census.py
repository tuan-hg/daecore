"""Exactness gates over the built command surface.

Each check names one way a command used to slip through half-registered:

- a group whose subcommand is required must not answer a bare argv, and the
  only group that does answer one must own a handler;
- every registered name carries an explicit visibility class, and no class row
  outlives the command it described;
- a route hidden from normal help declares where its exact spelling is
  printed or invoked, and that declaration is checked against the real source;
- a hidden route never leaks into a typo suggestion; and
- no group renders argparse's ``{a,b,c}`` brace wall instead of designed rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from daecore.cli.parser import _build_command_handlers, build_parser
from daecore.cli.parser.suggest import _SuggestiveParser
from daecore.cli.parser.surface import (
    CommandRoute,
    RouteKind,
    command_routes,
    finalize_surface,
    hidden_invocable_routes,
)
from daecore.cli.parser.visibility import (
    _GROUP_VISIBILITY,
    _RECOVERY_DISCLOSURE,
    CommandSurfaceError,
    DiscoveryKind,
    VisibilityClass,
    classification_for,
)

_SRC = Path(__file__).resolve().parents[2] / 'src' / 'daecore'


def test_pure_groups_carry_no_bare_invocation(routes):
    import pytest

    parser = build_parser()
    for route in routes:
        if route.kind is not RouteKind.GROUP:
            continue
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(list(route.path))
        assert exc.value.code != 0, route.spelling


def test_bare_group_routes_are_declared_and_dispatchable(routes):
    bare = {r.spelling: r for r in routes if r.kind is RouteKind.GROUP_DEFAULT}
    assert set(bare) == {'reports'}
    assert bare['reports'].handler is not None


def test_every_registered_name_has_an_explicit_visibility_class(routes):
    import pytest

    for route in routes:
        assert isinstance(route.visibility, VisibilityClass), route.spelling
    with pytest.raises(CommandSurfaceError):
        classification_for('not-a-command', _GROUP_VISIBILITY[()])


def test_visibility_policies_carry_no_rows_for_absent_commands(routes):
    live: dict[tuple[str, ...], set[str]] = {(): set()}
    for route in routes:
        live.setdefault(route.path[:-1], set()).add(route.path[-1])
    stale = {
        ' '.join((*group, name))
        for group, policy in _GROUP_VISIBILITY.items()
        for name in policy
        if name not in live.get(group, set())
    }
    assert not stale, f'visibility rows without a live command: {sorted(stale)}'
    unpoliced = sorted(set(live) - set(_GROUP_VISIBILITY))
    assert not unpoliced, f'command groups with no visibility policy: {unpoliced}'


def test_top_level_dispatch_table_matches_the_registered_verbs(routes):
    assert set(_build_command_handlers()) == {
        r.path[0] for r in routes if len(r.path) == 1
    }


def test_every_hidden_route_declares_how_its_spelling_is_discovered(routes):
    """Hiding is not secrecy: an unreachable recovery route is a contract bug."""
    hidden = {r.spelling: r for r in hidden_invocable_routes(routes)}
    assert set(_RECOVERY_DISCLOSURE) == set(hidden), (
        'disclosure table and hidden routes disagree; missing='
        f'{sorted(set(hidden) - set(_RECOVERY_DISCLOSURE))} stale='
        f'{sorted(set(_RECOVERY_DISCLOSURE) - set(hidden))}'
    )
    for spelling, disclosure in _RECOVERY_DISCLOSURE.items():
        if disclosure.kind is DiscoveryKind.DEVELOPER_HELP:
            assert not hidden[spelling].hides_behind_internal, (
                f'{spelling} is internal, so developer help never lists it'
            )
            assert disclosure.owner is None and disclosure.evidence is None
            continue
        owner = _SRC / disclosure.owner
        assert owner.is_file(), f'{spelling}: no such owner {disclosure.owner}'
        assert disclosure.evidence in owner.read_text(encoding='utf-8'), (
            f'{spelling}: {disclosure.owner} no longer contains '
            f'{disclosure.evidence!r}'
        )


def test_typo_suggestions_never_advertise_a_hidden_route(
    routes, capsys, monkeypatch,
):
    """The probe has to be a near-miss of the hidden spelling itself.

    ``_render_unknown_choice`` offers a candidate only above difflib's 0.6
    cutoff, so a nonsense token can never elicit one and would pass with the
    filter deleted.

    The contract is per-policy, not per-ancestry: a group may not offer a child
    its OWN policy hides, but a child of a hidden group (every ``verify``
    subcommand is OPERATOR under a DEV_ONLY parent) is fair to suggest to
    someone who already typed the parent. Probing each parent with typos of its
    own hidden children also avoids the ``status`` collision — hidden under
    ``maintenance``, visible under ``models``.
    """
    import pytest

    monkeypatch.delenv('DAECORE_SHOW_DEV', raising=False)
    parser = build_parser()
    by_parent: dict[tuple[str, ...], set[str]] = {}
    for route in routes:
        if route.invocable and route.visibility is not VisibilityClass.OPERATOR:
            by_parent.setdefault(route.path[:-1], set()).add(route.path[-1])
    assert by_parent, 'no hidden route to probe — the guard would be vacuous'

    for parent, names in sorted(by_parent.items()):
        for name in sorted(names):
            typo = name[:-1] if len(name) > 4 else name + 'x'
            with pytest.raises(SystemExit):
                parser.parse_args([*parent, typo])
            rendered = capsys.readouterr().err
            assert f"'{name}'" not in rendered, (
                f'{" ".join((*parent, typo))} offered hidden {name!r}'
            )


def test_option_value_errors_are_not_filtered_as_command_suggestions(capsys):
    """`--tier working` reports a choices error too; it is not a command typo."""
    import pytest

    with pytest.raises(SystemExit):
        build_parser().parse_args(['memory', 'search', 'note', '--tier', 'working'])
    rendered = capsys.readouterr().err
    assert 'invalid choice' in rendered
    assert 'unknown command' not in rendered


def test_a_parent_parser_handler_does_not_count_as_owned():
    """``parents=[...]`` may share flags, never dispatch ownership."""
    common = _SuggestiveParser(add_help=False)
    common.set_defaults(store_func=lambda _args: 0)
    parser = _SuggestiveParser(prog='daecore')
    root = parser.add_subparsers(dest='cmd', required=True)
    store = root.add_parser('store')
    children = store.add_subparsers(dest='store_cmd', required=True)
    children.add_parser('backup', parents=[common])

    route = next(
        item for item in command_routes(
            parser, top_level_handlers={'store': lambda _args: 0},
        )
        if item.spelling == 'store backup'
    )
    assert route.handler is None


def test_command_aliases_fail_with_their_real_contract_error():
    import pytest

    parser = _SuggestiveParser(prog='daecore')
    children = parser.add_subparsers(dest='cmd', required=True)
    children.add_parser('store', aliases=['st'])

    with pytest.raises(CommandSurfaceError, match='aliases are unsupported'):
        finalize_surface(parser, False)


def test_an_empty_command_group_fails_construction():
    import pytest

    parser = _SuggestiveParser(prog='daecore')
    parser.add_subparsers(dest='cmd', required=True)

    with pytest.raises(CommandSurfaceError, match='has no subcommands'):
        finalize_surface(parser, False)


def test_hidden_commands_keep_descriptions_after_help_filtering(monkeypatch):
    monkeypatch.delenv('DAECORE_SHOW_DEV', raising=False)
    parser = build_parser()
    serve = next(
        action for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    ).choices['serve']
    assert 'long-lived HTTP daemon' in serve.description


def test_subcommand_choices_do_not_make_a_route_json_capable():
    parser = argparse.ArgumentParser()
    children = parser.add_subparsers(dest='child', required=True)
    children.add_parser('json')
    route = CommandRoute(
        path=('example',), kind=RouteKind.GROUP,
        visibility=VisibilityClass.OPERATOR, ancestry=(),
        handler=None, parser=parser,
    )
    assert route.json_capable is False


def test_nested_group_help_renders_no_argparse_brace_wall(routes):
    for route in routes:
        if route.kind is RouteKind.LEAF:
            continue
        for action in route.parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                assert action.metavar == '<command>', route.spelling
