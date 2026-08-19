from __future__ import annotations

import argparse
import ast
import io
from pathlib import Path

import pytest

from daecore.cli import exit_codes
from daecore.cli.approval import (
    ApprovalStatus,
    approve_binary,
    approve_typed_intent,
)
from daecore.cli.parser import build_parser as build_root_parser
from daecore.setup.cli import build_parser as build_setup_parser
from daecore.setup.install import build_parser as build_install_parser

ROOT = Path(__file__).resolve().parents[2]


def _yes_paths(parser: argparse.ArgumentParser) -> set[str]:
    found: set[str] = set()

    def walk(current: argparse.ArgumentParser, prefix: tuple[str, ...]) -> None:
        if any('--yes' in action.option_strings for action in current._actions):
            found.add(' '.join(prefix))
        for action in current._actions:
            if isinstance(action, argparse._SubParsersAction):
                for name, child in action.choices.items():
                    walk(child, (*prefix, name))

    walk(parser, ())
    return found


def test_public_yes_parser_census_is_exact() -> None:
    # setup/install are delegated parsers, so census them explicitly rather
    # than treating the top-level add_help=False placeholders as their surface.
    # `memory erase-query` destroys one retained delivered-query record with no
    # recovery path, so it takes the same affirmative answer as the other
    # irreversible verbs rather than erasing on sight.
    assert _yes_paths(build_root_parser()) == {
        'absorb', 'uninstall', 'doctor', 'store import detach',
        'memory erase-query',
    }
    assert _yes_paths(build_setup_parser()) == {''}
    assert _yes_paths(build_install_parser()) == {''}


def _internal_yes_argv_builders() -> set[str]:
    """Find production functions that place ``--yes`` into child argv.

    Parser declarations, help copy, and approval-result labels are deliberately
    excluded. This is the executable inventory of wrappers that can carry an
    affirmative answer into another command boundary.
    """
    found: set[str] = set()
    for path in (ROOT / 'src' / 'daecore').rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        relative = path.relative_to(ROOT).as_posix()

        class Visitor(ast.NodeVisitor):
            def __init__(self, source_id: str) -> None:
                self.scope: list[str] = []
                self.source_id = source_id

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.scope.append(node.name)
                has_argv_literal = any(
                    (
                        isinstance(candidate, ast.List | ast.Tuple)
                        and any(
                            isinstance(value, ast.Constant) and value.value == '--yes'
                            for value in ast.walk(candidate)
                        )
                    )
                    or (
                        isinstance(candidate, ast.Call)
                        and isinstance(candidate.func, ast.Attribute)
                        and candidate.func.attr in {'append', 'extend'}
                        and any(
                            isinstance(value, ast.Constant) and value.value == '--yes'
                            for argument in candidate.args
                            for value in ast.walk(argument)
                        )
                    )
                    for candidate in ast.walk(node)
                )
                if has_argv_literal:
                    found.add(f'{self.source_id}::{".".join(self.scope)}')
                self.generic_visit(node)
                self.scope.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

        Visitor(relative).visit(tree)
    return found


def test_internal_yes_argv_builder_census_is_exact() -> None:
    assert _internal_yes_argv_builders() == {
        'src/daecore/cli/update_commands.py::_refresh_host_configs',
        'src/daecore/setup/install/readiness.py::_install_retry_command',
    }


def test_delegated_setup_and_install_surfaces_use_shared_output_boundaries() -> None:
    """Delegated command modules are CLI surfaces, not an output-census escape."""
    offenders: list[str] = []
    # The install package is walked, not enumerated: a future submodule must
    # not ship outside this census.
    install_modules = sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / 'src' / 'daecore' / 'setup' / 'install').glob('*.py')
    )
    assert len(install_modules) >= 6, 'install package census went vacuous'
    for relative in (
        'src/daecore/setup/cli.py',
        *install_modules,
    ):
        path = ROOT / relative
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == 'print':
                offenders.append(f'{relative}:{node.lineno}:print')
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != 'write':
                continue
            owner = node.func.value
            if (
                isinstance(owner, ast.Attribute)
                and isinstance(owner.value, ast.Name)
                and owner.value.id == 'sys'
                and owner.attr in {'stdout', 'stderr'}
            ):
                offenders.append(f'{relative}:{node.lineno}:sys.{owner.attr}.write')
    assert not offenders, 'delegated CLI output bypasses term/data:\n' + '\n'.join(offenders)


def test_install_setup_apply_consumes_the_exact_approved_subplan_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.setup import cli as setup_cli
    from daecore.setup import install

    approved_plan = type('Plan', (), {'has_actions': True})()
    calls: list[object] = []
    monkeypatch.setattr(
        setup_cli,
        'apply_setup_plan',
        lambda plan, **_kwargs: calls.append(plan) or 0,
    )

    assert install._apply_resolved_setup_plan(approved_plan) == 0
    assert calls == [approved_plan]


def test_uninstall_parser_exposes_intent_specific_purge_token() -> None:
    args = build_root_parser().parse_args(
        ['uninstall', '--purge', '--yes', '--confirm-purge', 'PURGE'],
    )

    assert args.purge is True
    assert args.yes is True
    assert args.confirm_purge == 'PURGE'


@pytest.mark.parametrize('assume_yes,answer,expected', [
    (True, None, ApprovalStatus.APPROVED),
    (False, 'y', ApprovalStatus.APPROVED),
    (False, 'n', ApprovalStatus.DECLINED),
])
def test_binary_yes_is_only_the_interactive_affirmative(
    assume_yes: bool,
    answer: str | None,
    expected: ApprovalStatus,
) -> None:
    called = False

    def read() -> str:
        nonlocal called
        called = True
        assert answer is not None
        return answer

    decision = approve_binary(
        prompt='Apply this exact plan?',
        assume_yes=assume_yes,
        dry_run=False,
        stream=io.StringIO(),
        input_fn=None if answer is None else read,
    )

    assert decision.status is expected
    assert called is (not assume_yes)
    assert decision.exit_code == (
        exit_codes.OK if expected is ApprovalStatus.APPROVED else exit_codes.FAILED
    )


def test_binary_dry_run_never_prompts_or_claims_approval() -> None:
    decision = approve_binary(
        prompt='unused',
        assume_yes=False,
        dry_run=True,
        input_fn=lambda: pytest.fail('dry-run must not prompt'),
    )

    assert decision.status is ApprovalStatus.NOT_REQUIRED
    assert decision.approved


def test_binary_closed_input_is_a_refusal_not_an_uncaught_eof() -> None:
    def closed() -> str:
        raise EOFError

    decision = approve_binary(
        prompt='Apply this exact plan?',
        assume_yes=False,
        dry_run=False,
        stream=io.StringIO(),
        input_fn=closed,
    )

    assert decision.status is ApprovalStatus.REFUSED
    assert 'input stream closed' in decision.detail
    assert decision.exit_code == exit_codes.FAILED


@pytest.mark.parametrize(
    'assume_yes,supplied_token,expected',
    [
        (False, None, ApprovalStatus.REFUSED),
        (True, None, ApprovalStatus.REFUSED),
        (False, 'PURGE', ApprovalStatus.REFUSED),
        (True, 'wrong', ApprovalStatus.REFUSED),
        (True, 'PURGE', ApprovalStatus.APPROVED),
    ],
)
def test_unattended_typed_intent_requires_the_composite_contract(
    assume_yes: bool,
    supplied_token: str | None,
    expected: ApprovalStatus,
) -> None:
    decision = approve_typed_intent(
        prompt='Permanently remove the store?',
        expected_token='PURGE',
        assume_yes=assume_yes,
        supplied_token=supplied_token,
        dry_run=False,
        interactive=False,
        required_invocation='daecore uninstall --purge --yes --confirm-purge PURGE',
    )

    assert decision.status is expected
    if expected is ApprovalStatus.REFUSED:
        assert '--yes --confirm-purge PURGE' in decision.detail
        assert decision.exit_code == exit_codes.FAILED


@pytest.mark.parametrize('answer,expected', [
    ('PURGE', ApprovalStatus.APPROVED),
    ('purge', ApprovalStatus.DECLINED),
    ('wrong', ApprovalStatus.DECLINED),
])
def test_interactive_purge_requires_the_exact_typed_token(
    answer: str,
    expected: ApprovalStatus,
) -> None:
    decision = approve_typed_intent(
        prompt='Permanently remove the store?',
        expected_token='PURGE',
        assume_yes=False,
        supplied_token=None,
        dry_run=False,
        interactive=True,
        input_fn=lambda: answer,
        stream=io.StringIO(),
        required_invocation='daecore uninstall --purge --yes --confirm-purge PURGE',
    )

    assert decision.status is expected


def test_confirm_purge_flag_alone_does_not_bypass_interactive_typing() -> None:
    prompted = False

    def read() -> str:
        nonlocal prompted
        prompted = True
        return 'PURGE'

    decision = approve_typed_intent(
        prompt='Permanently remove the store?',
        expected_token='PURGE',
        assume_yes=False,
        supplied_token='PURGE',
        dry_run=False,
        interactive=True,
        input_fn=read,
        stream=io.StringIO(),
        required_invocation='daecore uninstall --purge --yes --confirm-purge PURGE',
    )

    assert prompted
    assert decision.status is ApprovalStatus.APPROVED


def test_typed_confirmation_closed_input_refuses_without_escaping() -> None:
    def closed() -> str:
        raise EOFError

    decision = approve_typed_intent(
        prompt='Permanently remove the store?',
        expected_token='PURGE',
        assume_yes=False,
        supplied_token='PURGE',
        dry_run=False,
        interactive=True,
        input_fn=closed,
        stream=io.StringIO(),
        required_invocation='daecore uninstall --purge --yes --confirm-purge PURGE',
    )

    assert decision.status is ApprovalStatus.REFUSED
    assert 'input stream closed' in decision.detail
    assert '--yes --confirm-purge PURGE' in decision.detail
    assert decision.exit_code == exit_codes.FAILED


def test_purge_dry_run_needs_no_confirmation() -> None:
    decision = approve_typed_intent(
        prompt='unused',
        expected_token='PURGE',
        assume_yes=False,
        supplied_token=None,
        dry_run=True,
        interactive=False,
        input_fn=lambda: pytest.fail('dry-run must not prompt'),
        required_invocation='daecore uninstall --purge --yes --confirm-purge PURGE',
    )

    assert decision.status is ApprovalStatus.NOT_REQUIRED
    assert decision.approved
