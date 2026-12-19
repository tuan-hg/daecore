from __future__ import annotations

import argparse
import ast
import io
from pathlib import Path

import pytest

from daecore import exit_codes
from daecore.approval import (
    ApprovalStatus,
    approve_binary,
    approve_typed_intent,
)
from daecore.cli.parser.builder import build_parser as build_root_parser
from daecore.setup.cli import build_parser as build_setup_parser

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
    # setup uses a delegated parser, so census it explicitly rather
    # than treating the top-level add_help=False placeholders as their surface.
    assert _yes_paths(build_root_parser()) == {
        'add', 'remove', 'uninstall', 'forget', 'sync',
        'memory restore', 'memory correct', 'relocate', 'update',
    }
    assert _yes_paths(build_setup_parser()) == {''}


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
        'src/daecore/cli/commands/update/installed_runtime.py::rewrite_connections',
        'src/daecore/setup/bootstrap/readiness.py::_install_retry_command',
    }


def test_delegated_setup_and_install_surfaces_use_shared_output_boundaries() -> None:
    """Delegated command modules are CLI surfaces, not an output-census escape."""
    offenders: list[str] = []
    # The install package is walked, not enumerated: a future submodule must
    # not ship outside this census.
    install_modules = sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / 'src' / 'daecore' / 'setup' / 'bootstrap').glob('*.py')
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
    if expected is ApprovalStatus.APPROVED:
        # The approval row ends with what was accepted: the flag or the person's own answer.
        assert decision.detail == ('approved by --yes' if assume_yes else 'you answered yes')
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
    assert 'input closed before' in decision.detail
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
        token_option='--confirm-purge',
    )

    assert decision.status is expected
    if expected is ApprovalStatus.APPROVED:
        assert decision.detail == 'approved by --yes and --confirm-purge PURGE'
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
        token_option='--confirm-purge',
    )

    assert decision.status is expected
    if expected is ApprovalStatus.APPROVED:
        assert decision.detail == 'you typed PURGE'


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
        token_option='--confirm-purge',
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
        token_option='--confirm-purge',
    )

    assert decision.status is ApprovalStatus.REFUSED
    assert 'input closed before' in decision.detail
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
        token_option='--confirm-purge',
    )

    assert decision.status is ApprovalStatus.NOT_REQUIRED
    assert decision.approved


def test_the_blank_line_goes_where_the_flow_writes_the_review(monkeypatch) -> None:
    """Setup and uninstall ask on stderr beneath a review on stdout: the line that sets the question apart stays
    with the review and the approval row, so redirected output keeps it, and a refusal's reason stays with the
    question."""
    from daecore import term
    from daecore.approval import ask
    from tests.term.streams import Utf8Pipe

    monkeypatch.setenv('NO_COLOR', '1')

    def run(answer):
        rows, questions = Utf8Pipe(), Utf8Pipe()
        with term.lifecycle('Removing', stream=rows) as flow:
            decision = ask(flow, lambda: approve_binary(prompt='Remove it?', assume_yes=False, dry_run=False,
                                                        stream=questions, input_fn=answer),
                           step='Approve removal', stream=questions)
            flow.finish('complete')
        return decision, rows.getvalue(), questions.getvalue()

    decision, rows, questions = run(lambda: 'y')
    assert decision.approved
    assert rows.startswith('Removing\n\n  · Approve removal — you answered yes\n'), rows
    assert questions.startswith('Remove it?'), questions

    decision, rows, questions = run(_closed)
    assert decision.status is ApprovalStatus.REFUSED
    assert '✗ Not approved — input closed before' in questions and 'Not approved' not in rows


def _closed() -> str:
    raise EOFError
