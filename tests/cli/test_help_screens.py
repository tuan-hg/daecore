"""Shape tests for the designed help and usage screens.

Pins the screen contract: bare invocations render designed screens but keep
the honest usage exit (2); ``--help`` renders the grouped reference and exits
0; the argparse usage brace-wall appears on no path.
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop('DAECORE_SHOW_DEV', None)
    src_path = str(ROOT / 'src')
    existing = env.get('PYTHONPATH')
    env['PYTHONPATH'] = src_path if not existing else src_path + os.pathsep + existing
    return subprocess.run(
        [sys.executable, '-m', 'daecore', *args],
        cwd=ROOT, env=env, encoding='utf-8', capture_output=True, check=False,
    )


class TestBareInvocations:
    def test_bare_daecore_non_tty_is_one_usage_line_exit_2(self):
        result = _run_cli()
        assert result.returncode == 2
        assert "usage: daecore <command>" in result.stderr
        assert "'daecore --help' lists all commands" in result.stderr
        assert len(result.stderr.strip().splitlines()) == 1

    @pytest.mark.parametrize(('group', 'members'), [
        ('store', ('backup', 'restore', 'export', 'import')),
        ('reports', ('stats', 'sources', 'memory', 'audit')),
    ])
    def test_bare_group_renders_member_screen_exit_2(self, group, members):
        result = _run_cli(group)
        assert result.returncode == 2
        assert f'daecore {group}' in result.stderr
        assert 'needs a subcommand' in result.stderr
        for member in members:
            assert member in result.stderr
        assert f"'daecore {group} <subcommand> --help' for details" in result.stderr
        assert 'telemetry' not in result.stderr and 'monitoring' not in result.stderr
        assert result.stdout == ''
        assert '{' not in result.stderr

    def test_bare_front_door_tty_renders_brand_and_sections(self):
        # The TTY branch is exercised in-process: subprocess capture is never
        # a TTY, so the screen renderer is driven directly.
        from daecore.cli import help_screens
        from daecore.cli.parser import build_parser
        buf = io.StringIO()
        help_screens.render_front_door(build_parser(), stream=buf)
        out = buf.getvalue()
        assert out.startswith('daecore ')
        assert 'local context infrastructure' in out
        assert 'getting started' in out
        assert 'everyday' in out
        assert "'daecore --help' lists all commands" in out
        assert '{' not in out

    def test_plain_verbs_are_not_intercepted(self):
        from daecore.cli.dispatch import _designed_bare_screens
        from daecore.cli.parser import build_parser
        parser = build_parser()
        assert _designed_bare_screens(parser, ['status']) is None
        assert _designed_bare_screens(parser, ['store', 'backup', 'D']) is None


class TestHelpScreens:
    def test_every_visible_leaf_help_explains_what_the_command_does(self):
        import argparse

        from daecore.cli.parser import build_parser

        missing = []

        def walk(parser, path=()):
            subparsers = next(
                (
                    action
                    for action in parser._actions
                    if isinstance(action, argparse._SubParsersAction)
                ),
                None,
            )
            if subparsers is None:
                if path and not (parser.description or '').strip():
                    missing.append(' '.join(path))
                return
            visible = {
                action.dest
                for action in subparsers._choices_actions
                if action.help is not argparse.SUPPRESS
            }
            for name in visible:
                walk(subparsers.choices[name], (*path, name))

        walk(build_parser())

        assert missing == []

    def test_root_help_sections_and_group_pointer(self):
        result = _run_cli('--help')
        assert result.returncode == 0
        for section in ('core', 'workspace', 'machine', 'command groups'):
            assert section in result.stdout
        assert "more via 'daecore <group> --help'" in result.stdout
        assert '--debug' in result.stdout

    def test_machine_command_rows_do_not_wrap_at_normal_terminal_width(
        self, monkeypatch,
    ):
        from daecore.cli.help_screens import _ROOT_SECTIONS
        monkeypatch.setenv('COLUMNS', '80')
        result = _run_cli('--help')
        lines = result.stdout.splitlines()
        start = lines.index('machine') + 1
        end = lines.index('command groups')
        rows = [line for line in lines[start:end] if line.strip()]
        # One rendered row per declared member: a wrap would add a line.
        assert len(rows) == len(dict(_ROOT_SECTIONS)['machine'])

    def test_no_brace_wall_on_any_help_path(self):
        for argv in (('--help',), ('store', '--help'), ('store', 'backup', '--help')):
            result = _run_cli(*argv)
            assert result.returncode == 0, argv
            assert '{' not in result.stdout, argv

    def test_reports_help_lists_members(self):
        helped = _run_cli('reports', '--help')
        assert helped.returncode == 0
        for member in ('stats', 'sources', 'memory', 'audit'):
            assert member in helped.stdout

    def test_designed_help_wraps_descriptions_to_terminal_width(self, monkeypatch):
        monkeypatch.setenv('COLUMNS', '60')

        for argv in (('--help',), ('memory', '--help')):
            result = _run_cli(*argv)
            assert result.returncode == 0
            assert max(map(len, result.stdout.splitlines())) <= 60

        memory = _run_cli('memory', '--help')
        lines = memory.stdout.splitlines()
        revert = next(
            i for i, line in enumerate(lines) if line.startswith('  revert-correction')
        )
        # A wrapped description continues at the description column (derived
        # from the group's longest command name), never at the name column.
        description_column = len(lines[revert]) - len(
            lines[revert].lstrip()[len('revert-correction'):].lstrip()
        )
        continuation = lines[revert + 1]
        assert continuation.startswith(' ' * description_column)
        assert not continuation[description_column:].startswith(' ')

    def test_delegated_verb_help_uses_designed_chrome(self, monkeypatch):
        monkeypatch.setenv('FORCE_COLOR', '1')
        monkeypatch.delenv('NO_COLOR', raising=False)

        for verb in ('setup', 'install'):
            result = _run_cli(verb, '--help')
            assert result.returncode == 0
            assert '\x1b[2moptions\x1b[0m' in result.stdout

    def test_delegated_verb_errors_use_designed_shape(self):
        result = _run_cli('setup', '--scope', 'invalid')

        assert result.returncode == 2
        assert 'usage:' not in result.stderr
        assert "see 'daecore setup --help'" in result.stderr


class TestUsageErrors:
    def test_flag_error_renders_shape_not_usage_dump(self):
        result = _run_cli('store', 'relocate')  # --to is required
        assert result.returncode == 2
        assert 'usage:' not in result.stderr
        assert 'required' in result.stderr
        assert "see 'daecore store relocate --help'" in result.stderr
