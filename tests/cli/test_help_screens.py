"""Help stays complete at every width, with one parser-backed command inventory."""
import io
import re
import shlex

from rich.cells import cell_len

from daecore.cli import help_screens
from daecore.cli.parser.builder import build_parser
from daecore.cli.parser.surface import command_routes
from tests.cli.test_cli_help_surface import _run_cli, _screen_commands


def test_bare_daecore_non_tty_is_one_usage_line_exit_2():
    result = _run_cli()
    assert result.returncode == 2 and result.stdout == ''
    assert result.stderr.startswith('usage: daecore <command>')
    assert "`daecore --help` for details" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1


def test_bare_group_lists_visible_members_and_keeps_usage_exit():
    result = _run_cli('memory')
    assert result.returncode == 2 and not result.stdout
    assert 'needs a subcommand' in result.stderr
    # reclassify is listed only while the optional classifier is installed.
    assert _screen_commands(result.stderr) == {'health', 'backup', 'send', 'receive', 'correct', 'revert'}
    assert 'restore' not in _screen_commands(result.stderr)


def test_front_door_is_a_recipe_and_preserves_it_on_narrow_screens(monkeypatch):
    for width in (24, 40, 80, 120):
        monkeypatch.setenv('COLUMNS', str(width))
        stream = io.StringIO()
        help_screens.render_front_door(stream=stream)
        text = stream.getvalue()
        compact = ''.join(text.split())
        assert text.startswith('  Daecore v')
        for value in ('one local-first memory shared across your AI agents', 'daecore setup',
                      'daecore add <path>', 'daecore search "..."', "Search your agents' memory"):
            assert ''.join(value.split()) in compact
        assert 'getting started' not in text and 'everyday' not in text
        assert max(map(cell_len, text.splitlines())) <= width


def test_root_sections_offer_the_live_inventory_without_retired_groups():
    result = _run_cli('--help')
    assert result.returncode == 0
    assert [s for s in result.stdout.splitlines() if s in ('Memory', 'Workspaces', 'Installation')] == [
        'Memory', 'Workspaces', 'Installation']
    assert not {'store', 'reports', 'version', 'absorb', 'unregister', 'install'} & _screen_commands(result.stdout)
    assert {'memory', 'add', 'remove', 'forget'} <= _screen_commands(result.stdout)
    assert '--version' in result.stdout and '--debug' in result.stdout


def test_every_leaf_help_retains_content_and_fits_narrow_widths(monkeypatch):
    from daecore.setup.cli import build_parser as setup_parser

    parsers = [build_parser()]
    parsers.extend(r.parser for r in command_routes(parsers[0]) if r.path != ('setup',))
    parsers += [setup_parser()]
    monkeypatch.setenv('NO_COLOR', '1')
    for parser in parsers:
        previous = None
        for width in (24, 40, 80, 120):
            monkeypatch.setenv('COLUMNS', str(width))
            stream = io.StringIO()
            parser.print_help(stream)
            text = stream.getvalue()
            # A command wider than the terminal keeps a line of its own, whole,
            # so it still copies as one command; every other line fits.
            wide = [line for line in text.splitlines() if cell_len(line) > width]
            assert all(re.fullmatch(r' *`[^`]+`', line) for line in wide), (parser.prog, width, text)
            assert not re.search(r'\{[^{} ]+,[^{}]+\}', text), parser.prog
            # Width may insert line breaks; it may not remove or invent content.
            content = ''.join(text.split())
            if previous is not None:
                assert content == previous, (parser.prog, width)
            previous = content


def test_examples_are_present_and_parse_through_the_current_owner():
    from daecore.setup.cli import build_parser as setup_parser

    root = build_parser()
    routes = {r.spelling: r.parser for r in command_routes(root)}
    for command in ('search', 'remember', 'forget', 'add', 'sync', 'update', 'doctor', 'setup'):
        parser = setup_parser() if command == 'setup' else routes[command]
        assert parser.examples, command
        for example in parser.examples:
            words = shlex.split(example)
            (parser if command == 'setup' else root).parse_args(words[2:] if command == 'setup' else words[1:])


def test_authored_help_is_readable_on_a_strict_ascii_stream(monkeypatch):
    monkeypatch.setenv('COLUMNS', '40')
    monkeypatch.setenv('NO_COLOR', '1')
    for route in command_routes(build_parser()):
        output = io.BytesIO()
        stream = io.TextIOWrapper(output, encoding='ascii', errors='strict')
        route.parser.print_help(stream)
        stream.flush()
        assert route.parser.prog in ' '.join(output.getvalue().decode('ascii').split())


def test_delegated_parsers_share_the_help_and_error_layout():
    for command in ('setup',):
        result = _run_cli(command, '--help')
        assert result.returncode == 0
        assert result.stdout.startswith(f'daecore {command}\n')
        assert '\nUsage\n' in result.stdout and '\nOptions\n' in result.stdout
        refused = _run_cli(command, '--invalid')
        assert refused.returncode == 2
        assert 'unrecognized argument: --invalid' in refused.stderr
        assert f"`daecore {command} --help` for details" in refused.stderr


def test_unknown_command_has_one_suggestion_pointer_and_no_inventory():
    result = _run_cli('serach')
    assert result.returncode == 2 and not result.stdout
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 2
    assert "'serach' is not a daecore command" in lines[0]
    assert "did you mean `search`?" in lines[1] and "`daecore --help` for details" in lines[1]
    missing = _run_cli('memory', 'receive')
    assert missing.returncode == 2
    assert 'required: RECEIVE_FILE, --listen' in missing.stderr
    assert "`daecore memory receive --help` for details" in missing.stderr
