"""The documentation names only commands and options the CLI has, lists every host guide and every agent tool, gives
agents one setup prompt and marks collapsed sections."""
from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

from daecore.cli.help_screens import help_parser
from daecore.cli.parser.builder import build_parser
from daecore.cli.parser.surface import RouteKind, command_routes

ROOT = Path(__file__).resolve().parents[2]
# The changelog records commands as they were when each release shipped, and a
# release note waiting in changelog.d/ may name a command its change removed.
_HISTORY = {'CHANGELOG.md'}
_NOTES = 'changelog.d/'
_CODE_SPAN = re.compile(r'`([^`\n]+)`')
_FENCE = re.compile(r'^```[^\n]*\n(.*?)^```', re.MULTILINE | re.DOTALL)
# Words that end a command inside a shell line.
_SHELL_BREAK = {'|', '||', '&&', ';', '>', '>>', '<', '#', '2>&1'}


def _documents() -> list[Path]:
    listed = subprocess.run(['git', 'ls-files', '*.md'], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.split()
    return [ROOT / name for name in listed
            if name not in _HISTORY and not name.startswith('eval/')
            and not (name.startswith(_NOTES) and name != f'{_NOTES}README.md')]


def _commands(text: str):
    """Each line written in a code span or a code block."""
    for match in _CODE_SPAN.finditer(_FENCE.sub('', text)):
        yield match.group(1)
    for block in _FENCE.finditer(text):
        yield from block.group(1).splitlines()


def _words(line: str) -> list[str] | None:
    """The words of a line that runs ``daecore``, up to the end of the command."""
    try:
        words = shlex.split(line, posix=True)
    except ValueError:
        return None
    if words[:1] in (['$'], ['>'], ['PS>']):
        words = words[1:]
    if words[:1] != ['daecore']:
        return None
    words = words[1:]
    end = next((i for i, word in enumerate(words) if word in _SHELL_BREAK), len(words))
    return words[:end]


def _problems(text: str, pages, groups, root) -> list[str]:
    problems = []
    for line in _commands(text):
        words = _words(line)
        if not words:
            continue
        path: tuple[str, ...] = ()
        # A group's member follows it; options and operands follow the leaf.
        while words and (*path, words[0]) in pages:
            path = (*path, words.pop(0))
        # After the root or a group, a word that is not an option must be a command.
        if (not path or path in groups) and words and not words[0].startswith('-'):
            problems.append(f'unknown command in `{line}`')
            continue
        known = {name for action in pages.get(path, root)._actions for name in action.option_strings}  # noqa: SLF001
        if '--all' in words and ('-h' in words or '--help' in words):
            known.add('--all')
        for word in words:
            option = word.split('=', 1)[0]
            if option.startswith('-') and option != '-' and option not in known:
                problems.append(f'unknown option {option} in `{line}`')
    return problems


def _surface():
    root = build_parser(classifier_installed=True)
    routes = command_routes(root)
    pages = {route.path: help_parser(route) for route in routes}
    return pages, {route.path for route in routes if route.kind is RouteKind.GROUP}, root


def test_every_documented_command_and_option_exists():
    pages, groups, root = _surface()
    problems = [f'{document.relative_to(ROOT)}: {problem}'
                for document in _documents()
                for problem in _problems(document.read_text(encoding='utf-8'), pages, groups, root)]
    assert not problems, '\n'.join(problems)


def test_the_check_finds_a_command_or_option_the_cli_lacks():
    pages, groups, root = _surface()
    text = ('Run `daecore serach "x"`, `daecore memory reclassfy`, then `daecore memory backup D:/b --zip`.\n'
            '```bash\ndaecore setup --host claude --allow-editable-runtime | tee log\n```\n'
            'Fine: `daecore forget -w Atlas --dry-run`, `daecore --help --all`, `Get-Command daecore -All`.\n')
    assert _problems(text, pages, groups, root) == [
        'unknown command in `daecore serach "x"`',
        'unknown command in `daecore memory reclassfy`',
        'unknown option --zip in `daecore memory backup D:/b --zip`',
        'unknown option --allow-editable-runtime in `daecore setup --host claude --allow-editable-runtime | tee log`',
    ]


def test_every_host_guide_is_listed_where_readers_choose_a_host():
    """A guide missing from the documentation index or the README's host table is one readers never find."""
    guides = sorted(path.name for path in (ROOT / 'docs' / 'integrations').glob('*.md') if path.name != 'README.md')
    index = (ROOT / 'docs' / 'README.md').read_text(encoding='utf-8')
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    assert len(guides) >= 8
    assert [name for name in guides if f'(integrations/{name})' not in index] == []
    assert [name for name in guides if f'/docs/integrations/{name})' not in readme] == []


def test_the_readme_names_every_agent_tool():
    """The README lists the tools by the job each does; one it leaves out is one readers never learn of."""
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    assert [name for name in sorted(MCP_ENTRYPOINT_OPERATION_TYPES)
            if f'[`{name}`](https://github.com/tuan-hg/daecore/blob/main/docs/reference/mcp-tools.md#{name})'
            not in readme] == []


def test_every_host_guide_follows_the_shared_layout():
    """Readers compare hosts page by page; a guide laid out differently hides its files or its removal steps."""
    for path in sorted((ROOT / 'docs' / 'integrations').glob('*.md')):
        if path.name == 'README.md':
            continue
        text = path.read_text(encoding='utf-8')
        headings = re.findall(r'^## (.+)$', text, re.MULTILINE)
        assert text.split('\n\n')[1].startswith('This guide covers what `daecore setup` changes in'), path.name
        assert headings[:2] == ['Connect', 'What setup writes'], (path.name, headings)
        assert headings[-4].endswith("'s own memory"), (path.name, headings)
        assert headings[-3] == 'Troubleshooting', (path.name, headings)
        assert headings[-2].startswith('Remove Daecore from '), (path.name, headings)
        assert headings[-1] == 'Related pages', (path.name, headings)


_SETUP_PROMPT = re.compile(r'^```text\n(Install and set up Daecore.*?)^```', re.MULTILINE | re.DOTALL)


def test_the_readme_and_quickstart_give_agents_the_same_setup_prompt():
    """Readers copy the agent setup prompt from either page, so a change to one copy must reach the other."""
    readme, quickstart = (_SETUP_PROMPT.findall((ROOT / name).read_text(encoding='utf-8'))
                          for name in ('README.md', 'docs/quickstart.md'))
    assert len(readme) == 1
    assert quickstart == readme


_CLOSED_SECTION = re.compile(r'<details(?![^>]*\bopen\b)[^>]*>\s*<summary>(.*?)</summary>', re.DOTALL)


def test_every_collapsed_section_says_it_expands():
    """A reader cannot tell a collapsed section opens unless its summary says so."""
    unmarked = [f'{document.relative_to(ROOT)}: {summary}'
                for document in _documents()
                for summary in _CLOSED_SECTION.findall(document.read_text(encoding='utf-8'))
                if not summary.endswith('(Click to expand)')]
    assert not unmarked, '\n'.join(unmarked)


def test_the_expand_check_finds_an_unmarked_collapsed_section():
    text = ('<details>\n<summary>Hidden</summary>\n</details>\n'
            '<details open>\n<summary>Shown</summary>\n</details>\n'
            '<details>\n<summary><strong>Marked</strong> (Click to expand)</summary>\n</details>\n')
    assert [s for s in _CLOSED_SECTION.findall(text) if not s.endswith('(Click to expand)')] == ['Hidden']
