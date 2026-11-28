from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

from daecore.memory.erasure_selection import required_confirmation_phrase

pytestmark = pytest.mark.ci

_FIRST_PERSON = re.compile(
    r'\b(?:I|we|our|us|me|my)\b|\bthe maintainer\b',
    re.IGNORECASE,
)
_INTERNAL_STAGE_MARKER = re.compile(
    r'\b(?:ADR\s+)?Decision\s+\d+(?:\.\d+)?\b'
    r'|\bPhase\s*\d+(?:\.\d+)?\b'
    r'|\b(?:DEC|SC)-\d+\b',
    re.IGNORECASE,
)


def test_terminal_titles_do_not_echo_the_typed_command() -> None:
    """The shell already shows argv; terminal chrome names the task instead."""
    root = Path(__file__).resolve().parents[2]
    pattern = re.compile(r"term\.(?:header|lifecycle)\(\s*f?['\"]daecore\b")
    offenders = [
        path.relative_to(root).as_posix()
        for path in (root / 'src' / 'daecore' / 'cli').rglob('*.py')
        if pattern.search(path.read_text(encoding='utf-8'))
    ]

    assert offenders == []


def test_refresh_build_paths_do_not_write_around_terminal_renderer() -> None:
    """Raw prints corrupt the lifecycle flow and leave frozen progress rows."""
    root = Path(__file__).resolve().parents[2]
    retrieval = root / 'src' / 'daecore' / 'retrieval'
    paths = [
        *(retrieval / name for name in ('rebuild.py', 'file_ingest.py', 'file_passages.py', 'file_turns.py',
                                        'sweep.py', 'embedders.py', 'freshness.py')),
        *(retrieval / 'build').glob('*.py'),
    ]
    offenders: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == 'print'
            for node in ast.walk(tree)
        ):
            offenders.append(path.relative_to(root).as_posix())

    assert offenders == []


def _without_markdown_code(text: str) -> str:
    """Remove examples whose tokens are not documentation prose."""
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    text = re.sub(r'`[^`\n]*`', '', text)
    return text


_QUOTATION = re.compile(r'"[^"\n]*"|“[^”\n]*”')


def _without_quotations(text: str) -> str:
    """Remove quoted speech: a question or prompt someone says may use the first person; the pages may not."""
    return _QUOTATION.sub('', text)


def test_the_voice_check_allows_the_first_person_only_inside_quotations() -> None:
    prose = 'Ask **"Why did we pick Postgres?"** or “What did I save?” We recommend asking.'
    assert _FIRST_PERSON.findall(_without_quotations(prose)) == ['We']


def _public_markdown_paths(root: Path) -> list[Path]:
    paths = [
        root / 'CHANGELOG.md',
        root / 'README.md',
        root / 'SECURITY.md',
    ]
    # Release notes waiting for the next version become CHANGELOG.md text, and
    # Towncrier accepts a note whose name lacks the .md ending.
    paths.extend(path for path in (root / 'changelog.d').iterdir() if path.is_file())
    for directory, children, files in os.walk(root / 'docs'):
        children[:] = [name for name in children if name != 'master-design']
        paths.extend(Path(directory) / name for name in files if name.endswith('.md'))
    return paths


def test_destructive_confirmation_phrases_are_explicit_operator_acknowledgements() -> None:
    assert required_confirmation_phrase(3) == (
        'I understand Daecore will permanently erase 3 memories and cannot '
        'restore them'
    )
    assert required_confirmation_phrase(1) == (
        'I understand Daecore will permanently erase 1 memory and cannot '
        'restore them'
    )
    assert required_confirmation_phrase(3, all_records=True) == (
        'I understand Daecore will permanently erase ALL 3 of my memories '
        'and cannot restore them'
    )


def test_security_policy_ships_with_reporting_guidance() -> None:
    security_policy = Path(__file__).parents[2] / 'SECURITY.md'

    assert security_policy.is_file()
    policy = security_policy.read_text(encoding='utf-8')
    assert 'Report a vulnerability' in policy
    assert 'Do not include exploit details' in policy


def test_shipped_agent_instructions_use_neutral_professional_voice() -> None:
    """Every packaged template is model-visible once installed.

    The directory is enumerated rather than listed by name so a renamed,
    added, or retired template cannot quietly leave the voice rule behind.
    """
    root = Path(__file__).parents[2]
    templates = sorted(
        path
        for path in (root / 'src' / 'daecore' / 'setup' / 'templates').rglob('*')
        if path.is_file()
    )
    assert templates, 'no packaged setup templates found to scan'
    paths = (
        root / 'src' / 'daecore' / 'server' / '__init__.py',
        *templates,
    )
    for path in paths:
        text = path.read_text(encoding='utf-8')
        assert re.search(
            r'\b(?:I|we|our|us|me|my)\b', text, re.IGNORECASE,
        ) is None, path
        assert 'the maintainer' not in text.casefold(), path


# Two sections give the author's own account in the first person: the design page's opening and the README's
# section on why Daecore exists. Each runs from its heading to the next heading, the rest of each page uses the
# neutral voice, and neither refers to its author in the third person.
_AUTHOR_SECTIONS = {
    'docs/design-decisions.md': '# Why Daecore works this way',
    'README.md': '## Intelligence improves. Context should compound.',
}
_THIRD_PERSON_AUTHOR = re.compile(r'\bthe maintainer\b', re.IGNORECASE)


def _split_section(prose: str, heading: str) -> tuple[str | None, str]:
    """The section under ``heading``, up to the next heading, and the prose without it; None if it is absent."""
    lines = prose.split('\n')
    starts = [index for index, line in enumerate(lines) if line.rstrip() == heading]
    if len(starts) != 1:
        return None, prose
    start = starts[0]
    end = next((index for index in range(start + 1, len(lines)) if lines[index].startswith('#')), len(lines))
    return '\n'.join(lines[start:end]), '\n'.join(lines[:start] + lines[end:])


def test_an_author_section_ends_at_the_next_heading() -> None:
    prose = '# Guide\n\nRun it.\n\n## Why\n\nI built it.\n\n## Use\n\nWe recommend it.\n'
    author, rest = _split_section(prose, '## Why')
    assert _FIRST_PERSON.findall(author) == ['I']
    assert _FIRST_PERSON.findall(rest) == ['We']


def test_public_documentation_uses_neutral_professional_voice() -> None:
    root = Path(__file__).parents[2]
    pages = {path.relative_to(root).as_posix(): path for path in _public_markdown_paths(root)}
    assert set(_AUTHOR_SECTIONS) <= set(pages)
    for page, path in pages.items():
        prose = _without_quotations(_without_markdown_code(path.read_text(encoding='utf-8')))
        if page in _AUTHOR_SECTIONS:
            author, prose = _split_section(prose, _AUTHOR_SECTIONS[page])
            assert author is not None, (path, _AUTHOR_SECTIONS[page])
            assert _THIRD_PERSON_AUTHOR.search(author) is None, path
        assert _FIRST_PERSON.search(prose) is None, path


def test_shipped_source_and_public_docs_omit_private_stage_markers() -> None:
    root = Path(__file__).parents[2]
    source_paths = list((root / 'src' / 'daecore').rglob('*.py'))
    source_paths.extend((root / 'src' / 'daecore').rglob('*.yaml'))
    source_paths.extend((root / 'src' / 'daecore').rglob('*.tmpl'))

    for path in [*source_paths, *_public_markdown_paths(root)]:
        text = path.read_text(encoding='utf-8')
        if path.suffix == '.md':
            text = _without_markdown_code(text)
        assert _INTERNAL_STAGE_MARKER.search(text) is None, path
