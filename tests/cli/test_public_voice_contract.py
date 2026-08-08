from __future__ import annotations

import ast
import re
from pathlib import Path

from daecore.cli.archon_commands import BREACH_ACKNOWLEDGE_SENTENCE
from daecore.cli.portable_commands import (
    EXPORT_CONFIRMATION_SENTENCE,
    IMPORT_CONFIRMATION_SENTENCE,
)
from daecore.memory.forget import required_confirmation_phrase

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
    """Raw prints corrupt the lifecycle rail and leave frozen progress rows."""
    root = Path(__file__).resolve().parents[2]
    paths = [
        root / 'src' / 'daecore' / 'retrieval' / 'indexer.py',
        *(root / 'src' / 'daecore' / 'retrieval' / 'build').glob('*.py'),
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


def _public_markdown_paths(root: Path) -> list[Path]:
    paths = [
        root / 'CHANGELOG.md',
        root / 'README.md',
        root / 'LIMITATIONS.md',
        root / 'SECURITY.md',
    ]
    private_canon = root / 'docs' / 'master-design'
    paths.extend(
        path
        for path in (root / 'docs').rglob('*.md')
        if not path.is_relative_to(private_canon)
    )
    return paths


def test_destructive_confirmation_phrases_are_explicit_operator_acknowledgements() -> None:
    assert BREACH_ACKNOWLEDGE_SENTENCE == (
        'ACKNOWLEDGE potential tampering and unlock recall from a possibly '
        'mutated chain'
    )
    assert EXPORT_CONFIRMATION_SENTENCE == (
        'I understand this archive contains decrypted memory content'
    )
    assert IMPORT_CONFIRMATION_SENTENCE == (
        'I understand this import will overwrite local memory and re-encrypt '
        'foreign content under my master key'
    )
    assert required_confirmation_phrase(3) == (
        'I understand I am erasing 3 records and this cannot be undone after '
        '30 days'
    )
    assert required_confirmation_phrase(3, all_records=True) == (
        'I understand I am erasing ALL my Daecore memory and this cannot be '
        'undone after 30 days'
    )


def test_security_policy_ships_with_reporting_guidance() -> None:
    security_policy = Path(__file__).parents[2] / 'SECURITY.md'

    assert security_policy.is_file()
    policy = security_policy.read_text(encoding='utf-8')
    assert 'Report a vulnerability' in policy
    assert 'Do not include exploit details' in policy


def test_shipped_agent_instructions_use_neutral_professional_voice() -> None:
    root = Path(__file__).parents[2]
    paths = (
        root / 'src' / 'daecore' / 'server' / '__init__.py',
        root / 'src' / 'daecore' / 'setup' / 'templates' / 'AGENTS.md.tmpl',
        root / 'src' / 'daecore' / 'setup' / 'templates' / 'CLAUDE.md.tmpl',
        root / 'src' / 'daecore' / 'setup' / 'templates' / 'cursor'
        / 'rules' / '00-daecore-memory-layer.mdc',
        root / 'src' / 'daecore' / 'setup' / 'templates' / 'copilot'
        / 'instructions-section.md',
        root / 'src' / 'daecore' / 'setup' / 'templates' / 'shared'
        / 'host-context-bind.js',
    )
    for path in paths:
        text = path.read_text(encoding='utf-8')
        assert re.search(
            r'\b(?:I|we|our|us|me|my)\b', text, re.IGNORECASE,
        ) is None, path
        assert 'the maintainer' not in text.casefold(), path


def test_public_documentation_uses_neutral_professional_voice() -> None:
    root = Path(__file__).parents[2]
    for path in _public_markdown_paths(root):
        prose = _without_markdown_code(path.read_text(encoding='utf-8'))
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
