"""Interactive checklist styling stays quiet, legible, and state-driven."""
from __future__ import annotations


def test_checklist_style_never_paints_or_reverses_entire_rows() -> None:
    from daecore.term._questionary import checklist_style

    rules = dict(checklist_style().style_rules)
    for role in (
        'pointer', 'highlighted', 'selected', 'text',
        'choice-name', 'choice-meta', 'choice-detail',
    ):
        tokens = rules[role].split()
        assert not any(token.startswith('bg:') for token in tokens), (role, tokens)
        assert 'reverse' not in tokens, (role, tokens)
        assert 'noreverse' in tokens, (role, tokens)


def test_checklist_style_uses_theme_owned_ansi_roles_only() -> None:
    from daecore.term._questionary import checklist_style

    rules = dict(checklist_style().style_rules)
    assert all('#' not in rule for rule in rules.values())
    for role in ('qmark', 'answer', 'pointer', 'selected'):
        assert 'fg:ansicyan' in rules[role].split(), (role, rules[role])
    for role in ('instruction', 'separator', 'choice-meta', 'choice-detail'):
        assert 'dim' in rules[role].split(), (role, rules[role])
    assert all('ansigreen' not in rule for rule in rules.values())


def test_checklist_title_uses_stable_visual_columns() -> None:
    from daecore.term._questionary import checklist_title

    title = checklist_title(
        'Codex CLI',
        'user',
        'MCP server in ~/.codex/config.toml',
        name_width=11,
        meta_width=9,
    )

    assert title == [
        ('class:choice-name', 'Codex CLI    '),
        ('class:choice-meta', 'user       '),
        ('class:choice-detail', 'MCP server in ~/.codex/config.toml'),
    ]


def test_checklist_separator_is_compact_and_structural() -> None:
    from daecore.term._questionary import checklist_separator

    assert checklist_separator('Agent integrations', 'user scope · every workspace') == (
        '── Agent integrations · user scope · every workspace ──'
    )
