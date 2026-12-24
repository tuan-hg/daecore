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


def test_checklist_style_marks_focus_with_weight_never_colour() -> None:
    from daecore.term._questionary import checklist_style

    rules = dict(checklist_style().style_rules)
    assert all('fg:' not in rule and '#' not in rule for rule in rules.values())
    for role in ('qmark', 'answer', 'pointer', 'selected'):
        assert 'bold' in rules[role].split(), (role, rules[role])
    for role in ('instruction', 'separator', 'choice-meta', 'choice-detail'):
        assert 'dim' in rules[role].split(), (role, rules[role])


def test_checklist_title_uses_stable_visual_columns() -> None:
    from daecore.term._questionary import checklist_title

    detail = ('class:choice-detail', 'MCP server in ~/.codex/config.toml')
    assert checklist_title('Codex CLI', detail[1], name_width=11, note='3 files', note_width=9) == [
        ('class:choice-name', 'Codex CLI    '), ('class:choice-meta', '3 files    '), detail]
    assert checklist_title('Codex CLI', detail[1], name_width=11) == [('class:choice-name', 'Codex CLI    '), detail]


def test_checklist_separator_is_compact_and_structural() -> None:
    from daecore.term._questionary import checklist_separator

    assert checklist_separator('Agents', 'connected for every workspace') == '── Agents · connected for every workspace ──'
