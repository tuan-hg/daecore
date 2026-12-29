"""Edits to one workspace's section keep every other byte of a hand-written settings file."""
import difflib
from dataclasses import replace
from pathlib import Path

import pytest

from daecore.config import SourceConfig, parse_authority_document
from daecore.workspace import section_text
from daecore.workspace.intake_settings import heading
from daecore.workspace.registry import Registry, WorkspaceEntry
from daecore.workspace.settings_writes import checked_settings

A, B = 'ws-' + 'a' * 26, 'ws-' + 'b' * 26
NEXT = f'# Beta — C:/beta\n# Evidence: daecore sources --workspace Beta\n[workspace."{B}"]\n'


def _registry() -> Registry:
    return Registry(workspaces=(WorkspaceEntry(A, 'Alpha', 'C:/alpha'), WorkspaceEntry(B, 'Beta', 'C:/beta')))


def _settings(section: str, after: str = '\n' + NEXT) -> str:
    return f'schema_version = 2\n\n[ignore]\npatterns = ["/shared/"]\n\n# Alpha — C:/alpha\n{section}{after}'


def _saved(text: str, edit, **change) -> tuple[str, list[str]]:
    """The checked result, and the lines a person sees added. Nothing they wrote may be missing."""
    payload = text.encode()
    stanza = parse_authority_document(payload, source=None).stanzas[A]
    result = checked_settings(
        payload, edit(text), _registry(), None, replace(
            stanza, ignore_patterns=(*stanza.ignore_patterns, *change.get('ignore', ())),
            sources=(*stanza.sources, *change.get('sources', ())))).decode()
    changes = list(difflib.ndiff(text.splitlines(), result.splitlines()))
    return result, [line[2:] for line in changes if line.startswith('+ ') and line[2:]]


def _ignore(text: str, *lines: str):
    return _saved(text, lambda value: section_text.with_ignore_lines(value, A, lines), ignore=lines)


HEAD = f'[workspace."{A}"]\n'
IGNORE = f'{HEAD}\n[workspace."{A}".ignore]\n'


@pytest.mark.parametrize(('section', 'added'), [
    (HEAD, [f'[workspace."{A}".ignore]', 'patterns = [', '    "/drafts/",', ']']),
    (f'{IGNORE}patterns = [\n    "/old/",  # why\n    # a note\n]\n', ['    "/drafts/",']),
    (f'{IGNORE}patterns = [\n  "/old/"  # no comma\n]\n', ['  "/old/",  # no comma', '  "/drafts/",']),
    (f'{IGNORE}patterns = [\n]\n', ['    "/drafts/",']),
    (f'{IGNORE}patterns = []\n', ['patterns = ["/drafts/"]']),
    (f"{IGNORE}patterns = ['/a#b/', \"c]d\"]  # both\n", ["patterns = ['/a#b/', \"c]d\", \"/drafts/\"]  # both"]),
    (f'{IGNORE}patterns = ["/old/",]\n', ['patterns = ["/old/", "/drafts/",]']),
    (f'{IGNORE}patterns = [\n    "/old/"]\n', ['    "/old/", "/drafts/"]']),
    (f'{IGNORE}# nothing yet\n', ['patterns = [', '    "/drafts/",', ']']),
    (f'{HEAD}\n[workspace."{A}".discovery]\nenabled = true\n# my own note\n',
     [f'[workspace."{A}".ignore]', 'patterns = [', '    "/drafts/",', ']']),
    (f"[ workspace . '{A}' ]\n", [f'[workspace."{A}".ignore]', 'patterns = [', '    "/drafts/",', ']']),
], ids=['no-table', 'list', 'no-last-comma', 'empty-list', 'empty-inline', 'inline', 'inline-comma', 'bracket-on-last-line',
        'table-without-list', 'own-note-kept', 'other-spelling'])
@pytest.mark.parametrize('ending', ['\n', '\r\n'], ids=['lf', 'crlf'])
@pytest.mark.parametrize('after', ['\n' + NEXT, NEXT], ids=['blank-line-between', 'directly-below'])
def test_an_ignore_line_goes_into_its_own_section_only(section, added, ending, after):
    text = _settings(section, after).replace('\n', ending)
    result, seen = _ignore(text, '/drafts/')

    assert seen == added
    assert result.endswith(NEXT.replace('\n', ending)) and result.count('\r\n') == (result.count('\n') if ending == '\r\n' else 0)


def test_a_new_table_stands_apart_from_the_next_section():
    result, _ = _ignore(_settings(HEAD), '/drafts/')
    assert result == _settings(f'{IGNORE}patterns = [\n    "/drafts/",\n]\n')


def test_a_last_section_without_a_final_line_end_gets_its_own_lines():
    text = _settings(f'{HEAD}\n[workspace."{A}".discovery]\nenabled = true', after='')
    text = text.replace('# Alpha — C:/alpha\n', f'{NEXT}\n# Alpha — C:/alpha\n')
    result, seen = _ignore(text, '/drafts/', '!/drafts/keep.md')

    assert result.startswith(text) and seen[-4:] == ['patterns = [', '    "/drafts/",', '    "!/drafts/keep.md",', ']']


@pytest.mark.parametrize('line', ['/a"b/', '\\#note.md', "/it's/", '/été/', '/tab\there/'])
def test_a_pattern_is_saved_exactly_as_typed(line):
    result, _ = _ignore(_settings(HEAD), line)
    assert parse_authority_document(result.encode(), source=None).stanzas[A].ignore_patterns == (line,)


@pytest.mark.parametrize('section', [
    f'[workspace."{A}"]\nignore = {{ patterns = ["/old/"] }}\n',
    f'[workspace."{A}"]\nignore.patterns = ["/old/"]\n',
    f'{IGNORE}patterns = ["""\n/old/"""]\n',
])
def test_a_section_in_another_form_is_left_to_a_person(section):
    with pytest.raises(section_text.SectionNotEditable):
        _ignore(_settings(section), '/drafts/')


def test_a_section_opened_only_by_its_tables_is_not_found_by_another_id():
    with pytest.raises(section_text.SectionNotEditable, match='not found'):
        section_text.with_ignore_lines(_settings(HEAD), 'ws-' + 'c' * 26, ['/drafts/'])


@pytest.mark.parametrize('ending', ['\n', '\r\n'], ids=['lf', 'crlf'])
def test_a_declared_source_goes_after_the_ones_the_workspace_has(ending):
    first = f'[[workspace."{A}".sources]]\nname = "log"\npath = "run.log"\n'
    text = _settings(f'{HEAD}\n{first}').replace('\n', ending)
    source = SourceConfig(name='handbook', path='handbook', files=('*.html', '!old/'))
    result, seen = _saved(text, lambda value: section_text.with_source(value, A, 'handbook', 'handbook', source.files),
                          sources=(source,))

    assert seen == [f'[[workspace."{A}".sources]]', 'name = "handbook"', 'path = "handbook"', 'files = ["*.html", "!old/"]']
    assert result.endswith(NEXT.replace('\n', ending))


def test_an_edit_that_reaches_another_section_is_refused():
    text = _settings(HEAD)
    with pytest.raises(section_text.SectionNotEditable, match='cannot extend'):
        _saved(text, lambda value: section_text.with_ignore_lines(value, B, ['/drafts/']), ignore=('/drafts/',))


def _moved(text: str) -> tuple[str, tuple[str, str]]:
    before = _registry().workspaces[0]
    after = WorkspaceEntry(A, 'Omega', str(Path('D:/omega')))
    registry = Registry(workspaces=(after, _registry().workspaces[1]))
    return section_text.with_heading(text, before, after, registry), heading(after, registry)


@pytest.mark.parametrize('ending', ['\n', '\r\n'], ids=['lf', 'crlf'])
@pytest.mark.parametrize('label', ['Alpha — C:/alpha', 'Alpha — C:/older', 'Older — C:/alpha'])
def test_a_moved_workspace_gets_its_new_folder_in_the_comment(label, ending):
    text = _settings(HEAD).replace('# Alpha — C:/alpha', f'# {label}\n# Evidence: daecore sources --workspace Alpha')
    result, lines = _moved(text.replace('\n', ending))

    assert result == text.replace(f'# {label}\n# Evidence: daecore sources --workspace Alpha', '\n'.join(lines)).replace('\n', ending)
    assert lines[1].endswith(' Omega')


@pytest.mark.parametrize('comment', [
    '# My main project\n# Evidence: daecore sources --workspace Alpha',
    '# Alpha — C:/alpha\n# Ask Sam before changing this',
    '# Notes — C:/elsewhere\n# Evidence: daecore sources --workspace Alpha',
    '',
])
def test_a_comment_a_person_wrote_stays_after_a_move(comment):
    text = _settings(HEAD).replace('# Alpha — C:/alpha', comment)
    assert _moved(text)[0] == text
