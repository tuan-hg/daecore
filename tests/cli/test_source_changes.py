"""`daecore sources --ignore` and `--declare` save settings lines without anyone typing a workspace ID."""
import json
import sys

import pytest

from daecore.cli.entry import main
from daecore.config import load_authority_document
from daecore.workspace.registry import WorkspaceEntry
from daecore.workspace.registry_changes import set_workspace_disabled
from tests._helpers.workspace_registry import register_workspace


def _files(root, *paths: str) -> None:
    for path in paths:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text('A note that a person wrote.\n', encoding='utf-8')


@pytest.fixture
def atlas(tmp_path, monkeypatch):
    """A workspace with documents, beside one whose section stands directly below."""
    home, root, other = tmp_path / 'home', tmp_path / 'atlas', tmp_path / 'other'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    _files(root, 'README.md', 'docs/plan.md', 'drafts/a.md', 'drafts/b.md', 'records/builds.csv', 'handbook/a.html',
           'handbook/b.html', 'handbook/run.log')
    _files(other, 'keep.md')
    (home / 'daecore.toml').write_text(
        'schema_version = 2\n\n# Atlas — kept by hand\n[workspace."ws-atlas"]\n\n'
        '# Other — do not touch\n[workspace."ws-other"]\n', encoding='utf-8', newline='\n')
    register_workspace(WorkspaceEntry('ws-atlas', 'Atlas', str(root)))
    register_workspace(WorkspaceEntry('ws-other', 'Other', str(other)))
    return home, root


@pytest.fixture
def run(monkeypatch, capsys):
    def command(*arguments: str) -> tuple[int, str]:
        monkeypatch.setattr(sys, 'argv', ['daecore', 'sources', *arguments])
        with pytest.raises(SystemExit) as done:
            main()
        captured = capsys.readouterr()
        return done.value.code, captured.out if done.value.code == 0 else captured.err + captured.out
    return command


def _section(workspace_id='ws-atlas'):
    return load_authority_document().stanzas[workspace_id]


def test_an_ignore_line_is_saved_and_the_files_it_leaves_out_are_named(atlas, run):
    home, _ = atlas
    code, output = run('-w', 'Atlas', '--ignore', '/drafts/')

    assert code == 0, output
    assert _section().ignore_patterns == ('/drafts/',) and _section('ws-other').ignore_patterns == ()
    assert '# Other — do not touch\n[workspace."ws-other"]\n' in (home / 'daecore.toml').read_text(encoding='utf-8')
    assert (home / 'daecore.toml.last-valid').read_bytes() == (home / 'daecore.toml').read_bytes()
    lines = [line.strip() for line in output.splitlines()]
    assert '"/drafts/",' in lines and lines[lines.index('Daecore will no longer index 2 files') + 1:][:2] == ['drafts/a.md', 'drafts/b.md']
    assert 'ws-atlas' not in output and 'Run daecore sync to update search' in output.replace('`', '')


def test_the_current_folder_names_the_workspace(atlas, run, monkeypatch):
    _, root = atlas
    monkeypatch.chdir(root / 'handbook')
    assert run('--declare', 'a.html')[0] == 0
    source, = _section().sources
    assert (source.name, source.path, source.files) == ('a', 'handbook/a.html', ())
    monkeypatch.chdir(root.parent)
    code, output = run('--ignore', '/drafts/')
    assert code == 2 and 'use -w WORKSPACE with --ignore' in output


def test_a_later_line_can_bring_files_back_and_a_line_in_force_is_not_saved_twice(atlas, run):
    home, _ = atlas
    run('-w', 'Atlas', '--ignore', '/drafts/*')
    code, output = run('-w', 'Atlas', '--json', '--ignore', '!/drafts/a.md', '--ignore', '!/drafts/a.md')
    result = json.loads(output)
    assert code == 0 and (result['newly_included'], result['excluded']) == (['drafts/a.md'], [])
    assert result['lines'] == ['!/drafts/a.md'] and result['memory_cites'] == []

    before = (home / 'daecore.toml').read_bytes()
    result = json.loads(run('-w', 'Atlas', '--json', '--ignore', '!/drafts/a.md')[1])
    assert result['saved'] is False and (home / 'daecore.toml').read_bytes() == before
    # The earlier line no longer decides alone, so saving it again has an effect.
    result = json.loads(run('-w', 'Atlas', '--json', '--ignore', '/drafts/*')[1])
    assert result['saved'] is True and result['excluded'] == ['drafts/a.md']
    assert _section().ignore_patterns == ('/drafts/*', '!/drafts/a.md', '/drafts/*')


def test_lines_given_together_are_saved_in_the_order_given(atlas, run):
    run('-w', 'Atlas', '--ignore', '/drafts/b.md')
    result = json.loads(run('-w', 'Atlas', '--json', '--ignore', '!/drafts/*.md', '--ignore', '/drafts/b.md',
                            '--ignore', '/drafts/b.md')[1])
    assert result['lines'] == ['!/drafts/*.md', '/drafts/b.md'] and result['newly_included'] == []


def test_a_line_that_matches_nothing_yet_is_saved_and_said_so(atlas, run):
    code, output = run('-w', 'Atlas', '--ignore', '/later/')
    assert code == 0 and 'No indexed file changes now' in output and _section().ignore_patterns == ('/later/',)


@pytest.mark.parametrize(('arguments', 'reason'), [
    (('--ignore', 'C:/Program Files/Git/drafts/'), 'MSYS_NO_PATHCONV=1'),
    (('--ignore', '!C:\\drafts'), 'not the full path !C:\\drafts'),
    (('--ignore', '# a comment'), 'non-rule'),
    (('--ignore', ' '), 'empty'),
    (('--declare', 'handbook'), 'is a folder; add --files "*.html"'),
    (('--declare', 'records/builds.csv', '--files', '*'), 'is one file'),
    (('--declare', 'records/missing.csv'), 'does not exist'),
    (('--declare', '../other/keep.md'), 'must be inside'),
    (('--declare', '.git', '--files', '*'), 'never indexable'),
    (('--files', '*'), '--files needs --declare'),
])
def test_a_line_that_cannot_work_is_refused_and_nothing_is_saved(atlas, run, arguments, reason):
    home, root = atlas
    (root / '.git').mkdir()
    before = (home / 'daecore.toml').read_bytes()
    code, output = run('-w', 'Atlas', *arguments)
    assert code == 2 and reason in ' '.join(output.split()), output
    assert (home / 'daecore.toml').read_bytes() == before


def test_a_declared_folder_takes_only_the_files_it_names(atlas, run):
    code, output = run('-w', 'Atlas', '--declare', 'handbook', '--files', '*.html')
    assert code == 0, output
    lines = [line.strip() for line in output.splitlines()]
    assert lines[lines.index('Daecore will index 2 more files') + 1:][:2] == ['handbook/a.html', 'handbook/b.html']
    assert 'files = ["*.html"]' in lines and 'ws-atlas' not in output
    source, = _section().sources
    assert (source.name, source.path, source.files) == ('handbook', 'handbook', ('*.html',))

    assert json.loads(run('-w', 'Atlas', '--json', '--declare', 'handbook', '--files', '*.html')[1])['saved'] is False
    code, output = run('-w', 'Atlas', '--declare', 'handbook', '--files', '*')
    assert code == 2 and 'already declared as handbook' in ' '.join(output.split())


def test_source_names_stay_valid_and_apart(atlas, run):
    _, root = atlas
    _files(root, 'one/Daily Builds.csv', 'two/daily-builds.csv', '2026.log', 'été.log', '日記.log', f"{'x' * 40}.log")
    for path in ('one/Daily Builds.csv', 'two/daily-builds.csv', '2026.log', 'été.log', '日記.log', f"{'x' * 40}.log"):
        assert run('-w', 'Atlas', '--declare', path)[0] == 0
    assert [source.name for source in _section().sources] == [
        'daily_builds', 'daily_builds_2', 'source_2026', 'ete', 'source', 'x' * 32]


def test_settings_that_change_meanwhile_are_not_overwritten(atlas, run, monkeypatch):
    from daecore.status import source_review

    home, _ = atlas
    count = source_review.listing_change

    def edited_by_hand(*arguments, **named):
        with (home / 'daecore.toml').open('a', encoding='utf-8') as settings:
            settings.write('# my note\n')
        return count(*arguments, **named)

    monkeypatch.setattr(source_review, 'listing_change', edited_by_hand)
    code, output = run('-w', 'Atlas', '--ignore', '/drafts/')
    assert code == 1 and 'Nothing was saved' in output and 'changed while this command ran' in ' '.join(output.split())
    assert _section().ignore_patterns == () and '# my note' in (home / 'daecore.toml').read_text(encoding='utf-8')


def test_a_section_written_another_way_gets_the_line_to_add_by_hand(atlas, run):
    home, _ = atlas
    settings = home / 'daecore.toml'
    settings.write_text(settings.read_text(encoding='utf-8').replace(
        '[workspace."ws-atlas"]\n', '[workspace."ws-atlas"]\nignore = { patterns = ["/old/"] }\n'), encoding='utf-8')
    before = settings.read_bytes()
    code, output = run('-w', 'Atlas', '--ignore', '/drafts/')
    said = ' '.join(output.split())
    assert code == 1 and 'cannot extend' in said and '"/drafts/",' in said and settings.read_bytes() == before


def test_a_long_list_is_shortened_unless_every_file_is_asked_for(atlas, run):
    _, root = atlas
    _files(root, *(f'old/{number:02}.md' for number in range(12)))
    assert 'and 2 more' in run('-w', 'Atlas', '--ignore', '/old/')[1]
    output = run('-w', 'Atlas', '-v', '--ignore', '!/old/')[1]
    assert 'Daecore will index 12 more files' in output and 'old/11.md' in output and ' more\n' not in output


def test_lines_are_saved_when_the_files_cannot_be_counted(atlas, run, monkeypatch):
    from daecore.status import source_review

    def unreadable(*arguments, **named):
        raise RuntimeError('TraversalIncomplete')

    monkeypatch.setattr(source_review, 'listing_change', unreadable)
    code, output = run('-w', 'Atlas', '--ignore', '/drafts/')
    assert code == 0 and _section().ignore_patterns == ('/drafts/',)
    assert 'not counted' in output and 'could not read every folder' in output and 'Traversal' not in output


def test_a_disabled_workspace_keeps_its_lines_for_later(atlas, run):
    set_workspace_disabled('ws-atlas', True)
    code, output = run('-w', 'Atlas', '--ignore', '/drafts/')
    assert code == 0 and 'Search changes after you enable Atlas' in output
