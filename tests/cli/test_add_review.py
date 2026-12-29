"""What the review before an add shows, and what the approval binds."""
from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import exit_codes
from daecore.cli.commands.add import cmd_add
from daecore.retrieval import rebuild
from daecore.workspace.registry import load_registry
from daecore.workspace.scope import workspace_at_root
from tests._helpers.model_stubs import model_free_release_stack
from tests.cli._adding import add_folder, make_workspace
from tests.term.shape import closing_verdicts

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')


@pytest.mark.parametrize('key', ['s', 'y', 'n'])
def test_document_review_key_binds_the_displayed_lines_and_build(tmp_path, monkeypatch, capsys, key):
    import json
    import re
    import tomllib
    from contextlib import closing

    from daecore.cli.commands.sources import cmd_sources
    from daecore.config import authority_config_path, load_config
    from daecore.storage.index import connections
    from tests._authority_fixtures import write_authority

    root = tmp_path / 'review'
    make_workspace(root, doc_name='note\u200e[2].md', body='# Draft\n\nShort memo.\n')
    (root / 'guide.md').write_text('The team reviews these instructions before every release. ' * 10)
    (root / 'private.md').write_text('Short ignored document.')
    path = write_authority(authority_config_path().parent, global_ignore=('/private.md',))
    before = path.read_bytes()
    prompt = []

    def choose(*_args):
        prompt.append(capsys.readouterr().out)
        return key if len(prompt) == 1 else 'n'

    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', choose)
    with model_free_release_stack():
        rc = cmd_add(SimpleNamespace(path=str(root), yes=False))
    output = ''.join(prompt)
    assert '1 nearly empty' in output, output + capsys.readouterr().out
    assert 'private.md' not in output
    block = re.search(r'(?ms)^# Document review, \d{4}-\d{2}-\d{2}\n.*?^\]$', output).group()
    ((wsid, stanza),) = tomllib.loads(block)['workspace'].items()
    patterns = stanza['ignore']['patterns']
    assert patterns == ['/docs/note\u200e' + r'\[2\].md']
    if key == 'n':
        assert rc == exit_codes.FAILED and not load_registry().workspaces
        assert path.read_bytes() == before
        return
    assert rc == exit_codes.OK
    (entry,) = load_registry().workspaces
    assert entry.workspace_id == wsid
    label = json.dumps(f'{entry.display_name} — {entry.root_path}', ensure_ascii=False)[1:-1]
    header = f'\n# {label}\n# Evidence: daecore sources --workspace review\n[workspace."{wsid}"]\n'
    expected = header + ('\n' + block + '\n' if key == 's' else '')
    assert path.read_bytes() == before + expected.encode()
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as conn:
        indexed = {r[0] for r in conn.execute('SELECT DISTINCT source_path FROM chunks WHERE workspace_id=?', (wsid,))}
    capsys.readouterr()
    assert cmd_sources(SimpleNamespace(workspace='review', test_ignore=patterns, json=True)) == 0
    (preview,) = json.loads(capsys.readouterr().out)['workspaces']
    assert preview['kept'] == ['guide.md']
    assert indexed == (set(preview['kept']) if key == 's' else set(preview['kept'] + preview['excluded']))
    assert preview['excluded'] == ([] if key == 's' else ['docs/note\u200e[2].md'])


def test_add_review_previews_native_copies_without_decoding_and_yes_skips_review(tmp_path, monkeypatch, capsys):
    from daecore.config import authority_config_path
    from daecore.document_extraction.session import ExtractionSession
    from daecore.workspace import intake_review

    root = tmp_path / 'papers'
    root.mkdir()
    for name in ('first.pdf', 'second.pdf'):
        (root / name).write_bytes(b'These bytes need no PDF decoder for an exact comparison.')
    monkeypatch.setattr(ExtractionSession, 'extract', lambda *_a, **_kw: pytest.fail('preview requested a decode'))
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    output = capsys.readouterr().out
    assert 'second.pdf' in output and '1 copy' in output and 'nearly empty' not in output
    assert 'only for exact copies' in output and 'daecore sources --review' in output
    assert not load_registry().workspaces
    # A noninteractive registration never measures even an obviously flagged text.
    monkeypatch.setattr(intake_review, 'review_intake', lambda *_: pytest.fail('unexpected preview'))
    second = tmp_path / 'text'
    make_workspace(second, doc_name='short.md', body='A short note.')
    assert add_folder(second) == exit_codes.OK
    assert b'# Document review' not in authority_config_path().read_bytes()


def test_saved_review_lines_only_remove_flagged_files(tmp_path, monkeypatch, capsys):
    import tomllib
    from contextlib import closing

    from daecore.config import authority_config_path, load_config
    from daecore.status.source_review import preview_ignore_lines
    from daecore.storage.index import connections

    root = tmp_path / 'review'
    flagged = {'a.md', 'b.md', 'mixed/a.md', 'mixed/b.md', 'mixed/deep/a.md', 'mixed/deep/b.md'}
    keep = {'guide.md', 'mixed/guide.md'}
    for name in sorted(flagged | keep):
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name if name in flagged else (f'The guide for {name} explains how we run the checks. ' * 9))
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *_: 's')
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.OK, capsys.readouterr().out
    entry, = load_registry().workspaces
    lines = tomllib.loads(authority_config_path().read_text(encoding='utf-8'))['workspace'][entry.workspace_id]['ignore']['patterns']
    assert set(lines) == {'/a.md', '/b.md', '/mixed/a.md', '/mixed/b.md', '/mixed/deep/'}
    previous = SimpleNamespace(ignore_patterns=(), sources=(), discovery=SimpleNamespace(enabled=True))
    assert set(preview_ignore_lines(root, previous, lines)['excluded']) == flagged
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as conn:
        assert {row[0] for row in conn.execute('SELECT DISTINCT source_path FROM chunks')} == keep


def test_add_refuses_to_save_when_the_excluded_listing_changed_during_review(tmp_path, monkeypatch, capsys):
    from daecore.workspace import intake_review

    root = tmp_path / 'review'
    root.mkdir()
    (root / 'draft.md').write_text('Short draft.')
    guide = root / 'guide.md'
    guide.write_text('The team reviews the release instructions before every build. ' * 10)
    inspect = intake_review.review_intake

    def lose_guide(*args):
        report = inspect(*args)
        guide.unlink()
        return report

    monkeypatch.setattr(intake_review, 'review_intake', lose_guide)
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    output = capsys.readouterr().out
    assert 'listing changed during review' in output
    assert 'Save rules and exclude matches' not in output
    assert not load_registry().workspaces


def test_file_arriving_under_a_review_folder_during_the_save_prompt_refuses_add(tmp_path, monkeypatch, capsys):
    from daecore.config import authority_config_path

    root = tmp_path / 'review'
    folder = root / 'drafts'
    folder.mkdir(parents=True)
    for name in ('first.md', 'second.md'):
        (folder / name).write_text('Short draft.')
    authority = authority_config_path()
    previous = authority.read_bytes() if authority.exists() else None
    def save(*_):
        (folder / 'guide.md').write_text('A useful guide arrived during approval.')
        return 's'
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', save)
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    output = capsys.readouterr().out
    assert '/drafts/' in output and 'listing changed during review' in output
    assert (authority.read_bytes() if authority.exists() else None) == previous
    assert not load_registry().workspaces


def test_preapproval_uses_normalized_units_and_never_opens_an_ignored_document(tmp_path, monkeypatch, capsys):
    from daecore import file_read
    from daecore.config import authority_config_path
    from tests._authority_fixtures import write_authority

    root = tmp_path / 'manuals'
    root.mkdir()
    body = 'The technician checks the control before starting each shift. ' * 8
    (root / 'one.md').write_text(body)
    (root / 'two.md').write_text(body.replace('technician checks', 'technician   checks'))
    # With equal times neither file is the older version, so the later path is the copy.
    stamp = (root / 'one.md').stat().st_mtime_ns
    os.utime(root / 'two.md', ns=(stamp, stamp))
    private = root / 'unselected.md'
    private.write_text('Confidential note.')
    authority = write_authority(authority_config_path().parent, global_ignore=('/unselected.md',))
    before = authority.read_bytes()
    opened = set()
    real_open = file_read.open_checked_regular

    def observe(path, **kwargs):
        if Path(path).parent == root:
            opened.add(Path(path).name)
            assert Path(path) != private
        return real_open(path, **kwargs)

    monkeypatch.setattr(file_read, 'open_checked_regular', observe)
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    assert {'one.md', 'two.md'} <= opened
    assert '1 copy' in capsys.readouterr().out
    assert authority.read_bytes() == before and not load_registry().workspaces


@pytest.mark.parametrize('stdin_is_terminal', [True, False], ids=['answered-no', 'no-terminal'])
def test_add_that_is_not_approved_adds_nothing(tmp_path, monkeypatch, capsys, stdin_is_terminal):
    """Answering no cancels; with no terminal and no `--yes`, the refusal names the flag. Either way the
    screen says nothing was added once, and the registry stays empty."""
    root = tmp_path / 'repo-unapproved'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\nThe team reviews these steps before every release.\n')
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: stdin_is_terminal))
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    out = capsys.readouterr().out
    assert not load_registry().workspaces
    if stdin_is_terminal:
        assert closing_verdicts(out) == ['Cancelled — Nothing was added']
    else:
        assert 'Not approved' in out and '--yes' in out
        assert closing_verdicts(out) == ['Add did not finish — Nothing was added']


@pytest.mark.parametrize('found', ['nothing', 'unreadable'])
def test_the_review_shows_a_row_only_for_what_the_look_found(tmp_path, monkeypatch, capsys, found):
    """A look that finds nothing adds no row before the question; files it could not check show under their own
    label, never as suggestions."""
    from daecore.workspace import intake_review

    root = tmp_path / 'repo-review'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\n' + 'The team reviews these steps before every release. ' * 8)
    looked = []
    real = intake_review.review_intake

    def look(*args):
        report = real(*args)
        looked.append(report)
        if found == 'unreadable':
            report['unexamined'] = 2
        return report

    monkeypatch.setattr(intake_review, 'review_intake', look)
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    out = capsys.readouterr().out
    assert looked and not looked[0]['groups']
    assert 'Suggestions' not in out and 'daecore sources --review' not in out
    assert ('Not checked Could not preview 2 files.' in ' '.join(out.split())) == (found == 'unreadable')


def test_an_interactive_preview_shows_the_plan_without_reading_the_files(tmp_path, monkeypatch, capsys):
    """`--dry-run` answers with the review's short summary and never measures the files, even at a terminal."""
    from daecore.workspace import intake_review

    root = tmp_path / 'repo-preview'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\nThe team reviews these steps before every release.\n')
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(intake_review, 'review_intake', lambda *_: pytest.fail('a preview measured the files'))
    assert cmd_add(SimpleNamespace(path=str(root), yes=False, dry_run=True)) == exit_codes.OK
    out = capsys.readouterr().out
    assert 'Files 1 to index' in ' '.join(out.split()) and 'Suggestions' not in out
    assert closing_verdicts(out) == ['Preview only — Nothing was added']
    assert not load_registry().workspaces


def test_add_yes_and_interactive_yes_apply_the_same_resolved_plan(
    tmp_path, monkeypatch, capsys,
):
    root = tmp_path / 'repo-parity'
    make_workspace(
        root,
        doc_name='guide.md',
        body='# Guide\n\nEnough durable documentation to make this workspace indexable.\n',
    )
    captured = []
    built = []

    def intake(entry, *, expected_registry=None, compose_authority=None):
        # The transactional boundary receives the revalidated pre-absorb
        # registry snapshot and a stanza composer for the entry.
        assert expected_registry is not None
        assert compose_authority is not None
        captured.append(entry)
        return SimpleNamespace(workspaces=(entry,))

    monkeypatch.setattr(
        'daecore.workspace.config_transaction.run_intake_transaction', intake,
    )

    def build(*_args, **_kwargs):
        built.append(True)
        return {
            'chunk_count': 1,
            'workspace_chunks': {},
            'workspaces': 1,
            'scoped': False,
        }

    monkeypatch.setattr(
        'daecore.retrieval.rebuild.build_workspace_index',
        build,
    )
    monkeypatch.setattr(
        'daecore.approval.sys.stdin',
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setattr('daecore.workspace.intake.utc_now', lambda: datetime(2026, 7, 12, 12, 0, 0, tzinfo=UTC))

    monkeypatch.setattr('builtins.input', lambda: 'n')
    declined_rc = cmd_add(SimpleNamespace(path=str(root), yes=False))
    assert (declined_rc, captured, built) == (1, [], [])
    # A declined approval says what stayed unchanged instead of failing.
    declined = capsys.readouterr().out
    assert closing_verdicts(declined) == ['Cancelled — Nothing was added']
    assert '✗' not in declined
    monkeypatch.setattr('builtins.input', lambda: 'y')
    interactive_rc = cmd_add(SimpleNamespace(path=str(root), yes=False))
    yes_rc = cmd_add(SimpleNamespace(path=str(root), yes=True))

    assert interactive_rc == yes_rc == 0
    assert len(captured) == 2
    # Identity is minted per registration, so it is legitimately fresh in each
    # run; every other field of the resolved plan must be identical.
    import dataclasses

    def _without_identity(entry):
        return dataclasses.replace(entry, workspace_id='', source_ref='')

    assert _without_identity(captured[0]) == _without_identity(captured[1])
    assert captured[0].workspace_id != captured[1].workspace_id
    assert built == [True, True]


def test_add_refuses_when_the_approved_configuration_changes(tmp_path, monkeypatch, capsys):
    """A configuration change during the prompt is a different approval."""
    from daecore.approval import ApprovalDecision, ApprovalStatus
    from daecore.config import authority_config_path

    root = tmp_path / 'repo-stale'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\nOriginal approved source content.\n')

    def approve(**_kwargs):
        authority = authority_config_path()
        before = authority.read_bytes() if authority.exists() else b''
        authority.parent.mkdir(parents=True, exist_ok=True)
        authority.write_bytes(before + b'\n# changed after approval\n')
        return ApprovalDecision(ApprovalStatus.APPROVED, 'you answered yes')

    built = []
    monkeypatch.setattr('daecore.approval.approve_binary', approve)
    monkeypatch.setattr(
        'daecore.retrieval.rebuild.build_workspace_index',
        lambda *_args, **_kwargs: built.append(True),
    )

    assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == 1
    assert load_registry().workspaces == ()
    assert built == []
    rendered = capsys.readouterr().out
    assert 'Approve adding — you answered yes' in rendered
    assert 'Files or settings changed after you approved' in rendered
    assert closing_verdicts(rendered) == ['Add did not finish — Nothing was added']


@pytest.mark.parametrize('mutation', ['source-membership', 'source-content'])
@pytest.mark.parametrize('registered', [False, True], ids=['new', 'registered-unpublished'])
def test_add_completes_when_files_change_during_approval(tmp_path, monkeypatch, mutation, registered):
    """File edits during the prompt never stop `add`: publication catches up an
    edited file, and a new file is left to the next sync."""
    import hashlib
    from contextlib import closing

    from daecore.approval import ApprovalDecision, ApprovalStatus
    from daecore.config import load_config
    from daecore.storage.index import connections, file_ledger

    root = tmp_path / 'repo-changing'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\nOriginal approved source content.\n')
    guide = root / 'docs' / 'guide.md'

    if registered:
        with mock.patch.object(rebuild, 'build_workspace_index', side_effect=RuntimeError('interrupted')):
            assert add_folder(root) == exit_codes.PARTIAL

    def approve(**_kwargs):
        if mutation == 'source-membership':
            (root / 'docs' / 'late.md').write_text('# Late\n\nWritten while approval was open.\n', encoding='utf-8')
        else:
            guide.write_text('# Guide\n\nContent changed after approval.\n', encoding='utf-8')
        return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

    monkeypatch.setattr('daecore.approval.approve_binary', approve)
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.OK
    entry = workspace_at_root(load_registry(), root)
    assert entry is not None
    with closing(connections.open_db(load_config().index_path)) as conn:
        indexed = file_ledger.read_files(conn, entry.workspace_id)
        record = file_ledger.read_workspace(conn, entry.workspace_id)
    assert {key: row.stored_fingerprint for key, row in indexed.items()} == {
        'docs/guide.md': hashlib.sha256(guide.read_bytes()).hexdigest()}
    assert record.sweep_requested > record.sweep_covered


def test_add_refuses_a_config_change_that_lands_after_the_final_check(tmp_path, monkeypatch, capsys):
    """The registering transaction re-checks the configuration the plan approved."""
    from daecore.config import authority_config_path
    from daecore.workspace import intake

    root = tmp_path / 'repo-late-config'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\nApproved source content.\n')
    validate = intake.validate_intake_plan

    def validate_then_change(plan):
        stale = validate(plan)
        authority = authority_config_path()
        before = authority.read_bytes() if authority.exists() else b'schema_version = 2\n'
        authority.write_bytes(before + b'# changed after the final check\n')
        return stale

    monkeypatch.setattr(intake, 'validate_intake_plan', validate_then_change)

    assert cmd_add(SimpleNamespace(path=str(root), yes=True)) == exit_codes.FAILED
    assert "Daecore's settings file was created or deleted since the review" in capsys.readouterr().out
    assert load_registry().workspaces == ()


@pytest.mark.parametrize('assume_yes', [True, False], ids=['--yes', 'terminal'])
def test_one_blank_line_sets_the_review_apart_from_the_approval(tmp_path, monkeypatch, capsys, assume_yes):
    root = tmp_path / 'repo-apart'
    # Long enough that the look at the files flags nothing, so the question is the plain yes-or-no one.
    make_workspace(root, doc_name='a.md', body='# Alpha\n\n' + 'The alpha workspace documentation describes the '
                                                'release process the team follows. ' * 8)
    monkeypatch.setenv('NO_COLOR', '1')
    if not assume_yes:
        monkeypatch.setattr('daecore.approval.sys.stdin', SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr('builtins.input', lambda: 'y')
    with mock.patch.object(rebuild, 'build_workspace_index', side_effect=RuntimeError('boom')):
        cmd_add(SimpleNamespace(path=str(root), yes=assume_yes))

    lines = capsys.readouterr().out.splitlines()
    # The question, or the approval row when --yes answers it, follows the review after one blank line.
    first = next(index for index, line in enumerate(lines) if '[y/N]' in line or '· Approve adding' in line)
    assert lines[first - 1] == '' and lines[first - 2].strip(), lines
