"""Unit tests for the per-document corpus_date resolver.

Pins the tier precedence (front matter > in-text marker > file name > git
commit date), the conservative body-marker regex, and — critically — the fail-soft
contract of the git tier: a non-git root, an untracked file, a missing git
binary, and a git timeout each resolve to None without an exception escaping
into the ingest path.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from daecore.retrieval import corpus_date as cd
from tests._helpers.git import run_git as _git


@pytest.mark.parametrize('mechanism', ['fsmonitor', 'filter'])
def test_source_git_configuration_cannot_execute_during_dating(tmp_path, mechanism):
    import os

    _git(tmp_path, 'init', '-q')
    source = tmp_path / 'notes.md'
    source.write_bytes(b'undated content\n')
    (tmp_path / '.gitattributes').write_text('*.md filter=source-helper\n')
    _git(tmp_path, 'add', '.')
    _git(tmp_path, 'commit', '-q', '-m', 'initial', date='2026-10-01T00:00:00+00:00')
    marker = tmp_path / 'helper-ran'
    hook = tmp_path / 'helper.sh'
    hook.write_text(f'#!/bin/sh\nprintf executed > "{marker.as_posix()}"\ncat\n')
    hook.chmod(0o700)
    setting = 'core.fsmonitor' if mechanism == 'fsmonitor' else 'filter.source-helper.clean'
    _git(tmp_path, 'config', setting, hook.as_posix())
    source.write_bytes(b'undated content\n')
    os.utime(source, (source.stat().st_atime, source.stat().st_mtime + 2))
    result = _date('notes.md', '', repo_root=tmp_path)
    assert not marker.exists(), 'corpus dating executed repository-supplied code'
    assert result == '2026-10-01T00:00:00Z'


def _date(*args, **kwargs):
    """The resolved date alone; the basis has its own tests."""
    return cd.resolve_corpus_date(*args, **kwargs)[0]


@pytest.mark.parametrize('fallback', [False, True])
def test_signature_configuration_cannot_execute_in_either_history_reader(tmp_path, monkeypatch, fallback):
    _git(tmp_path, 'init', '-q')
    (tmp_path / 'note.md').write_text('Undated content.\n', encoding='utf-8')
    _git(tmp_path, 'add', 'note.md')
    _git(tmp_path, 'commit', '-q', '-m', 'initial', date='2026-10-01T00:00:00+00:00')
    raw = subprocess.check_output(['git', 'cat-file', 'commit', 'HEAD'], cwd=tmp_path)
    raw = raw.replace(b'\n\n', b'\ngpgsig -----BEGIN PGP SIGNATURE-----\n fixture\n -----END PGP SIGNATURE-----\n\n', 1)
    signed = subprocess.check_output(['git', 'hash-object', '-t', 'commit', '-w', '--stdin'],
                                      cwd=tmp_path, input=raw).decode().strip()
    _git(tmp_path, 'update-ref', 'HEAD', signed)
    marker = tmp_path / 'helper-ran'
    helper = tmp_path / 'verify.sh'
    helper.write_text(f'#!/bin/sh\nprintf executed > "{marker.as_posix()}"\nexit 1\n')
    helper.chmod(0o700)
    _git(tmp_path, 'config', 'log.showSignature', 'true')
    _git(tmp_path, 'config', 'gpg.program', helper.as_posix())
    run = subprocess.run
    history_calls = []

    def inspect(command, **kwargs):
        if 'log' in command:
            history_calls.append(command)
            if fallback and '--name-only' in command:
                raise subprocess.TimeoutExpired(command, 30)
        return run(command, **kwargs)

    monkeypatch.setattr(cd.subprocess, 'run', inspect)
    assert _date('note.md', '', repo_root=tmp_path) == '2026-10-01T00:00:00Z'
    assert len(history_calls) == (2 if fallback else 1)
    assert not marker.exists()


@pytest.fixture(autouse=True)
def _clear_git_caches():
    """The batched git tier caches per (repo, HEAD) at module level; tests
    monkeypatch subprocess with per-test behavior, so stale cache entries
    from a prior test would shadow the current test's fake."""
    cd._REPO_DATES_CACHE.clear()
    cd._TRACKED_CACHE.clear()
    yield
    cd._REPO_DATES_CACHE.clear()
    cd._TRACKED_CACHE.clear()


def _fake_git(walk_stdout: str, tracked=None):
    """Subprocess fake speaking the batched-tier contract: a clean status; the
    rev-parse probe names the work tree, its top level (the cwd) and HEAD;
    `ls-tree` lists ``tracked`` (by default every path the walk names); the
    --name-only walk returns `walk_stdout`; a per-file `git log -1` fallback
    returns nothing."""
    if tracked is None:
        tracked = [line for line in walk_stdout.splitlines() if line and not line.startswith("\x01")]

    def fake_run(cmd, **kwargs):
        def completed(command, code, *, stdout, stderr=''):
            output = stdout if kwargs.get('text') else stdout.encode()
            return subprocess.CompletedProcess(command, code, stdout=output, stderr=stderr)

        if 'config' in cmd:
            return completed(cmd, 1, stdout='', stderr='')
        if "rev-parse" in cmd:
            output = f"true\n{kwargs['cwd']}\nabc123\n"
            if '--git-path' in cmd:
                output += f"{kwargs['cwd']}/.git/objects\n{kwargs['cwd']}/.git/index\n"
            return completed(cmd, 0, stdout=output)
        if "status" in cmd:
            return completed(cmd, 0, stdout="", stderr="")
        if "ls-tree" in cmd:
            return completed(cmd, 0, stdout="".join(f"100644 blob {'a' * 40}\t{path}\x00" for path in tracked),
                                               stderr="")
        if "--name-only" in cmd:
            output = walk_stdout
            if '-z' in cmd and '\0' not in output:
                fields = []
                first = False
                for line in output.splitlines():
                    if line.startswith('\x01'):
                        fields.append('\0' + line + '\0')
                        first = True
                    elif line:
                        fields.append(('\n' if first else '') + line + '\0')
                        first = False
                output = ''.join(fields)
            return completed(cmd, 0, stdout=output, stderr="")
        return completed(cmd, 0, stdout="\n", stderr="")
    return fake_run


@pytest.mark.parametrize('name', ['notes\tname.md', '"quoted".md', 'line\nname.md', '\nleading.md',
                                 '\x01header-looking.md', 'café.md'])
def test_git_path_framing_preserves_special_characters(monkeypatch, tmp_path, name):
    import json

    def run(command, **kwargs):
        # Model Git's actual quoted spelling on the old line protocol, and
        # exact path bytes on the NUL protocol. A history entry is not a path.
        walk = ('\0\x012026-10-01T00:00:00+00:00 \0\n' + name + '\0'
                if '-z' in command else '\x012026-10-01T00:00:00+00:00\n'
                + (json.dumps(name, ensure_ascii=False) if name != 'café.md' else name) + '\n')
        return _fake_git(walk, tracked=[name])(command, **kwargs)

    monkeypatch.setattr(cd.subprocess, 'run', run)
    assert cd.resolve_corpus_date(name, '', repo_root=tmp_path) == (
        '2026-10-01T00:00:00Z', cd.LAST_COMMITTED,
    )


def test_git_pipe_decoding_keeps_cr_crlf_and_lf_paths_distinct(monkeypatch, tmp_path):
    names = ['line\rname.md', 'line\r\nname.md', 'line\nname.md']
    walk = ''.join(f'\0\x012026-10-0{i + 1}T00:00:00+00:00 \0\n{name}\0'
                   for i, name in enumerate(names))
    fake, run = _fake_git(walk, tracked=names), subprocess.run

    def piped(command, **kwargs):
        response = fake(command, **kwargs)
        payload = response.stdout.encode() if isinstance(response.stdout, str) else response.stdout
        script = f'import sys; sys.stdout.buffer.write({payload!r})'
        # Use an actual byte pipe so universal-newline decoding cannot hide
        # behind the CompletedProcess strings returned by the Git test double.
        return run([sys.executable, '-c', script], **kwargs)

    monkeypatch.setattr(cd.subprocess, 'run', piped)
    with closing(cd.GitState()) as state:
        assert [_date(name, '', repo_root=tmp_path, git_state=state) for name in names] == [
            f'2026-10-0{i + 1}T00:00:00Z' for i in range(len(names))
        ]


def test_non_utf8_git_path_cannot_alias_a_valid_unicode_filename(monkeypatch, tmp_path):
    name = 'note\ufffd.md'
    walk = ('\0\x012026-10-02T00:00:00+00:00 \0\nnote\udcff.md\0'
            '\0\x012026-10-01T00:00:00+00:00 \0\n' + name + '\0')
    fake, run = _fake_git(walk, tracked=[name, 'note\udcff.md']), subprocess.run

    def piped(command, **kwargs):
        response = fake(command, **dict(kwargs, text=True))
        payload = response.stdout.encode('utf-8', errors='surrogateescape')
        return run([sys.executable, '-c', f'import sys; sys.stdout.buffer.write({payload!r})'], **kwargs)

    monkeypatch.setattr(cd.subprocess, 'run', piped)
    assert _date(name, '', repo_root=tmp_path) == '2026-10-01T00:00:00Z'


def _front(fields: str, body: str = 'body\n', delimiter: str = '---') -> str:
    """A text whose front matter holds ``fields``."""
    return f'{delimiter}\n{fields}\n{delimiter}\n{body}'


def _front_date(fields: str, body: str = 'body\n', *, name: str = 'docs/x.md', delimiter: str = '---', **kwargs):
    """The date of a Markdown file whose front matter holds ``fields``."""
    kwargs.setdefault('repo_root', None)
    return _date(name, _front(fields, body, delimiter), reads_front_matter=True, **kwargs)


class TestFrontmatterTier:
    def test_frontmatter_date_used(self):
        assert _front_date('date: 2026-05-30') == '2026-05-30'

    def test_updated_is_secondary_key(self):
        assert _front_date('updated: 2025-12-12') == '2025-12-12'

    def test_date_wins_over_updated(self):
        assert _front_date('date: 2024-01-01\nupdated: 2025-01-01') == '2024-01-01'

    def test_garbage_frontmatter_date_falls_through(self):
        # A non-date value must not stamp; with no other signal → None.
        assert _front_date('date: soon', 'no marker\n') is None

    def test_frontmatter_wins_over_body_and_git(self):
        # Body marker AND a real repo present, but frontmatter still wins.
        assert _front_date('date: 2026-05-30', 'Superseded by ADR-9 on 2019-09-09\n',
                           name='src/daecore/retrieval/corpus_date.py', repo_root=_REPO_ROOT) == '2026-05-30'

    @pytest.mark.parametrize('fields', ['Date: 2024-03-01', '"date": 2024-03-01', "'DATE': '2024-03-01'"])
    def test_a_field_is_read_whatever_the_case_or_quoting_of_its_name(self, fields):
        assert _front_date(fields) == '2024-03-01'

    def test_a_long_front_matter_is_read_whole(self):
        fields = ''.join(f'key{number}: {"words " * 12}\n' for number in range(80)) + 'date: 2024-03-01'
        assert len(fields) > 4096 and _front_date(fields) == '2024-03-01'

    @pytest.mark.parametrize(('fields', 'expected'), [
        ('date = 2024-03-01', '2024-03-01'),
        ('date = "2024-03-01"', '2024-03-01'),
        ('date = 2024-03-03T23:30:00-03:00', '2024-03-04T02:30:00Z'),
        ('date = 2024-03-03T23:30:00', '2024-03-03'),
    ])
    def test_a_toml_block_gives_its_date(self, fields, expected):
        assert _front_date(fields, delimiter='+++') == expected

    def test_a_day_the_calendar_does_not_hold_leaves_the_next_date_to_count(self):
        assert _front_date('date: 2024-02-30\nupdated: 2024-03-01') == '2024-03-01'
        assert _front_date('date: 2024-02-30', name='docs/2024-01-05-x.md') == '2024-01-05'
        assert _front_date('date: 2024-02-30') is None

    def test_the_source_names_the_date_field(self):
        assert _front_date('when: 2024-04-01\ndate: 2024-03-01', options={'date_field': 'when'}) == '2024-04-01'
        # The named field replaces ``date``; ``updated`` still counts after it.
        assert _front_date('date: 2024-03-01', options={'date_field': 'when'}) is None
        assert _front_date('date: 2024-03-01\nupdated: 2024-05-01', options={'date_field': 'when'}) == '2024-05-01'

    def test_front_matter_counts_only_where_the_reader_reads_it(self):
        assert _date('docs/x.txt', _front('date: 2024-03-01'), repo_root=None) is None

    @pytest.mark.parametrize('fields', ['date: 2024-01-01\ndate: 2022-02-02', 'date: 2024-01-01\nDate: 2022-02-02'])
    def test_a_field_written_twice_states_no_date_and_the_next_source_counts(self, fields):
        assert _front_date(fields) is None
        assert _front_date(fields + '\nupdated: 2024-05-01') == '2024-05-01'
        assert _front_date('date: 2024-01-01\nupdated: 2024-05-01\nupdated: 2024-06-01') == '2024-01-01'

    @pytest.mark.parametrize(('written', 'expected'), [
        ('2001-12-14 21:59:43.10 -5', '2001-12-15T02:59:43.100000Z'),
        ('2001-12-14t21:59:43.10-05:00', '2001-12-15T02:59:43.100000Z'),
        ('2001-12-14 21:59:43.10', '2001-12-14'),
        ('2024-02-30 10:00:00 +1', None),
    ])
    def test_a_yaml_timestamp_is_read_as_yaml_reads_it(self, written, expected):
        assert _front_date(f'date: {written}') == expected

    def test_front_matter_that_is_not_valid_gives_no_date(self):
        assert _front_date('title: Notes: draft\ndate: 2024-03-01') is None


class TestBodyMarkerTier:
    def test_superseded_marker(self):
        assert _date(
            "docs/x.md", "# Title\n\nSuperseded by ADR-12 on 2023-07-08.\n",
            repo_root=None,
        ) == "2023-07-08"

    def test_updated_marker(self):
        assert _date(
            "docs/x.md", "Updated: 2024-03-04 by the team\n", repo_root=None,
        ) == "2024-03-04"

    def test_body_used_when_no_frontmatter(self):
        # No front matter, non-git root → body marker is the only signal.
        assert _date(
            "docs/x.md", "**Updated** 2022-02-02",
            repo_root="C:/nonexistent-not-a-repo",
        ) == "2022-02-02"

    def test_unrelated_date_in_prose_does_not_match(self):
        # A bare date with no superseded/updated prefix must NOT be picked up —
        # the marker regex is deliberately narrow to avoid prose false matches.
        assert _date("docs/x.md", "The incident on 2021-01-01 was unrelated to this note.",
                     repo_root=None) is None

    def test_no_marker_returns_none(self):
        assert _date("docs/x.md", "plain text, no dated marker", repo_root=None) is None

    def test_blank_lines_count_toward_the_marker_window(self):
        head = '\t> **Updated** 2024-03-01'.rjust(4096, '\n')
        assert _date('docs/note.md', head, repo_root=None) == '2024-03-01'
        assert _date('docs/note.md', '\n' + head, repo_root=None) is None

    def test_indented_header_after_blank_lines_still_takes_priority_over_a_marker(self):
        text = 'Updated 2024-01-01\r\n\r\n\u2003> **Date:**\r\n  2024-02-29'
        assert _date('docs/note.md', text, repo_root=None) == '2024-02-29'

    def test_a_header_day_the_calendar_does_not_hold_leaves_the_marker_to_count(self):
        assert _date('docs/plan.md', '# Plan\n\n> **Date:** 2024-02-30\n\nUpdated 2024-03-01.\n', repo_root=None) == (
            '2024-03-01')

    @pytest.mark.parametrize(('fields', 'delimiter'), [
        ('body = """\nupdated 2020-01-02\n"""', '+++'), ('updated: 2024-02-30', '---'), ('superseded: 2024-01-01', '---')])
    def test_a_line_of_the_front_matter_is_no_marker(self, fields, delimiter):
        assert _front_date(fields, '# Note\n', delimiter=delimiter) is None

    def test_markers_are_read_near_the_top_of_the_text_after_its_front_matter(self):
        fields = ''.join(f'key{number}: {"words " * 12}\n' for number in range(80)) + 'type: plan'
        assert _front_date(fields, 'Updated 2024-03-01.\n') == '2024-03-01'
        assert _date('docs/x.md', 'x' * 4096 + '\nUpdated 2024-03-01.\n', repo_root=None) is None


class TestFilenameTier:
    @pytest.mark.parametrize(('name', 'expected'), [
        ('notes/2024-03-01-standup.md', '2024-03-01'), ('2024-03-01-export.csv', '2024-03-01'),
        ('2024-03-03T233000-0300.md', '2024-03-03'), ('2024-02-30-note.md', None), ('note-2024-03-01.md', None)])
    def test_a_file_name_that_starts_with_a_day_dates_the_file(self, name, expected):
        assert cd.resolve_corpus_date(name, 'Words.\n', repo_root=None) == (
            (expected, cd.DATED_IN_DOCUMENT) if expected else (None, None))

    def test_the_source_can_turn_the_file_name_off(self):
        assert _date('2024-03-01-note.md', 'Words.\n', options={'date_from_filename': False}, repo_root=None) is None

    def test_a_date_the_text_states_wins_over_the_file_name(self):
        assert _date('2024-01-01-note.md', '# Note\n\n> **Date:** 2024-03-01\n', repo_root=None) == '2024-03-01'
        assert _front_date('date: 2024-03-01', name='2024-01-01-note.md') == '2024-03-01'


class TestTimestamps:
    def test_an_update_marker_keeps_its_utc_instant(self):
        assert _date(
            'docs/x.md', '> **Updated**: 2026-09-22T23:30:00.123456-07:00 # reviewed\nBody.',
            repo_root=None,
        ) == '2026-09-23T06:30:00.123456Z'

    def test_a_commit_late_in_the_evening_west_of_utc_belongs_to_the_next_utc_day(self, monkeypatch):
        monkeypatch.setattr(cd.subprocess, "run", _fake_git("\x012026-09-22T23:30:00-07:00\ndocs/x.md\n"))
        assert _date("docs/x.md", "", repo_root="/fake/repo") == "2026-09-23T06:30:00Z"

    def test_the_per_file_fallback_reports_the_same_utc_instant(self, monkeypatch):
        clean = _fake_git("", tracked=["docs/x.md"])

        def fake_run(cmd, **kwargs):
            if "log" in cmd and "--name-only" in cmd:
                raise subprocess.TimeoutExpired(cmd, 1)
            if "log" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=b"2026-09-22T23:30:00-07:00\n", stderr="")
            return clean(cmd, **kwargs)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert _date("docs/x.md", "", repo_root="/fake/repo") == "2026-09-23T06:30:00Z"

    @pytest.mark.parametrize(("written", "expected"), [
        ("2026-09-22T10:00:00+02:00", "2026-09-22T08:00:00Z"),
        ("2026-09-22T10:00:00Z", "2026-09-22T10:00:00Z"),
        ("2024-03-03T23:30:00.25-03:00", "2024-03-04T02:30:00.250000Z"),
        # Words around a timestamp do not keep it from UTC.
        ("2026-09-22T10:00:00+02:00 # draft", "2026-09-22T08:00:00Z"),
        ('"2024-03-03T23:30:00-03:00 local evening"', "2024-03-04T02:30:00Z"),
        ("updated 2026-09-22T10:00:00+02:00", "2026-09-22T08:00:00Z"),
        # No offset: the instant cannot be placed in UTC, so only the day stands.
        ("2026-09-22 10:00", "2026-09-22"),
        ("2024-03-03T23:30:00", "2024-03-03"),
        ("2026-09-22", "2026-09-22"),
    ])
    def test_a_frontmatter_timestamp_keeps_its_instant_only_when_it_names_its_offset(
        self, written, expected,
    ):
        assert _front_date(f"date: {written}") == expected

    def test_a_timestamp_outside_the_representable_years_keeps_only_its_day(self):
        assert _front_date("date: '0001-01-01T00:00:00+01:00'") == "0001-01-01"


class TestGitTier:
    def test_git_date_via_monkeypatched_subprocess(self, monkeypatch):
        calls = []
        inner = _fake_git("\x012026-04-15T13:22:01+00:00\ndocs/x.md\n")

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return inner(cmd, **kwargs)

        monkeypatch.setattr(
            cd,
            "no_window_kwargs",
            lambda: {"creationflags": 77},
            raising=False,
        )
        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        out = _date(
            "docs/x.md", "no fm, no marker", repo_root="/fake/repo",
        )
        # A commit names its full instant; it is kept, in UTC.
        assert out == "2026-04-15T13:22:01Z"
        # The git tier actually ran (both probe + batched walk).
        assert any("rev-parse" in command for command, _kwargs in calls)
        assert any("log" in command for command, _kwargs in calls)
        assert all(kwargs["creationflags"] == 77 for _command, kwargs in calls)

    def test_non_git_root_returns_none(self, monkeypatch):
        # rev-parse exits non-zero outside a work tree → CalledProcessError.
        def fake_run(cmd, **kwargs):
            raise subprocess.CalledProcessError(128, cmd)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert _date("docs/x.md", "", repo_root="/not/a/repo") is None

    def test_untracked_file_returns_none(self, monkeypatch):
        # Inside a work tree, but the path never appears in history.
        fake_run = _fake_git("\x012026-04-15T13:22:01+00:00\nother.md\n")

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert _date("untracked.md", "", repo_root="/repo") is None

    def test_a_path_absent_from_head_takes_no_date_from_its_history(self, monkeypatch):
        # A deleted path stays in history (its deletion commit names it); a
        # file recreated there is untracked, which status does not list.
        fake_run = _fake_git("\x012026-04-15T13:22:01+00:00\ndocs/x.md\n", tracked=[])

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert _date("docs/x.md", "", repo_root="/repo") is None

    def test_git_binary_missing_returns_none(self, monkeypatch):
        def fake_run(cmd, **kwargs):
            raise FileNotFoundError("git not found")

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        # Must not raise — fail-soft into None.
        assert _date("docs/x.md", "", repo_root="/repo") is None

    def test_git_timeout_returns_none(self, monkeypatch):
        def fake_run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, cd._GIT_TIMEOUT_SECONDS)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert _date("docs/x.md", "", repo_root="/repo") is None

    def test_unexpected_exception_returns_none(self, monkeypatch):
        # Any unforeseen error must also fail-soft — ingest cannot be broken.
        def fake_run(cmd, **kwargs):
            raise RuntimeError("unexpected")

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert _date("docs/x.md", "", repo_root="/repo") is None

    def test_none_inputs_skip_git(self, monkeypatch):
        # No source_path or no repo_root → never shell out.
        def boom(cmd, **kwargs):  # pragma: no cover - must not be called
            raise AssertionError("git should not run without path + repo_root")

        monkeypatch.setattr(cd.subprocess, "run", boom)
        assert _date(None, "", repo_root="/repo") is None
        assert _date("docs/x.md", "", repo_root=None) is None


class TestPrecedenceOrder:
    def test_full_precedence_chain(self, monkeypatch):
        # git tier would return a date, but body marker outranks it; and
        # frontmatter outranks body. Assert each rung wins over the one below.
        fake_run = _fake_git("\x012000-01-01T00:00:00+00:00\ndocs/x.md\n")
        monkeypatch.setattr(cd.subprocess, "run", fake_run)

        body = "Updated: 2010-10-10"
        # git only:
        assert _date(
            "docs/x.md", "plain", repo_root="/repo",
        ) == "2000-01-01T00:00:00Z"
        # body beats git:
        assert _date(
            "docs/x.md", body, repo_root="/repo",
        ) == "2010-10-10"
        # frontmatter beats body (and git):
        assert _front_date("date: 2020-02-02", body, repo_root="/repo") == "2020-02-02"
        # the file name beats git, and the body beats the file name:
        assert _date("docs/2015-05-05-x.md", "plain", repo_root="/repo") == "2015-05-05"
        assert _date("docs/2015-05-05-x.md", body, repo_root="/repo") == "2010-10-10"


class TestBasis:
    def test_each_tier_names_where_its_date_came_from(self, monkeypatch):
        monkeypatch.setattr(cd.subprocess, "run", _fake_git("\x012000-01-01T00:00:00+00:00\ndocs/x.md\n"))
        assert cd.resolve_corpus_date("docs/x.md", _front("date: 2020-02-02"), reads_front_matter=True,
                                      repo_root="/repo") == ("2020-02-02", cd.DATED_IN_DOCUMENT)
        assert cd.resolve_corpus_date("docs/2015-05-05-x.md", "plain", repo_root="/repo") == (
            "2015-05-05", cd.DATED_IN_DOCUMENT)
        assert cd.resolve_corpus_date("docs/x.md", "Updated: 2010-10-10", repo_root="/repo") == (
            "2010-10-10", cd.DATED_IN_DOCUMENT)
        assert cd.resolve_corpus_date("docs/x.md", "plain", repo_root="/repo") == (
            "2000-01-01T00:00:00Z", cd.LAST_COMMITTED)
        assert cd.resolve_corpus_date("docs/x.md", "plain", repo_root=None) == (None, None)

    def test_the_design_docs_date_header_dates_the_document(self):
        head = "# Plan\n\n> **Status:** Active plan\n> **Date:** 2026-10-06\n> **Owner:** Maintainers\n"
        assert cd.resolve_corpus_date("docs/plan.md", head, repo_root=None) == (
            "2026-10-06", cd.DATED_IN_DOCUMENT)

    def test_a_file_with_an_uncommitted_change_takes_no_commit_date(self, monkeypatch):
        def fake_run(cmd, **kwargs):
            if "status" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=b" M docs/x.md\x00", stderr="")
            return _fake_git("\x012000-01-01T00:00:00+00:00\ndocs/x.md\ndocs/y.md\n")(cmd, **kwargs)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert cd.resolve_corpus_date("docs/x.md", "plain", repo_root="/repo") == (None, None)
        assert _date("docs/y.md", "plain", repo_root="/repo") == "2000-01-01T00:00:00Z"

    def test_a_rename_withholds_the_date_of_both_paths_in_either_status_column(self, monkeypatch):
        # Porcelain -z writes a rename's source as the next field, whether the
        # index (X) or, for an intent-to-add file, the working tree (Y) holds it.
        paths = ["new.md", "old.md", "moved.md", "R.md", "docs/x.md", "docs/y.md"]
        clean = _fake_git("\x012000-01-01T00:00:00+00:00\n" + "\n".join(paths) + "\n")

        def fake_run(cmd, **kwargs):
            if "status" in cmd:
                stdout = "R  new.md\x00old.md\x00 R moved.md\x00R.md\x00 M docs/x.md\x00"
                return subprocess.CompletedProcess(cmd, 0, stdout=stdout.encode(), stderr="")
            return clean(cmd, **kwargs)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        with closing(cd.GitState()) as state:
            assert {path: _date(path, "", repo_root="/repo", git_state=state) for path in paths} == {
                **dict.fromkeys(paths[:-1]), "docs/y.md": "2000-01-01T00:00:00Z"}

    def test_an_unreadable_working_tree_never_vouches_for_a_commit_date(self, monkeypatch):
        def fake_run(cmd, **kwargs):
            if "status" in cmd:
                raise subprocess.CalledProcessError(128, cmd)
            return _fake_git("\x012000-01-01T00:00:00+00:00\ndocs/x.md\n")(cmd, **kwargs)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert _date("docs/x.md", "plain", repo_root="/repo") is None

    def test_one_ingest_reads_each_repository_status_once(self, monkeypatch):
        statuses = []

        def fake_run(cmd, **kwargs):
            if "status" in cmd:
                statuses.append(kwargs.get("cwd"))
                return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr="")
            return _fake_git("\x012000-01-01T00:00:00+00:00\ndocs/x.md\ndocs/y.md\n")(cmd, **kwargs)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        with closing(cd.GitState()) as state:
            for path in ("docs/x.md", "docs/y.md"):
                cd.resolve_corpus_date(path, "plain", repo_root="/repo", git_state=state)
            assert len(statuses) == 1

    def test_a_nested_repository_dates_its_own_files(self, tmp_path, monkeypatch):
        nested = tmp_path / "docs" / "design"
        (nested / ".git").mkdir(parents=True)
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs.get("cwd")))
            walk = "\x012026-10-06T09:00:00+00:00\nplan.md\n" if kwargs.get("cwd") == str(nested) else ""
            return _fake_git(walk)(cmd, **kwargs)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert cd.resolve_corpus_date("docs/design/plan.md", "plain", repo_root=tmp_path) == (
            "2026-10-06T09:00:00Z", cd.LAST_COMMITTED)
        assert all(cwd == str(nested) for _cmd, cwd in calls)


def test_date_maps_are_bounded_across_heads_but_owned_by_each_ingest(monkeypatch, tmp_path):
    current = ['head-0']
    walks = []

    def run(cmd, **kwargs):
        head = current[0]
        day = int(head.split('-')[1]) + 1
        if 'log' in cmd and '--name-only' in cmd:
            walks.append(head)
        result = _fake_git(f'\x012026-10-{day:02d}T00:00:00+00:00\na.md\nb.md\n')(cmd, **kwargs)
        if 'rev-parse' in cmd:
            result.stdout = result.stdout.replace('abc123', head)
        return result

    monkeypatch.setattr(cd.subprocess, 'run', run)
    with closing(cd.GitState()) as older:
        assert cd.resolve_corpus_date('a.md', '', repo_root=tmp_path, git_state=older)[0] == '2026-10-01T00:00:00Z'
        for i in range(1, 20):
            current[0] = f'head-{i}'
            with closing(cd.GitState()) as state:
                expected = f'2026-10-{i + 1:02d}T00:00:00Z'
                for path in ('a.md', 'b.md'):
                    assert cd.resolve_corpus_date(path, '', repo_root=tmp_path, git_state=state)[0] == expected
                assert len(cd._REPO_DATES_CACHE) == 1
        assert cd.resolve_corpus_date('b.md', '', repo_root=tmp_path, git_state=older)[0] == '2026-10-01T00:00:00Z'
        # A new ingest at the same HEAD shares the retained map without another walk.
        assert cd.resolve_corpus_date('a.md', '', repo_root=tmp_path)[0] == expected
        assert walks == [f'head-{i}' for i in range(20)]


_real_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@_real_git
def test_first_dirty_edit_after_a_commit_and_warm_repeat_take_fewer_than_five_git_launches(tmp_path, monkeypatch):
    dirty = tmp_path / 'note.md'
    clean = tmp_path / 'sibling.md'
    _git(tmp_path, 'init', '-q')
    dirty.write_bytes(b'original\n')
    clean.write_bytes(b'sibling\n')
    _git(tmp_path, 'add', '.')
    _git(tmp_path, 'commit', '-qm', 'original', date='2026-10-01T00:00:00Z')
    assert cd.resolve_corpus_date(dirty.name, '', repo_root=tmp_path) == (
        '2026-10-01T00:00:00Z', cd.LAST_COMMITTED)
    clean.write_bytes(b'new sibling revision\n')
    _git(tmp_path, 'commit', '-qam', 'next', date='2026-10-02T00:00:00Z')
    dirty.write_bytes(b'edited since the commit\n')

    launches = []
    popen = subprocess.Popen

    def counted(command, *args, **kwargs):
        process = popen(command, *args, **kwargs)
        if Path(command[0]).stem.lower() == 'git':
            launches.append(command)
        return process

    monkeypatch.setattr(subprocess, 'Popen', counted)
    counts = []
    for _ in range(2):
        launches.clear()
        with closing(cd.GitState(paths=[dirty])) as state:
            assert cd.resolve_corpus_date(dirty.name, '', repo_root=tmp_path, git_state=state) == (None, None)
        counts.append(len(launches))

    # A scoped dirty answer must not hide a clean sibling from a later whole-repository read at the same HEAD.
    with closing(cd.GitState()) as state:
        assert cd.resolve_corpus_date(clean.name, '', repo_root=tmp_path, git_state=state) == (
            '2026-10-02T00:00:00Z', cd.LAST_COMMITTED)
    assert all(0 < count < 5 for count in counts), counts


@_real_git
def test_a_captured_repository_is_no_longer_current_once_head_moves(tmp_path):
    (tmp_path / 'note.md').write_bytes(b'original\n')
    _git(tmp_path, 'init', '-q')
    _git(tmp_path, 'add', '.')
    _git(tmp_path, 'commit', '-qm', 'original', date='2026-10-01T00:00:00Z')
    with closing(cd.GitState()) as state:
        repository = state.repository(tmp_path)
        assert repository is not None and state.unchanged(repository)
        (tmp_path / 'note.md').write_bytes(b'next revision\n')
        _git(tmp_path, 'commit', '-qam', 'next', date='2026-10-02T00:00:00Z')
        # Same top level, new HEAD: what was read at the old HEAD may no longer hold.
        assert not state.unchanged(repository)


@_real_git
def test_linked_worktree_dates_use_its_own_index_and_the_shared_objects(tmp_path):
    primary = tmp_path / 'primary'
    primary.mkdir()
    name = 'café [1].md'
    _git(primary, 'init', '-q')
    (primary / name).write_bytes(b'committed\n')
    _git(primary, 'add', '.')
    _git(primary, 'commit', '-qm', 'document', date='2026-10-01T00:00:00Z')
    linked = tmp_path / 'linked checkout'
    _git(primary, 'worktree', 'add', '-q', '--detach', str(linked))
    assert cd.resolve_corpus_date(name, '', repo_root=linked) == ('2026-10-01T00:00:00Z', cd.LAST_COMMITTED)

    (linked / name).write_bytes(b'staged only in the linked index\n')
    _git(linked, 'add', '.')
    (linked / name).write_bytes(b'committed\n')
    assert cd.resolve_corpus_date(name, '', repo_root=linked) == (None, None)
    assert cd.resolve_corpus_date(name, '', repo_root=primary) == ('2026-10-01T00:00:00Z', cd.LAST_COMMITTED)


@_real_git
def test_cached_commit_date_still_needs_a_head_check_after_status(tmp_path, monkeypatch):
    _git(tmp_path, 'init', '-q')
    (tmp_path / 'note.md').write_bytes(b'original\n')
    _git(tmp_path, 'add', '.')
    _git(tmp_path, 'commit', '-qm', 'original', date='2026-10-01T00:00:00Z')
    assert cd.resolve_corpus_date('note.md', '', repo_root=tmp_path) == (
        '2026-10-01T00:00:00Z', cd.LAST_COMMITTED)

    run = subprocess.run
    status_read = False

    def lose_head(command, **kwargs):
        nonlocal status_read
        if status_read and 'rev-parse' in command:
            raise subprocess.CalledProcessError(128, command)
        result = run(command, **kwargs)
        if 'status' in command:
            status_read = True
        return result

    monkeypatch.setattr(subprocess, 'run', lose_head)
    assert cd.resolve_corpus_date('note.md', '', repo_root=tmp_path) == (None, None)


@_real_git
def test_real_git_preserves_exact_special_filenames(tmp_path):
    names = ['café.md', ' spaces .md']
    if os.name != 'nt':
        names += ['tab\tname.md', '"quoted".md', 'line\nname.md', 'line\rname.md', 'line\r\nname.md', '\nleading.md',
                  '\x01header-looking.md', 'literal\\slash.md']
    _git(tmp_path, 'init', '-q')
    for name in names:
        (tmp_path / name).write_text('undated content\n', encoding='utf-8')
    _git(tmp_path, 'add', '.')
    _git(tmp_path, 'commit', '-q', '-m', 'names', date='2026-10-01T00:00:00+00:00')
    with closing(cd.GitState()) as state:
        assert [_date(name, '', repo_root=tmp_path, git_state=state) for name in names] == [
            '2026-10-01T00:00:00Z',
        ] * len(names)


@pytest.mark.parametrize('failure', ['none', 'status', 'history', 'caller'])
def test_git_inspection_is_shared_for_one_ingest_and_released_on_exit(tmp_path, monkeypatch, failure):
    commands, controls = [], set()
    fake = _fake_git('\x012026-10-01T00:00:00+00:00 a b\n', tracked=['a.md', 'b.md'])

    def run(command, **kwargs):
        commands.append(command)
        for argument in command:
            if argument.startswith('--git-dir='):
                control = Path(argument.partition('=')[2])
                controls.add(control)
                assert control.is_dir()
        if (failure == 'status' and 'status' in command) or (failure == 'history' and 'log' in command):
            raise subprocess.TimeoutExpired(command, 1)
        if 'log' in command and '-1' in command:
            return subprocess.CompletedProcess(command, 0, stdout=b'2026-10-01T00:00:00+00:00\n')
        return fake(command, **kwargs)

    monkeypatch.setattr(cd.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='caller') if failure == 'caller' else nullcontext():
        with closing(cd.GitState()) as state:
            for name in ('a.md', 'b.md'):
                result = _date(name, '', repo_root=tmp_path, git_state=state)
                assert result == (None if failure in ('status', 'history') else '2026-10-01T00:00:00Z')
            assert len(controls) == 1
            assert sum('config' in command for command in commands) == 1
            assert sum('--git-path' in command for command in commands) == 1
            if failure == 'caller':
                raise RuntimeError('caller failed')
    assert all(not path.exists() for path in controls)


@_real_git
def test_merge_history_fallback_treats_the_filename_literally(tmp_path):
    _git(tmp_path, 'init', '-q', '-b', 'main')
    for name in ('note[1].md', 'note1.md'):
        (tmp_path / name).write_text('original\n', encoding='utf-8')
    _git(tmp_path, 'add', '.')
    _git(tmp_path, 'commit', '-q', '-m', 'original', date='2026-10-01T00:00:00+00:00')
    (tmp_path / 'note1.md').write_text('changed\n', encoding='utf-8')
    _git(tmp_path, 'commit', '-q', '-am', 'changed', date='2026-10-02T00:00:00+00:00')
    _git(tmp_path, 'checkout', '-q', '-b', 'side')
    (tmp_path / 'side.md').write_text('side\n', encoding='utf-8')
    _git(tmp_path, 'add', '.')
    _git(tmp_path, 'commit', '-q', '-m', 'side', date='2026-10-03T00:00:00+00:00')
    _git(tmp_path, 'checkout', '-q', 'main')
    _git(tmp_path, 'merge', '-q', '--no-ff', '--no-edit', 'side', date='2026-10-04T00:00:00+00:00')
    with closing(cd.GitState()) as state:
        assert _date('note1.md', '', repo_root=tmp_path, git_state=state) == '2026-10-02T00:00:00Z'
        assert _date('note[1].md', '', repo_root=tmp_path, git_state=state) == '2026-10-01T00:00:00Z'


@_real_git
def test_content_a_merge_resolved_is_dated_at_the_merge(tmp_path):
    """A file's date is the last commit that changed it: a conflict resolution
    dates at its merge, while files the merge carried unchanged keep theirs."""
    _git(tmp_path, "init", "-q", "-b", "main")
    for name, text in (("notes.md", "base\n"), ("stable.md", "stable\n")):
        (tmp_path / name).write_text(text, encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "base", date="2026-10-01T09:00:00+00:00")
    _git(tmp_path, "checkout", "-q", "-b", "side")
    (tmp_path / "notes.md").write_text("side\n", encoding="utf-8")
    (tmp_path / "side.md").write_text("side only\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "side", date="2026-10-02T09:00:00+00:00")
    _git(tmp_path, "checkout", "-q", "main")
    (tmp_path / "notes.md").write_text("main\n", encoding="utf-8")
    _git(tmp_path, "commit", "-q", "-am", "main", date="2026-10-03T09:00:00+00:00")
    with pytest.raises(subprocess.CalledProcessError):
        _git(tmp_path, "merge", "-q", "side", date="2026-10-07T09:00:00+00:00")  # the conflict
    (tmp_path / "notes.md").write_text("resolved\n", encoding="utf-8")
    _git(tmp_path, "add", "notes.md")
    _git(tmp_path, "commit", "-q", "--no-edit", date="2026-10-07T09:00:00+00:00")

    assert _date("notes.md", "", repo_root=tmp_path) == "2026-10-07T09:00:00Z"
    assert _date("stable.md", "", repo_root=tmp_path) == "2026-10-01T09:00:00Z"
    assert _date("side.md", "", repo_root=tmp_path) == "2026-10-02T09:00:00Z"


@_real_git
def test_real_nested_repository_and_uncommitted_edit(tmp_path):
    """End to end against git itself: a nested repository's commit dates its
    file, and an uncommitted edit withdraws that date."""
    git = _git
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("docs/design/\n", encoding="utf-8")
    git(tmp_path, "add", ".gitignore")
    git(tmp_path, "commit", "-q", "-m", "outer", date="2026-01-01T00:00:00+00:00")
    nested = tmp_path / "docs" / "design"
    nested.mkdir(parents=True)
    git(nested, "init", "-q")
    (nested / "plan.md").write_text("# Plan\n\nBody.\n", encoding="utf-8")
    git(nested, "add", "plan.md")
    git(nested, "commit", "-q", "-m", "plan", date="2026-10-06T09:00:00+00:00")
    assert cd.resolve_corpus_date("docs/design/plan.md", "# Plan", repo_root=tmp_path) == (
        "2026-10-06T09:00:00Z", cd.LAST_COMMITTED)
    (nested / "plan.md").write_text("# Plan\n\nAn uncommitted edit.\n", encoding="utf-8")
    assert cd.resolve_corpus_date("docs/design/plan.md", "# Plan", repo_root=tmp_path) == (None, None)
    git(nested, "commit", "-q", "-am", "edit", date="2026-10-07T09:00:00+00:00")
    git(nested, "mv", "plan.md", "renamed.md")
    # A staged rename withholds the date of the path it left behind.
    assert cd.resolve_corpus_date("docs/design/plan.md", "# Plan", repo_root=tmp_path) == (None, None)


@_real_git
def test_real_commit_dates_follow_head_and_the_files_at_it(tmp_path):
    """Each ingest reads HEAD afresh, and a path that left HEAD takes no date
    from its history when an untracked file reappears there."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "notes.md").write_text("first\n", encoding="utf-8")
    _git(tmp_path, "add", "notes.md")
    _git(tmp_path, "commit", "-q", "-m", "first", date="2026-10-01T00:00:00+00:00")
    assert _date("notes.md", "", repo_root=tmp_path) == "2026-10-01T00:00:00Z"
    (tmp_path / "notes.md").write_text("second\n", encoding="utf-8")
    _git(tmp_path, "commit", "-q", "-am", "second", date="2026-10-02T00:00:00+00:00")
    assert _date("notes.md", "", repo_root=tmp_path) == "2026-10-02T00:00:00Z"
    _git(tmp_path, "rm", "-q", "notes.md")
    _git(tmp_path, "commit", "-q", "-m", "removed", date="2026-10-03T00:00:00+00:00")
    (tmp_path / "notes.md").write_text("recreated, never committed\n", encoding="utf-8")
    assert _date("notes.md", "", repo_root=tmp_path) is None


@_real_git
def test_real_workspace_below_the_repository_top_level_dates_its_own_files(tmp_path):
    """Git names paths from the repository's top level, wherever the workspace
    sits inside it."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "README.md").write_text("inner\n", encoding="utf-8")
    _git(tmp_path, "add", "eval/README.md")
    _git(tmp_path, "commit", "-q", "-m", "inner", date="2026-10-01T00:00:00+00:00")
    (tmp_path / "README.md").write_text("outer\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-q", "-m", "outer", date="2026-10-02T00:00:00+00:00")
    assert _date("README.md", "", repo_root=tmp_path / "eval") == "2026-10-01T00:00:00Z"
    (tmp_path / "eval" / "README.md").write_text("inner, edited\n", encoding="utf-8")
    assert _date("README.md", "", repo_root=tmp_path / "eval") is None


@_real_git
@pytest.mark.parametrize('files', [1, 65])
def test_dating_a_few_files_reads_the_working_tree_state_of_those_files_alone(tmp_path, monkeypatch, files):
    """Dating one edited file costs the same however large its repository is; past a few files one read of the
    whole tree costs less than naming each."""
    _git(tmp_path, "init", "-q")
    names = [f"n{number}.md" for number in range(files)]
    for name in [*names, "other.md"]:
        (tmp_path / name).write_text(f"{name}\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "notes", date="2026-10-01T00:00:00+00:00")
    (tmp_path / "other.md").write_text("other, edited\n", encoding="utf-8")
    statuses = []
    run = cd.subprocess.run

    def recorded(cmd, *args, **kwargs):
        if "status" in cmd:
            statuses.append(cmd[cmd.index("status"):])
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(cd.subprocess, "run", recorded)
    with closing(cd.GitState(paths=[tmp_path / name for name in names])) as state:
        dates = {_date(name, "", repo_root=tmp_path, git_state=state) for name in names}
        # A file the state was not made for has no known working-tree state, so it takes no date from git.
        assert _date("other.md", "", repo_root=tmp_path, git_state=state) is None
    assert dates == {"2026-10-01T00:00:00Z"}
    assert len(statuses) == 1 and ("--" in statuses[0]) == (files == 1)


def test_front_matter_dates_the_file_only_by_its_date_fields():
    assert _front_date('type: decision\nreviewed: 2026-01-02') is None
    assert _front_date('type: decision\ndate: "2026-01-02"\nupdated: 2026-01-03T10:00:00Z') == '2026-01-02'


def test_an_empty_front_matter_block_reads_no_date_from_the_body():
    """An empty block closes on the line after it opens: a date line in the body, above a later rule line, is not
    the document's date."""
    assert _date('docs/x.md', '---\n---\n\nShipped notes.\ndate: 2026-01-02\n\n---\n\nTail.\n',
                 reads_front_matter=True, repo_root=None) is None
    assert _date('docs/x.md', '---\ndate: 2026-01-02\n---', reads_front_matter=True, repo_root=None) == '2026-01-02'


def test_a_toml_block_gives_no_date_from_a_date_line_in_its_strings():
    """A TOML block is read as TOML: a date line inside one of its strings is text."""
    assert _front_date('description = """\ndate: 1999-02-03\n"""', delimiter='+++') is None


# Resolve this test file's containing git repo once for the "real repo" check.
_REPO_ROOT = Path(__file__).resolve().parents[2]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
