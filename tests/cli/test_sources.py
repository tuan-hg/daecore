"""The public sources path over real registry and encrypted file ledger."""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace

import pytest

from daecore.cli.entry import main
from daecore.status.sources import SourceSelectionError, build_sources_snapshot
from daecore.storage.index import chunk_projection, connections, file_ledger
from daecore.storage.index.file_ledger import LedgerFile, LedgerWorkspace
from daecore.workspace.registry import WorkspaceEntry, register_workspace


def _indexed(path):
    return LedgerFile('ws-alpha', path, 'declared', 'docs', stored_lane='declared', stored_source_name='docs',
                      stored_fingerprint='b' * 64, stored_reader='markdown', passage_count=1, verdict='indexed',
                      reason='parsed', verdict_reader='markdown', verdict_fingerprint='b' * 64)


@pytest.fixture
def source_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    root = tmp_path / 'workspace'
    (root / 'docs').mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    register_workspace(WorkspaceEntry(workspace_id='ws-alpha', display_name='Alpha', root_path=str(root)))
    # The workspace discovers its files and ignores one by name.
    (home / 'daecore.toml').write_text(
        'schema_version = 2\n\n[workspace."ws-alpha".ignore]\npatterns = ["private.md"]\n', encoding='utf-8')
    # The default source view reads persisted availability; it must never
    # walk or probe these source directories to invent freshness.
    index = home / 'index.db'
    conn = connections.open_db(index)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        file_ledger.write_workspace(conn, LedgerWorkspace('ws-alpha', 'a' * 64, '[]', True))
        file_ledger.write_files(conn, [_indexed(path) for path in ('README.md', 'docs/README.md')])
        conn.commit()
    finally:
        conn.close()
    return home, root


def test_path_rules_use_cwd_or_explicit_root_without_requiring_file_existence(source_home):
    _, root = source_home
    local = build_sources_snapshot(source_path='README.md', cwd=root / 'docs')
    explicit = build_sources_snapshot(workspace='Alpha', source_path='README.md', cwd=root / 'docs')
    absolute = build_sources_snapshot(workspace='Alpha', source_path=str(root / 'docs/README.md'))
    assert local['scope']['path'] == absolute['scope']['path'] == 'docs/README.md'
    assert explicit['scope']['path'] == 'README.md'
    for result in (local, explicit, absolute):
        assert result['complete']
        decisions = result['sources'][0]['decisions']
        assert {row['source_path'] for row in decisions['entries']} == {result['scope']['path']}
        assert [row['source_name'] for row in decisions['entries']] == ['docs']


@pytest.mark.parametrize('kwargs', [
    {'workspace': 'Alpha', 'source_path': '../escape.md'},
    {'source_path': 'README.md'},
    {'include_all': True},
])
def test_invalid_selection_never_opens_the_index(source_home, tmp_path, kwargs, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('invalid scope reached the encrypted index')

    monkeypatch.setattr(connections, 'open_db_readonly', forbidden)
    with pytest.raises((SourceSelectionError, ValueError)):
        build_sources_snapshot(cwd=tmp_path, **kwargs)


def test_ambiguous_workspace_is_not_chosen_by_name(source_home, tmp_path):
    register_workspace(WorkspaceEntry(workspace_id='ws-other', display_name='Alpha', root_path=str(tmp_path / 'other')))
    with pytest.raises(ValueError, match='matches 2 workspaces'):
        build_sources_snapshot(workspace='Alpha')


def test_workspace_move_between_selection_and_observation_refuses_old_path(source_home, monkeypatch, tmp_path):
    from daecore.sync.snapshot import load_source_snapshot

    def moved():
        register_workspace(WorkspaceEntry(workspace_id='ws-alpha', display_name='Alpha',
                                          root_path=str(tmp_path / 'moved')))
        return load_source_snapshot()

    monkeypatch.setattr('daecore.status.sources.load_source_snapshot', moved)
    with pytest.raises(RuntimeError, match='registration changed'):
        build_sources_snapshot(workspace='Alpha', source_path='README.md')


def test_ignored_files_have_no_stored_decision_and_their_live_eligibility_explains_why(source_home):
    _, root = source_home
    overview = build_sources_snapshot(cwd=root)
    assert overview['scope']['workspace_id'] is None
    assert overview['sources'][0]['decisions']['entries'] == []
    complete = build_sources_snapshot(workspace='Alpha', include_all=True)
    assert not complete['needs_action']
    assert not any(row['needs_attention'] for row in complete['sources'][0]['decisions']['entries'])
    assert {item['source_path'] for item in complete['sources'][0]['decisions']['entries']} == {'README.md', 'docs/README.md'}
    (root / 'private.md').write_text('ignored', encoding='utf-8')
    ignored = build_sources_snapshot(workspace='Alpha', source_path='private.md')['sources'][0]
    assert not ignored['decisions']['entries'] and 'ignore' in ignored['eligibility']['reason']


def test_human_sources_preserves_the_saved_sync_policy(source_home, capsys):
    from daecore.cli.commands.sources import render_sources

    payload = build_sources_snapshot()
    for automatic, expected in ((True, 'on'), (False, 'off'), (None, 'unavailable')):
        payload['policy']['automatic'] = automatic
        render_sources(payload)
        closing = capsys.readouterr().out.strip().splitlines()[-1]
        # The closing line carries the sync setting beside what is connected.
        assert f'automatic sync {expected}' in closing and '1 workspace' in closing


def _row(kind, family, display, **changes):
    return {'kind': kind, 'family': family, 'display_attribution': display, 'source_ref': f'{family}:{display}@1a2b',
            'consent': 'consented' if kind == 'native' else 'not_applicable', 'enabled': 'enabled',
            'availability': 'available', 'lifecycle': 'current', 'paths': [f'C:/data/{display}'],
            'imported_count': None, 'indexed_count': None, 'searchable_files': None, 'repair': None,
            'decisions': None, 'decisions_error': None, **changes}


def test_sources_name_each_source_plainly_and_keep_ids_for_commands(capsys):
    from pathlib import Path

    from daecore.cli.commands.sources import render_sources

    rows = [_row('corpus', 'workspace', 'Atlas', searchable_files=124, indexed_count=986,
                 decisions={'summary': {}, 'entries': [], 'entries_truncated': False}),
            _row('native', 'claude', 'Atlas', imported_count=424),
            _row('native', 'codex', 'Codex', imported_count=309),
            _row('native', 'claude', 'Claude Code', consent='unconsented', enabled='disabled', lifecycle='available',
                 repair='daecore sync connect claude:unregistered@08a8ee61')]
    payload = {'policy': {'automatic': True}, 'sources': rows, 'sections': {}, 'scope': {'workspace_id': None},
               'watcher': None, 'pending_unknown': False, 'complete': True, 'needs_action': False}
    render_sources(payload)
    plain = ' '.join(capsys.readouterr().out.split())
    assert 'Atlas connected · 124 files · 986 chunks' in plain
    assert 'Claude Code · Atlas connected · 424 memories' in plain and 'Codex connected · 309 memories' in plain
    # A folder nobody connected is one quiet line, not a demand for approval.
    assert '1 more Claude Code memory folder found, not connected' in plain
    assert '@' not in plain
    assert 'automatic sync on · 1 workspace · 2 agent memory sources' in plain
    render_sources(payload, verbose=True)
    detailed = ' '.join(capsys.readouterr().out.split())
    assert f"986 chunks · {Path('C:/data/Atlas')}" in detailed and str(Path('C:/data/Codex')) in detailed
    assert 'reference: claude:Atlas@1a2b' in detailed  # what sync disconnect takes
    assert 'connect: daecore sync connect claude:unregistered@08a8ee61' in detailed


def test_sources_say_when_a_missing_folder_leaves(capsys):
    from daecore.cli.commands.sources import render_sources

    gone = [{'path': 'C:/data/memory', 'leaves_at': 1792637520.0}]
    payload = {
        'sources': [_row('native', 'claude', 'One', lifecycle='missing', availability='unavailable',
                         missing_folders=gone),
                    _row('native', 'codex', 'Two', missing_folders=gone)],
        'sections': {}, 'scope': {'workspace_id': None}, 'watcher': {}, 'pending_unknown': False,
        'policy': {'automatic': True}, 'complete': True, 'needs_action': False,
    }

    render_sources(payload)
    brief = capsys.readouterr().out
    render_sources(payload, verbose=True)
    verbose = capsys.readouterr().out

    assert 'folder missing' in brief and '1 folder missing' in brief
    assert 'leaves after' not in brief
    assert verbose.count('its memory leaves after') == 2


def test_scoped_unreadable_registry_is_a_failure_not_bad_user_input(source_home, capsys):
    from argparse import Namespace

    from daecore.cli.commands.sources import cmd_sources
    from daecore.workspace.registry import registry_path

    registry_path().write_text('{broken', encoding='utf-8')
    assert cmd_sources(Namespace(workspace='Alpha', json=True)) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload['ok'] is False
    assert payload.get('code') != 'source_selection'


@pytest.mark.parametrize('section', ['policy', 'consent', 'discovery'])
@pytest.mark.parametrize('payload', [
    b'\xff', b'[' * 12000 + b']' * 12000, b'{"schema_version":true,"automatic":true}',
], ids=['encoding', 'nesting', 'boolean_schema'])
def test_corrupt_source_authorities_keep_independent_evidence_and_recover(source_home, section, payload):
    from daecore.daemon.sync_policy import sync_policy_path
    from daecore.memory.consent import consent_path
    from daecore.sync.discovery import discovery_path

    path = {'policy': sync_policy_path, 'consent': consent_path, 'discovery': discovery_path}[section]()
    path.write_bytes(payload)
    broken = build_sources_snapshot()
    assert broken['complete'] is False and broken['sections'][section]['complete'] is False
    assert broken['sections']['workspaces']['complete']
    assert broken['sources'][0]['decisions']['summary']['walk_complete'] is True
    path.unlink()
    assert build_sources_snapshot()['complete']


def test_invalid_consent_lifecycle_stays_within_the_consent_error_boundary(source_home):
    from daecore.memory.consent import (
        CONSENT_SCHEMA_VERSION,
        NativeConsentError,
        consent_path,
        consent_state,
    )
    from tests._helpers.records import source_id_fixture

    root = str(source_home[1])
    entry = {
        'consent_key': 'imported:codex', 'source_id': source_id_fixture(), 'source_ref': 'codex',
        'kind': 'codex', 'enabled': True, 'lifecycle': [], 'workspace_id': None,
        'source_paths': [root], 'source_segments': {root: ''},
        'consented_at': '2026-10-11T00:00:00Z', 'updated_at': '2026-10-11T00:00:00Z',
    }
    consent_path().write_text(json.dumps({'schema_version': CONSENT_SCHEMA_VERSION, 'sources': [entry]}), encoding='utf-8')
    with pytest.raises(NativeConsentError, match='invalid lifecycle'):
        consent_state()
    result = build_sources_snapshot()
    assert not result['complete'] and result['sections']['workspaces']['complete']


def test_selected_sources_do_not_inherit_another_workspaces_fault(source_home):
    register_workspace(WorkspaceEntry(workspace_id='ws-beta', display_name='Beta',
                               root_path=str(source_home[1].parent / 'other'), availability='missing'))
    healthy = build_sources_snapshot(workspace='Alpha')
    failed = build_sources_snapshot(workspace='Beta')
    assert healthy['complete'] and not healthy['needs_action']
    assert failed['needs_action']
    assert {row['source_id'] for row in healthy['sources']} == {'ws-alpha'}
    assert healthy['watcher_scope'] == 'installation'


def test_explicit_workspace_does_not_resolve_an_irrelevant_cwd(source_home, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('an explicit workspace overview must not resolve cwd')

    monkeypatch.setattr('daecore.filesystem_walk.resolved_logical_path', forbidden)
    assert build_sources_snapshot(workspace='Alpha')['complete']


def test_attention_is_bounded_and_full_listing_keeps_every_decision(source_home):
    home, _ = source_home
    conn = connections.open_db(home / 'index.db')
    try:
        file_ledger.write_files(conn, [LedgerFile('ws-alpha', f'unreadable-{n:02d}.md', 'declared', 'docs',
                                                  attempt_cause='unreadable', attempt_count=1, attempted_at='2026-01-01')
                                       for n in range(55)])
        conn.commit()
    finally:
        conn.close()
    overview = build_sources_snapshot(workspace='Alpha')
    decisions = overview['sources'][0]['decisions']
    assert overview['needs_action'] and decisions['entries_truncated']
    assert len(decisions['entries']) == 50
    all_decisions = build_sources_snapshot(workspace='Alpha', include_all=True)['sources'][0]['decisions']
    assert not all_decisions['entries_truncated'] and len(all_decisions['entries']) == 57


@pytest.mark.parametrize('age_hours', [23, 25])
@pytest.mark.parametrize('state', ['out_of_date', 'not_indexed_yet'])
def test_files_out_of_date_or_not_yet_indexed_warn_only_after_a_day(source_home, age_hours, state, capsys):
    from argparse import Namespace
    from contextlib import closing
    from datetime import UTC, datetime, timedelta

    from daecore import exit_codes
    from daecore.cli.commands.sources import cmd_sources

    now = datetime.now(UTC)
    queued = (now - timedelta(hours=age_hours)).isoformat()
    with closing(connections.open_db(source_home[0] / 'index.db')) as conn:
        # Enough fresh rows sort before this file to fill the default list.
        recent = [replace(_indexed(f'a{n:02}.md'), pending='read', queued_at=now.isoformat()) for n in range(51)]
        if state == 'out_of_date':
            waiting = replace(_indexed('waiting.md'), attempt_cause='input_unreadable', attempt_count=2,
                              attempted_at=now.isoformat())
        else:
            waiting = LedgerFile('ws-alpha', 'waiting.md', 'declared', 'docs')
        file_ledger.write_files(conn, [*recent, replace(waiting, pending='read', queued_at=queued)])
        conn.commit()

    warn = age_hours > 24
    expected = exit_codes.DRIFT if warn else exit_codes.OK
    for mode in ({}, {'all': True}, {'path': 'waiting.md'}):
        assert cmd_sources(Namespace(workspace='Alpha', json=True, **mode)) == expected
        report = json.loads(capsys.readouterr().out)
        assert report['needs_action'] is warn
        entries = report['sources'][0]['decisions']['entries']
        assert entries and any(item['needs_attention'] for item in entries) is warn
    item, = build_sources_snapshot(workspace='Alpha', source_path='waiting.md')['sources'][0]['decisions']['entries']
    assert (item['state'], item['queued_at'], item['since']) == (state, queued, queued)
    assert item['passage_count'] == (1 if state == 'out_of_date' else None)


def test_an_older_indexed_edit_with_no_failed_attempt_lists_without_warning(source_home, capsys):
    from argparse import Namespace
    from contextlib import closing
    from datetime import UTC, datetime, timedelta

    from daecore.cli.commands.sources import cmd_sources

    queued = (datetime.now(UTC) - timedelta(hours=25)).replace(microsecond=0).isoformat()
    with closing(connections.open_db(source_home[0] / 'index.db')) as conn:
        file_ledger.write_files(conn, [replace(_indexed('edit.md'), pending='read', queued_at=queued)])
        conn.commit()
    assert cmd_sources(Namespace(workspace='Alpha', json=True)) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['complete'] and not report['needs_action']
    item, = report['sources'][0]['decisions']['entries']
    assert (item['source_path'], item['state'], item['needs_attention']) == ('edit.md', 'indexed', False)
    assert datetime.fromisoformat(item['since']) == datetime.fromisoformat(queued)


@pytest.mark.parametrize('kind', ['unreadable', 'malformed', 'unsupported', 'file_limit', 'not_local', 'decoder_crash',
                                  'malformed_records', 'empty', 'queued_empty', 'new_refusal'])
def test_file_attention_survives_listing_mode_and_clears_after_repair(source_home, capsys, kind):
    from argparse import Namespace

    from daecore.cli.commands.sources import cmd_sources

    parser = LedgerFile('ws-alpha', 'sample.md', 'declared', 'docs')
    if kind == 'unreadable':
        parser = replace(parser, attempt_cause=kind, attempt_count=1, attempted_at='2026-01-01')
    elif kind == 'malformed_records':
        parser = replace(_indexed('sample.md'), notes='{"malformed_records":1}')
    elif kind == 'queued_empty':
        parser = replace(parser, verdict='left_out', reason='empty', verdict_reader='markdown',
                         pending='read', queued_at='2026-01-01T00:00:00Z')
    else:
        parser = replace(parser, verdict='left_out', reason=kind, verdict_reader='markdown')
    conn = connections.open_db(source_home[0] / 'index.db')
    try:
        file_ledger.write_files(conn, [parser])
        conn.commit()
    finally:
        conn.close()
    expected = 0 if kind in {'empty', 'queued_empty', 'malformed_records', 'new_refusal'} else 3
    for extra in ({}, {'all': True}, {'path': 'sample.md'}):
        assert cmd_sources(Namespace(workspace='Alpha', json=True, **extra)) == expected
        payload = json.loads(capsys.readouterr().out)
        assert payload['complete'] and payload['needs_action'] is (expected == 3)
        entries = payload['sources'][0]['decisions']['entries']
        assert any(item['needs_attention'] for item in entries) is (expected == 3)
        if kind == 'malformed_records':
            assert any(item['source_path'] == 'sample.md' and item['notes'] for item in entries)
        if kind == 'new_refusal':
            assert any((item['state'], item['reason']) == ('left_out', kind) for item in entries)
        assert cmd_sources(Namespace(workspace='Alpha', **extra)) == expected
        output = capsys.readouterr().out
        if expected == 3:
            assert any('sample.md' in line and ('▲' in line or '!' in line) for line in output.splitlines())
        else:
            assert 'needs attention' not in output
    # A scoped healthy file stays healthy even when another file needs action.
    assert cmd_sources(Namespace(workspace='Alpha', path='README.md', json=True)) == 0
    capsys.readouterr()
    conn = connections.open_db(source_home[0] / 'index.db')
    try:
        file_ledger.write_files(conn, [_indexed('sample.md')])
        conn.commit()
    finally:
        conn.close()
    assert cmd_sources(Namespace(workspace='Alpha', all=True, json=True)) == 0
    assert not json.loads(capsys.readouterr().out)['needs_action']


@pytest.mark.parametrize('encoding', ['ascii', 'utf-8'])
def test_sources_decorations_follow_stream_encoding(source_home, monkeypatch, encoding):
    import io

    from daecore.cli.commands.sources import render_sources

    payload = build_sources_snapshot(workspace='Alpha', include_all=True)
    payload['watcher'] = {'corpus': {'state': 'active', 'queue_depth': 2, 'inflight': 1}}
    with io.BytesIO() as buffer, io.TextIOWrapper(buffer, encoding=encoding, errors='strict') as stream:
        with monkeypatch.context() as patch:
            patch.setattr(sys, 'stdout', stream)
            render_sources(payload, verbose=True)
        stream.flush()
        output = buffer.getvalue().decode(encoding)
    assert 'Sources' in output and 'README.md' in output
    assert ('2 queued · 1 in flight' if encoding == 'utf-8' else '2 queued - 1 in flight') in output


@pytest.mark.parametrize('argv', [['sync', 'status'], ['reports', 'sources']])
def test_retired_source_routes_refuse_before_work(monkeypatch, argv):
    monkeypatch.setattr(sys, 'argv', ['daecore', *argv])
    monkeypatch.setattr('daecore.cli.handlers.LazyHandler.__call__',
                        lambda *args: pytest.fail('retired route reached a handler'))
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2


def test_sources_json_shows_its_times_in_local_time(monkeypatch, capsys):
    from argparse import Namespace
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.cli.commands import sources as command
    from daecore.local_zone import tzinfo_zone

    at = '2026-10-22T02:52:00+00:00'
    observed = {
        'complete': True, 'needs_action': False, 'generated_at': at,
        'sources': [{'last_reconciled_at': at, 'missing_folders': [{'leaves_at': 1792637520.0}],
                     'decisions': {'summary': {'last_sweep_at': at}}}],
        'watcher': {'corpus': {'index_rebuild': {'started_at': 1792637520.0}, 'pause': {'latched_at': at},
                               'pauses': [{'latched_at': at}]},
                    'workspace_lifecycle': {'workspaces': [{'missing_since': 1792637520.0,
                                                            'removal_eligible_after': 1792637520.0}]}},
    }
    monkeypatch.setattr(command, 'build_sources_snapshot', lambda **_kwargs: observed)
    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    assert command.cmd_sources(Namespace(json=True)) == 0
    shown = json.loads(capsys.readouterr().out)
    source, corpus = shown['sources'][0], shown['watcher']['corpus']
    assert {shown['generated_at'], source['last_reconciled_at'], source['missing_folders'][0]['leaves_at'],
            source['decisions']['summary']['last_sweep_at'],
            corpus['index_rebuild']['started_at'], corpus['pause']['latched_at'], corpus['pauses'][0]['latched_at'],
            *shown['watcher']['workspace_lifecycle']['workspaces'][0].values()} == {'2026-10-21T21:52:00-05:00'}
    # The observation keeps UTC.
    assert observed['generated_at'] == at


def test_unreadable_consent_keeps_workspace_evidence_and_returns_partial(source_home, monkeypatch, capsys):
    from daecore.memory.consent import consent_path

    home, _ = source_home
    consent_path().write_text('{broken', encoding='utf-8')
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in home.rglob('*') if path.is_file()}
    monkeypatch.setattr(sys, 'argv', ['daecore', 'sources', '--json'])
    with pytest.raises(SystemExit) as outcome:
        main()
    assert outcome.value.code == 4
    result = json.loads(capsys.readouterr().out)
    assert result['ok'] is False and 'schema_version' not in result
    assert result['sections']['consent']['complete'] is False
    assert result['sections']['workspaces']['complete'] is True
    assert result['sources'][0]['decisions']['summary']['walk_complete'] is True
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in home.rglob('*') if path.is_file()}
    # SQLite can materialize coordination sidecars on the first WAL-mode
    # read. No database frames or application-owned state may be written.
    sidecars = {str(home / 'index.db-wal'), str(home / 'index.db-shm')}
    assert set(after) - set(before) <= sidecars
    assert {path: digest for path, digest in after.items() if path not in sidecars} == before
    assert (home / 'index.db-wal').read_bytes() == b''
    consent_path().unlink()
    assert build_sources_snapshot()['complete'] is True


def test_missing_index_preserves_connections_and_unknown_counts(source_home):
    home, _ = source_home
    # Switch to a different, genuinely absent index through the real pointer
    # capture seam; the connection failure remains real.
    from unittest.mock import patch

    with patch('daecore.storage.index.generations.observed_index_base', return_value=home / 'absent.db'):
        result = build_sources_snapshot()
    assert not result['complete']
    assert result['sources'][0]['source_ref']
    assert result['sources'][0]['decisions'] is None
    assert result['sources'][0]['indexed_count'] is None
    assert result['sections']['file_decisions']['error']


def test_a_path_never_recorded_is_explained_and_an_unreadable_ledger_is_not_success(source_home):
    home, _ = source_home
    missing = build_sources_snapshot(workspace='Alpha', source_path='not-recorded.md')
    assert missing['complete']
    row = missing['sources'][0]
    assert row['decisions_error'] is None and row['decisions']['entries'] == []
    assert row['eligibility'] == {'path': 'not-recorded.md', 'lane': None, 'declared_by': None,
                                  'also_declared_by': [], 'reason': 'no such file'}
    conn = connections.open_db(home / 'index.db')
    try:
        conn.execute('DROP TABLE ledger_files')
        conn.commit()
    finally:
        conn.close()

    damaged = build_sources_snapshot(workspace='Alpha', source_path='README.md')
    assert not damaged['complete']
    assert damaged['sources'][0]['decisions_error']
    assert damaged['sources'][0]['eligibility'] is not None


def test_sources_reports_searchable_counts_not_the_last_scan(source_home):
    from contextlib import closing

    from tests._helpers.chunks import projected_chunk

    home, _ = source_home
    with closing(connections.open_db(home / 'index.db')) as conn:
        for number, path in enumerate(('README.md', 'README.md', 'docs/README.md', 'archive/old.md')):
            chunk_projection.insert_chunk(
                conn, chunk=projected_chunk(f'passage {number}', workspace_id='ws-alpha', source_path=path),
                embedding=[1.0, 0.0, 0.0], now_epoch=1,
            )
        conn.commit()
    row = build_sources_snapshot(workspace='Alpha')['sources'][0]
    # What status reports too, not the last scan's tally of 2; a passage in an
    # archive folder is searchable like any other.
    assert (row['indexed_count'], row['searchable_files']) == (4, 3)


def test_searchable_counts_and_read_scope_follow_availability_while_passages_stay(source_home, capsys, request):
    from argparse import Namespace
    from contextlib import closing

    from daecore.cli.commands.sources import cmd_sources
    from daecore.server.scoping import resolve_workspace_selection
    from daecore.status.snapshot import build_status_snapshot
    from daecore.status.watch import observations
    from daecore.workspace.registry import load_registry, save_registry
    from tests._helpers.chunks import projected_chunk

    home, root = source_home
    register_workspace(WorkspaceEntry('ws-beta', 'Beta', str(root.parent / 'other')))
    with closing(connections.open_db(home / 'index.db')) as conn:
        file_ledger.write_workspace(conn, LedgerWorkspace('ws-beta', 'a' * 64, '[]', True))
        for scope in ('ws-alpha', 'ws-beta'):
            chunk_projection.insert_chunk(conn, chunk=projected_chunk(scope, workspace_id=scope, source_path='README.md'),
                                          embedding=[1.0, 0.0, 0.0], now_epoch=1)
        conn.commit()

    watch = observations()
    request.addfinalizer(watch.close)
    assert next(watch).inventory['corpus']['data']['files'] == 2
    for availability in ('missing', 'catchup', 'available'):
        registry = load_registry()
        save_registry(replace(registry, workspaces=tuple(
            replace(entry, availability=availability) if entry.workspace_id == 'ws-alpha' else entry
            for entry in registry.workspaces)))
        cmd_sources(Namespace(workspace='Alpha', json=True))
        row, = json.loads(capsys.readouterr().out)['sources']
        counts = build_status_snapshot(requested_root=root).inventory['corpus']['data']
        serving = resolve_workspace_selection('all').workspace_ids
        visible = availability == 'available'
        assert (row['searchable_files'], row['indexed_count']) == (int(visible), int(visible))
        assert {item['workspace_id'] for item in counts['workspaces']} == set(serving) == (
            {'ws-alpha', 'ws-beta'} if visible else {'ws-beta'})
        assert (counts['chunks'], counts['files']) == (1 + visible, 1 + visible)
        assert next(watch).inventory['corpus']['data'] == counts
        with closing(connections.open_db(home / 'index.db')) as conn:
            assert file_ledger.read_file(conn, 'ws-alpha', 'README.md').verdict == 'indexed'
            assert conn.execute("SELECT count(*) FROM chunks WHERE workspace_id='ws-alpha'").fetchone()[0] == 1


def test_sources_keeps_its_decisions_when_the_searchable_count_fails(source_home, monkeypatch, capsys):
    from argparse import Namespace

    from daecore.cli.commands.sources import cmd_sources

    def unavailable(conn):
        raise TimeoutError('the read deadline passed')

    monkeypatch.setattr('daecore.status.sources.corpus_counts', unavailable)
    row = build_sources_snapshot(workspace='Alpha')['sources'][0]
    assert row['decisions'] is not None and row['decisions_error'] is None
    assert row['searchable_files'] is None
    assert cmd_sources(Namespace(workspace='Alpha')) == 0
    assert 'Alpha' in capsys.readouterr().out


@pytest.mark.parametrize(('owed', 'expected'), [(1, '1 full rescan owed'), (2, '2 full rescans owed')])
def test_owed_rescans_read_in_the_right_number(owed, expected):
    import io

    from daecore.cli.source_output import render_watcher

    stream = io.StringIO()
    render_watcher({'corpus': {'state': 'active', 'dirty_scopes': owed}}, pending_unknown=False, stream=stream)
    assert expected in stream.getvalue()


@pytest.mark.parametrize(('relative', 'lane', 'reason', 'shown'), [
    ('docs/guide.md', 'discovered', None, 'now: taken by discovery'),
    ('docs/private.md', None, 'ignore policy excludes this file',
     'now: left out: ignore policy excludes this file'),
    ('notes.txt', None, "unsupported discovery suffix '.txt'", "now: left out: unsupported discovery suffix '.txt'"),
])
def test_a_path_says_which_lane_takes_it_now(source_home, capsys, relative, lane, reason, shown):
    from daecore.cli.commands.sources import render_sources

    _, root = source_home
    for name in ('docs/guide.md', 'docs/private.md', 'notes.txt'):
        (root / name).write_text('# Note\n\nA decision and its reason.\n', encoding='utf-8')
    payload = build_sources_snapshot(workspace='Alpha', source_path=relative)
    assert payload['complete'] and payload['sections']['eligibility']['complete']
    eligibility = payload['sources'][0]['eligibility']
    assert (eligibility['lane'], eligibility['reason']) == (lane, reason)
    render_sources(payload)
    assert shown in ' '.join(capsys.readouterr().out.split())
