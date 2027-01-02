"""Real encrypted withdrawal and configuration-journal recovery boundaries."""
from contextlib import closing
from pathlib import Path

import pytest

from daecore.config import load_authority_document
from daecore.memory.index_projection import project_record
from daecore.retrieval.workspace_withdrawal import finish_removal, plan_removal
from daecore.security.key_material import bootstrap_master
from daecore.storage.index import chunk_projection, connections, file_ledger, index_copy, metadata
from daecore.storage.index.payloads import verify_payloads
from daecore.workspace import config_transaction
from daecore.workspace.availability import RemovalDeferred, request_removal
from daecore.workspace.registry import Registry, WorkspaceEntry, load_registry
from tests._authority_fixtures import write_authority
from tests._helpers.chunks import projected_chunk, write_source_document
from tests._helpers.records import make_record
from tests._helpers.workspace_registry import save_registry

pytestmark = pytest.mark.usefixtures('absorb_authority')


@pytest.fixture
def installation(tmp_path, monkeypatch):
    target_home = tmp_path / 'home'
    target_home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(target_home))
    bootstrap_master(home=target_home)
    first_root, second_root = tmp_path / 'first', tmp_path / 'second'
    first_root.mkdir()
    second_root.mkdir()
    (first_root / 'source.md').write_text('original document')
    first = WorkspaceEntry('ws-abcdefgh', 'first', str(first_root))
    second = WorkspaceEntry('ws-ijklmnop', 'second', str(second_root))
    save_registry(Registry(workspaces=(first, second)))
    write_authority(target_home, workspace_ids=(first.workspace_id, second.workspace_id),
                    top_level='# preserve this operator comment')
    base = target_home / 'index.db'
    memory = make_record('a retained memory', workspace_id=first.workspace_id)
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        for entry in (first, second):
            chunk = projected_chunk(
                'shared exact passage', workspace_id=entry.workspace_id,
            )
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=1)
            write_source_document(conn, workspace_id=entry.workspace_id,
                                  source_path=chunk['source_path'], text=chunk['content'])
            file_ledger.write_files(conn, [file_ledger.LedgerFile(entry.workspace_id, chunk['source_path'],
                                                                  'discovered')])
            file_ledger.write_workspace(conn, file_ledger.LedgerWorkspace(entry.workspace_id, None, '[]', True))
        project_record(conn, memory, [0., 1., 0.])
        conn.commit()
    return first, second, base, memory


def test_unregister_preserves_memory_other_workspace_shared_payload_and_source(installation):
    from daecore.retrieval.name_scan import scan_workspace

    first, second, base, memory = installation
    (Path(second.root_path) / 'code.py').write_text('other_workspace_name', encoding='utf-8')
    with closing(connections.open_db(base)) as conn:
        for entry in (first, second):
            assert scan_workspace(conn, root=Path(entry.root_path), workspace_id=entry.workspace_id,
                                  policy_hash='policy', boot_id='test').complete
    before = base.parent / 'retained.db'
    index_copy.copy_index(base, before)
    pending = request_removal(first)
    assert [entry.workspace_id for entry in load_registry().serving_workspaces()] == [second.workspace_id]
    result = finish_removal(pending)
    assert result['removed_chunks'] == 1
    assert load_registry().get(first.workspace_id) is None
    assert set(load_authority_document().stanzas) == {second.workspace_id}
    assert '# preserve this operator comment' in (base.parent / 'daecore.toml').read_text()
    assert (base.parent.parent / 'first' / 'source.md').read_text() == 'original document'
    with closing(connections.open_db(base)) as conn:
        rows = conn.execute('SELECT workspace_id,memory_id FROM chunks').fetchall()
        assert sorted(tuple(row) for row in rows) == sorted([
            (first.workspace_id, memory.id), (second.workspace_id, None),
        ])
        verify_payloads(conn)
        assert conn.execute('SELECT count(*) FROM search_atoms').fetchone()[0] == 2
        assert [row[0] for row in conn.execute('SELECT workspace_id FROM documents')] == [second.workspace_id]
        assert [row[0] for row in conn.execute('SELECT workspace_id FROM name_scans')] == [second.workspace_id]
        assert [tuple(row) for row in conn.execute('SELECT workspace_id,path FROM name_files')] == [(second.workspace_id, 'code.py')]
        assert [row[0] for row in conn.execute('SELECT workspace_id FROM ledger_files')] == [second.workspace_id]
        assert [row[0] for row in conn.execute('SELECT workspace_id FROM ledger_workspaces')] == [second.workspace_id]
    with closing(connections.open_db_readonly(before, allow_wal=True)) as conn:
        assert conn.execute('SELECT count(*) FROM chunks').fetchone()[0] == 3
        assert conn.execute('SELECT count(*) FROM documents').fetchone()[0] == 2
        verify_payloads(conn)


def test_removal_journals_every_passage_it_withdraws(installation):
    from daecore.memory.projection_outbox import IndexQueryWithdrawalJournal

    first, _second, base, _memory = installation
    with closing(connections.open_db(base)) as conn:
        for number in range(6):
            chunk = projected_chunk(f'withdrawn passage number {number}', workspace_id=first.workspace_id)
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0., 0., 1.], now_epoch=1)
        conn.commit()
        stored = [str(row[0]) for row in conn.execute(
            'SELECT id FROM chunks WHERE workspace_id = ? AND memory_id IS NULL ORDER BY rowid', (first.workspace_id,))]
    # The rows are stored in an order their ids do not share, so the removal must put them in order itself.
    assert stored != sorted(stored)

    assert finish_removal(request_removal(first))['removed_chunks'] == len(stored)
    pending = IndexQueryWithdrawalJournal(base).pending()
    assert {result_id for item in pending for result_id in item.result_ids} == set(stored)


@pytest.mark.parametrize('pending_other_policy', [False, True])
def test_withdrawal_never_attests_an_unapplied_policy(installation, pending_other_policy):
    from daecore.config import load_config

    first, _second, base, _memory = installation
    applied_hash = load_config().registry_signature
    with closing(connections.open_db(base)) as conn:
        metadata.set_meta(conn, 'config_hash', applied_hash)
        conn.commit()
    if pending_other_policy:
        path = base.parent / 'daecore.toml'
        with path.open('a', encoding='utf-8') as output:
            output.write('\n[workspace."ws-ijklmnop".ignore]\npatterns = ["drafts/**"]\n')
        assert load_config().registry_signature != applied_hash
    finish_removal(first)
    with closing(connections.open_db_readonly(base, allow_wal=True)) as conn:
        actual = metadata.get_meta(conn, 'config_hash')
    if pending_other_policy:
        assert actual == applied_hash
        assert actual != load_config().registry_signature
    else:
        assert actual == load_config().registry_signature


def test_withdrawal_marks_the_index_as_rewritten(installation):
    """Readers compare these stamps to notice that the served index changed under them."""
    first, _second, base, _memory = installation

    def stamps():
        with closing(connections.open_db_readonly(base, allow_wal=True)) as conn:
            return metadata.get_meta(conn, 'rebuild_nonce'), metadata.get_meta(conn, 'indexed_at_micro')

    before = stamps()
    finish_removal(first)
    nonce, indexed_at_micro = stamps()

    assert nonce != before[0]
    assert indexed_at_micro != before[1]


def test_read_only_preflight_excludes_missing_roots_without_changing_registry(installation):
    from pathlib import Path

    from daecore.workspace.availability import prepare_refresh
    from daecore.workspace.registry import registry_path

    first, second, _base, _memory = installation
    (Path(first.root_path) / 'source.md').unlink()
    Path(first.root_path).rmdir()
    before = registry_path().read_bytes()
    registry, unavailable = prepare_refresh(load_registry(), persist=False)
    assert first.workspace_id in unavailable and second.workspace_id not in unavailable
    assert registry == load_registry()
    assert registry_path().read_bytes() == before


@pytest.mark.parametrize('cancel_pending', [False, True])
def test_removal_finishes_after_a_crash_between_authority_and_registry(installation, monkeypatch, cancel_pending):
    first, second, base, _memory = installation
    from daecore.workspace import registry as registry_module

    pending = request_removal(first)
    actual_save = registry_module.save_registry_unlocked

    def interrupted(registry):
        if registry.get(first.workspace_id) is None:
            raise OSError('crashed before registry publication')
        return actual_save(registry)

    monkeypatch.setattr(registry_module, 'save_registry_unlocked', interrupted)
    with pytest.raises(OSError, match='crashed'):
        finish_removal(pending)
    assert load_registry().get(first.workspace_id).availability == 'removing'
    assert config_transaction.config_transaction_path().exists()
    monkeypatch.setattr(registry_module, 'save_registry_unlocked', actual_save)
    if cancel_pending:
        from daecore.workspace.availability import cancel_removal

        with pytest.raises(RemovalDeferred, match='workspace changed'):
            cancel_removal(pending)
    else:
        assert config_transaction.recover_config_transaction().status == 'completed'
    assert [entry.workspace_id for entry in load_registry().workspaces] == [second.workspace_id]
    assert set(load_authority_document().stanzas) == {second.workspace_id}
    with closing(connections.open_db(base)) as conn:
        assert conn.execute('SELECT count(*) FROM chunks WHERE memory_id IS NULL').fetchone()[0] == 1


def test_automatic_removal_cannot_publish_without_a_new_absence_check(installation):
    from dataclasses import replace

    from daecore.workspace.registry_changes import replace_workspace_if_current

    first, _second, base, _memory = installation
    missing = replace(first, availability='missing', missing_since=1)
    assert replace_workspace_if_current(first, missing)
    pending = request_removal(missing, automatic=True)
    with pytest.raises(RemovalDeferred, match='fresh confirmed absence'):
        finish_removal(pending, confirm_absence=lambda _entry: False)
    assert load_registry().get(first.workspace_id) is not None
    with closing(connections.open_db(base)) as conn:
        assert conn.execute('SELECT count(*) FROM chunks').fetchone()[0] == 3


def test_explicit_removal_takes_over_an_automatic_pending_intent(installation):
    from dataclasses import replace

    from daecore.workspace.registry_changes import replace_workspace_if_current

    first, _second, _base, _memory = installation
    missing = replace(first, availability='missing', missing_since=1)
    assert replace_workspace_if_current(first, missing)
    automatic = request_removal(missing, automatic=True)
    assert finish_removal(automatic, approve=lambda _count: True)['removed_chunks'] == 1


def test_declined_removal_leaves_registration_and_corpus_intact(installation):
    first, _second, base, _memory = installation
    from daecore.storage.index.generations.lease import generation_lease

    def decline(count):
        assert count == 1
        # Interactive review must not hold the lease that healthy refreshes use.
        with generation_lease(base):
            pass
        return False

    assert finish_removal(first, approve=decline)['cancelled']
    assert load_registry().get(first.workspace_id) == first
    with closing(connections.open_db(base)) as conn:
        assert conn.execute('SELECT count(*) FROM chunks').fetchone()[0] == 3


@pytest.mark.parametrize(('change', 'passages'), [('new passage', 2), ('new file', 1), ('edited file', 1)])
def test_approved_removal_refuses_an_index_that_changed(installation, change, passages):
    first, _second, base, _memory = installation
    pending = request_removal(first)
    plan = plan_removal(pending)
    path, = plan.inventory.documents
    assert plan.inventory.chunk_count == 1
    with closing(connections.open_db(base)) as conn:
        if change == 'new passage':
            chunk = projected_chunk('newly indexed passage', workspace_id=first.workspace_id)
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=2)
        else:
            write_source_document(conn, workspace_id=first.workspace_id, text='new indexed file',
                                  source_path=path if change == 'edited file' else 'new.md')
        conn.commit()
    with pytest.raises(ValueError, match='indexed files changed after removal approval'):
        finish_removal(pending, plan=plan)
    assert load_registry().get(first.workspace_id) is not None
    with closing(connections.open_db_readonly(base, allow_wal=True)) as conn:
        assert conn.execute('SELECT count(*) FROM chunks WHERE workspace_id=? AND memory_id IS NULL',
                            (first.workspace_id,)).fetchone()[0] == passages


def test_approved_removal_refuses_a_cancelled_intent(installation):
    from daecore.workspace.availability import cancel_removal

    first, _second, _base, _memory = installation
    pending = request_removal(first)
    plan = plan_removal(pending)
    assert cancel_removal(pending)
    with pytest.raises(RemovalDeferred, match='configuration changed after removal approval'):
        finish_removal(pending, plan=plan)
    assert load_registry().get(first.workspace_id) is not None


def test_a_removal_preview_opens_no_row_of_a_file_or_passage(installation, monkeypatch):
    """With a million passages the preview once needed more time than its limit, so no removal could start."""
    from daecore.retrieval import workspace_withdrawal

    first, _second, base, _memory = installation
    reads, opened = [], connections.open_db_readonly

    def traced(*args, **options):
        conn = opened(*args, **options)
        conn.set_trace_callback(reads.append)
        return conn

    monkeypatch.setattr(workspace_withdrawal.connections, 'open_db_readonly', traced)
    inventory = plan_removal(first).inventory
    assert (inventory.chunk_count, len(inventory.documents)) == (1, 1)
    with closing(opened(base, allow_wal=True)) as conn:
        steps = [row[3] for sql in reads if ' FROM chunks ' in sql or ' FROM documents ' in sql
                 for row in conn.execute('EXPLAIN QUERY PLAN ' + sql)]
    assert len(steps) == 2 and all('COVERING INDEX' in step for step in steps), steps


def _installed(folder) -> dict:
    return {path.relative_to(folder): path.read_bytes() for path in folder.rglob('*')
            if path.is_file() and not path.name.endswith('-shm')}


@pytest.mark.parametrize('pending,cancel', [(False, False), (True, False), (True, True)])
def test_removal_preview_is_read_only_and_reports_pending_state(installation, monkeypatch, capsys, pending, cancel):
    import json
    from types import SimpleNamespace

    from daecore.cli.commands.remove import cmd_remove
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    first, _second, base, _memory = installation
    if pending:
        first = request_removal(first)
    before = _installed(base.parent)
    with operation_scope('daecore.cli.unregister.preview', initiator=Initiator.CLI, trace_routine_lifecycle=False):
        assert cmd_remove(SimpleNamespace(workspace=first.workspace_id, dry_run=True, yes=False, json=True, cancel=cancel)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['ok'] and payload['action'] == 'preview' and payload['pending'] is pending
    if cancel:
        assert payload['cancellation_applied'] is False
    else:
        assert payload['document_count'] == 1 and payload['chunk_count'] == 1 and len(payload['documents']) == 1
    assert load_registry().get(first.workspace_id) == first
    after = _installed(base.parent)
    # SQLite's live read-only WAL mode may create empty coordination sidecars.
    # It may not change existing bytes or create any other installation artifact.
    created = {path: data for path, data in after.items() if path not in before}
    allowed = {path.with_name(path.name + '-wal') for path in before if path.suffix in {'.db', '.enc'}}
    assert set(created) <= allowed and all(data == b'' for data in created.values())
    assert after == {**before, **created}


def test_removal_preview_keeps_its_impact_on_a_strict_ascii_stream(installation, monkeypatch):
    import io
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from daecore.cli.commands.remove import cmd_remove
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    first, _second, _base, _memory = installation
    output = io.BytesIO()
    stream = io.TextIOWrapper(output, encoding='ascii', errors='strict')
    # The preview renders inside the removal's flow on stdout.
    monkeypatch.setattr(sys, 'stdout', stream)
    with operation_scope('daecore.cli.unregister.preview', initiator=Initiator.CLI, trace_routine_lifecycle=False):
        assert cmd_remove(SimpleNamespace(workspace=first.workspace_id, dry_run=True, yes=False, json=False)) == 0
    stream.flush()
    text = output.getvalue().decode('ascii')
    for expected in (first.display_name, str(Path(first.root_path)), '1 file - 1 passage from Daecore',
                     'saved memories, and the original files on disk'):
        assert expected in text


def test_pending_removal_can_be_cancelled_without_serving_stale_corpus(installation):
    from daecore.workspace.availability import cancel_removal

    first, _second, _base, _memory = installation
    pending = request_removal(first)
    assert cancel_removal(pending)
    current = load_registry().get(first.workspace_id)
    assert current.availability == 'catchup' and current.missing_since == 0
    with pytest.raises(RemovalDeferred, match='workspace changed'):
        finish_removal(pending)


def test_scoped_preflight_keeps_concurrent_observations_on_other_roots(installation, monkeypatch):
    from daecore.workspace import probes
    from daecore.workspace.availability import prepare_refresh, record_observation
    from daecore.workspace.filesystem import RootObservation

    first, second, _base, _memory = installation
    before = load_registry()
    actual_probe = probes.probe_workspaces

    def probe_then_other_outage(entries):
        samples = actual_probe(entries)
        record_observation(second, RootObservation('inaccessible', second.root_path), now=100)
        return samples

    monkeypatch.setattr(probes, 'probe_workspaces', probe_then_other_outage)
    registry, excluded = prepare_refresh(before, {first.workspace_id})
    assert not excluded
    assert registry.get(first.workspace_id).availability == 'available'
    assert registry.get(second.workspace_id).availability == 'inaccessible'


def test_preflight_race_defers_only_the_affected_workspace(installation, monkeypatch):
    from daecore.workspace import probes
    from daecore.workspace.availability import prepare_refresh, record_observation
    from daecore.workspace.filesystem import RootObservation

    first, second, _base, _memory = installation
    before = load_registry()
    actual_probe = probes.probe_workspaces

    def probe_then_outage(entries):
        samples = actual_probe(entries)
        record_observation(first, RootObservation('inaccessible', first.root_path), now=100)
        return samples

    monkeypatch.setattr(probes, 'probe_workspaces', probe_then_outage)
    registry, excluded = prepare_refresh(before)
    assert set(excluded) == {first.workspace_id}
    assert registry.get(first.workspace_id).availability == 'inaccessible'
    assert registry.get(second.workspace_id).availability == 'available'


@pytest.mark.parametrize('as_json', [False, True])
def test_declined_cli_removal_uses_the_skip_convention(installation, monkeypatch, capsys, as_json):
    import json
    from types import SimpleNamespace

    from daecore import term
    from daecore.cli.commands.remove import cmd_remove

    first, _second, _base, _memory = installation
    before = load_registry()
    monkeypatch.setattr(term, 'confirm', lambda *_args, **_kwargs: False)
    assert cmd_remove(SimpleNamespace(workspace=first.workspace_id, yes=False, json=as_json)) == 1
    captured = capsys.readouterr()
    if as_json:
        payload = json.loads(captured.out)
        assert payload['cancelled'] and not payload['pending'] and not payload['ok']
    else:
        # A declined approval cancels, as add and setup do, and says what stayed unchanged.
        assert '‒ Cancelled' in captured.out and 'Nothing was removed' in captured.out
        assert 'did not finish' not in captured.out
    assert load_registry() == before


def test_public_unregister_command_needs_no_index_or_models(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys

    target_home = tmp_path / 'home'
    target_home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(target_home))
    root = tmp_path / 'source'
    root.mkdir()
    source = root / 'untouched.md'
    source.write_text('keep this source file')
    entry = WorkspaceEntry('ws-abcdefgh', 'source', str(root))
    save_registry(Registry(workspaces=(entry,)))
    write_authority(target_home, workspace_ids=(entry.workspace_id,))
    completed = subprocess.run(
        [sys.executable, '-m', 'daecore.cli', 'remove', entry.workspace_id, '--yes', '--json'],
        capture_output=True, text=True, timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result['ok'] and result['memories_retained'] and result['removed_chunks'] == 0
    assert 'schema_version' not in result and result['command'] == 'remove'
    assert not load_registry().workspaces
    assert not load_authority_document().stanzas
    assert source.read_text() == 'keep this source file'


@pytest.mark.parametrize('how', ['--yes', 'no terminal'])
def test_cli_removal_reviews_as_rows_then_ends_with_one_verdict(installation, monkeypatch, capsys, how):
    import sys
    from types import SimpleNamespace

    from daecore.cli.commands.remove import cmd_remove
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    first, _second, _base, _memory = installation
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: False))
    with operation_scope('daecore.cli.unregister', initiator=Initiator.CLI, trace_routine_lifecycle=False):
        rc = cmd_remove(SimpleNamespace(workspace=first.workspace_id, dry_run=False, yes=how == '--yes',
                                        json=False, cancel=False))
    rows = [' '.join(line.split()) for line in capsys.readouterr().out.splitlines()]
    # What goes and what stays, as aligned rows, then one blank line before the approval.
    assert 'Removes 1 file · 1 passage from Daecore' in rows and 'Keeps saved memories, and the original files on disk' in rows
    marked = [row for row in rows if row.startswith(('✓', '✗', '▲', '‒', '·'))]
    if how == '--yes':
        assert rc == 0 and marked == ['· Approve removal — approved by --yes', marked[-1]], rows
        assert marked[-1].startswith(f'✓ {first.display_name} removed') and rows[rows.index(marked[0]) - 1] == ''
    else:
        # No terminal to ask on: the reason shows once, on its own row, and nothing was removed.
        assert rc == 1 and marked[0].startswith('✗ Not approved — ') and len(marked) == 2, rows
        assert marked[1].startswith('✗ Removal did not finish') and 'Nothing was removed' in rows
        assert load_registry().get(first.workspace_id) == first


@pytest.mark.parametrize('mode', ['cancel', 'preview'])
def test_a_failed_cancellation_or_preview_never_advises_running_the_removal(installation, monkeypatch, capsys, mode):
    from types import SimpleNamespace

    from daecore.cli.commands.remove import cmd_remove
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    first, _second, _base, _memory = installation
    pending = request_removal(first)
    monkeypatch.setenv('NO_COLOR', '1')

    def fails(*_args, **_kwargs):
        raise RuntimeError('the registry is locked')

    monkeypatch.setattr('daecore.workspace.availability.cancel_removal', fails)
    monkeypatch.setattr('daecore.retrieval.workspace_withdrawal.plan_removal', fails)
    scope = 'daecore.cli.unregister' if mode == 'cancel' else 'daecore.cli.unregister.preview'
    with operation_scope(scope, initiator=Initiator.CLI, trace_routine_lifecycle=False):
        cmd_remove(SimpleNamespace(workspace=pending.workspace_id, dry_run=mode == 'preview', yes=False, json=False,
                                   cancel=mode == 'cancel'))
    out = capsys.readouterr().out
    assert ('Cancellation did not finish' if mode == 'cancel' else 'Preview did not finish') in out, out
    assert 'Removal did not finish' not in out and 'finishes it' not in out, out
