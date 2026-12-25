"""Manual refresh takes the generation lease between automatic file commits."""
from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack, closing, contextmanager, nullcontext

import pytest

from daecore.retrieval import embedders
from daecore.retrieval.build import state
from daecore.retrieval.build.candidate_start import CandidateRequest
from daecore.retrieval.build.ledger_candidate import build_ledger_candidate
from daecore.retrieval.build.vectors import BuildCancelled
from daecore.retrieval.build.workspaces import Approval
from daecore.storage.index import connections, file_ledger
from daecore.storage.index.generations import build_priority, candidates, lease
from tests.indexing.test_ledger_candidate import _NOW, _Embedder, _note, _reads, _texts, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


@contextmanager
def _foreign_request():
    # The pytest worker's parent is a live process distinct from this builder.
    fence = build_priority.build_priority_path()
    fence.write_text(json.dumps({'schema': 1, 'pid': os.getppid(), 'reason': 'manual refresh', 'created_at': 0}))
    try:
        assert build_priority.manual_build_priority_requested_by_other()
        yield
    finally:
        fence.unlink()


def test_private_build_checkpoints_share_the_same_priority_probe(tmp_path, monkeypatch):
    from daecore.retrieval.build import cancellation

    workspaces = _Workspaces(tmp_path, {'ws-a': {'seed.md': _note('seed')}})
    for name in ('a', 'b', 'c'):
        workspaces.write('ws-a', f'{name}.md', _note(name))
    probes = []
    monkeypatch.setattr(cancellation, "monotonic", lambda: 100.)

    def probe():
        probes.append(True)
        return False

    monkeypatch.setattr(build_priority, 'manual_build_priority_requested_by_other', probe)
    request = CandidateRequest((workspaces.workspace('ws-a'),), workspaces.served_path())
    build_ledger_candidate(workspaces.config, request, candidate_path=tmp_path / 'candidate.db',
                           embed=workspaces.embed, embedder=_Embedder(), now=_NOW, yield_to_manual_priority=True)
    assert probes == [True]


def _yielded(tmp_path, *, ending='ordinary'):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'seed.md': _note('seed')}})
    for name in (('early',) if ending == 'later round' else ('a', 'b')):
        workspaces.write('ws-a', f'{name}.md', _note(name))
    ws = workspaces.workspace('ws-a')
    config = workspaces.config
    served = workspaces.served_path()
    from daecore.retrieval.build import cancellation

    with lease.generation_lease(config.index_path), ExitStack() as priority:
        clock = [100.]
        patch = priority.enter_context(pytest.MonkeyPatch.context())
        patch.setattr(cancellation, 'monotonic', lambda: clock[0])
        target = candidates.begin_generation(config.index_path)
        approvals = {'ws-a': Approval.listed(ws.policy, ws.survey())} if ending == 'approved' else {}
        args = dict(request=CandidateRequest((ws,), served, approvals=approvals), candidate_path=target, now=_NOW,
                    embedder=_Embedder())

        def embed(chunks):
            # Priority arrives inside a file. Its passages and ledger row must finish together.
            if chunks[0]['source_path'] == 'docs/early.md':
                for name in ('a', 'b'):
                    workspaces.write('ws-a', f'{name}.md', _note(name))
            elif chunks[0]['source_path'] == 'docs/a.md':
                clock[0] += 1  # The next boundary is due to poll the priority fence.
                priority.enter_context(_foreign_request())
            return workspaces.embed(chunks)

        with pytest.raises(BuildCancelled, match='manual priority'):
            build_ledger_candidate(config, **args, embed=embed, yield_to_manual_priority=True)
    assert workspaces.served_path() == served
    with closing(connections.open_db(served)) as conn:
        assert set(file_ledger.read_files(conn, 'ws-a')) == {'docs/seed.md'}
    with closing(connections.open_db(target)) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
        assert (rows['docs/a.md'].verdict, rows['docs/a.md'].pending) == ('indexed', None)
        assert (rows['docs/b.md'].verdict, rows['docs/b.md'].pending) == (None, 'read')
        assert state.read_finalized_build_receipt(conn) is None
        build_id = state.read_build_manifest(conn).build_id
    return workspaces, args, build_id


@pytest.mark.parametrize(('ending', 'priority', 'options'), [
    pytest.param('ordinary', nullcontext, {'yield_to_manual_priority': True}, id='automatic retry'),
    pytest.param('later round', _foreign_request, {}, id='operator after a later round'),
    pytest.param('approved', build_priority.manual_build_priority, {}, id='operator with its own signal'),
])
def test_a_compatible_ledger_build_keeps_the_files_committed_before_yielding(tmp_path, monkeypatch, ending,
                                                                            priority, options):
    workspaces, args, build_id = _yielded(tmp_path, ending=ending)
    committed = _texts(args['candidate_path'], 'docs/a.md')
    assert len(committed) == 1 and 'The a note records a decision' in committed[0]
    reads = _reads(monkeypatch)
    # The automatic worker retries once the signal clears. An operator who acquired the lease can finish
    # with its own signal up, and even a foreign signal only interrupts builds that opted in.
    with priority(), lease.generation_lease(workspaces.config.index_path):
        result = build_ledger_candidate(workspaces.config, **args, adopted=True, embed=workspaces.embed, **options)
    assert result['build_id'] == build_id
    assert 'a.md' not in reads and 'early.md' not in reads and reads.count('b.md') == 1
    assert _texts(args['candidate_path'], 'docs/a.md') == committed
    with closing(connections.open_db(args['candidate_path'])) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
        expected = {'docs/a.md', 'docs/b.md', 'docs/seed.md'}
        if ending == 'later round':
            expected.add('docs/early.md')
        assert set(rows) == expected
        assert all(row.verdict == 'indexed' and row.pending is None for row in rows.values())
    assert workspaces.served_path() == args['request'].serving_path


def test_refresh_after_a_ledger_build_yields_preserves_it_until_full_refresh(tmp_path, monkeypatch, capsys):
    from daecore.cli.entry import main
    from daecore.inference import accelerator

    workspaces, args, build_id = _yielded(tmp_path)
    model = _Embedder()
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kwargs: model)
    cpu = accelerator.AcceleratorStatus(('CPUExecutionProvider',), False, None, sys.platform)
    monkeypatch.setattr(accelerator, 'detect_accelerator_status', lambda: cpu)
    monkeypatch.chdir(workspaces.roots['ws-a'])
    monkeypatch.setattr(sys, 'argv', ['daecore', 'refresh'])
    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        main()
    assert refused.value.code == 1
    assert 'daecore refresh --all' in capsys.readouterr().err
    assert workspaces.served_path() == args['request'].serving_path
    with closing(connections.open_db(args['candidate_path'])) as conn:
        assert state.read_build_manifest(conn).build_id == build_id

    monkeypatch.setattr(sys, 'argv', ['daecore', 'refresh', '--all'])
    with pytest.raises(SystemExit) as completed:
        main()
    assert completed.value.code == 0
    assert 'Indexed 3 passages' in capsys.readouterr().out
    assert workspaces.served_path() == args['candidate_path']
    # The full refresh continues the committed file. Only the outstanding file needs embedding.
    assert len(model.texts) == 1
    assert 'The b note records a decision' in model.texts[0]


def test_served_turns_leave_the_lease_free_while_a_manual_refresh_is_waiting(tmp_path):
    from daecore.server.lifecycle import ServingContext
    from tests.indexing.test_file_turns import _backlog
    from tests.indexing.test_sweep import _embed

    workspace, (first, second) = _backlog(tmp_path, 2)
    waiting = workspace.row(second)
    with ServingContext(workspace.config) as serving:
        with ExitStack() as priority:
            def request(key, action):
                assert (key, action) == (first, 'indexed')
                priority.enter_context(_foreign_request())

            assert serving.file_turns.drain(workspace.config, embed=_embed, now=_NOW, on_turn=request) == {'indexed': 1}
            assert serving.file_turns.foreground(workspace.config, second, embed=_embed, now=_NOW) is None
            assert workspace.row(second) == waiting
        assert serving.file_turns.foreground(workspace.config, second, embed=_embed, now=_NOW) == 'indexed'
