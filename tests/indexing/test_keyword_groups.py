"""A build splits its files' texts into words in groups, and one that stops and continues loses none of them."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest

from daecore.retrieval.build.candidate import CandidateCompatibility
from daecore.storage.index import connections, lexical
from tests._helpers.earlier_words import held_and_wanted_words
from tests.indexing.test_ledger_candidate import (
    _assess_current,
    _forced_fresh,
    _note,
    _stopped,
    _Workspaces,
)

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _waiting(path: Path) -> int:
    """How many texts of an index still wait for their words."""
    with closing(connections.open_db(path)) as conn:
        return conn.execute('SELECT count(*) FROM lexical_pending').fetchone()[0]


@pytest.mark.parametrize('start', ['copy', 'fresh'])
def test_a_stopped_build_continues_with_the_texts_still_waiting_for_their_words(tmp_path, monkeypatch, start):
    names = ('a.md', 'b.md', 'c.md')
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in names}})
    for name in names:
        workspaces.write('ws-a', name, f'# Edited\n\nThe zebra{name[0]} crossed the bridge.\n'.encode())
    if start == 'fresh':
        _forced_fresh(workspaces)

    stopped = _stopped(workspaces, monkeypatch, 'ws-a', at='after a file')
    held, wanted = held_and_wanted_words(stopped)
    assert _waiting(stopped) > 0 and 'zebraa' in wanted and 'zebraa' not in held
    assert _assess_current(workspaces, 'ws-a') is CandidateCompatibility.EXACT

    resumed, _result = workspaces.resume('ws-a')
    clean, _result = workspaces.candidate('ws-a')
    held, wanted = held_and_wanted_words(resumed)
    assert _waiting(resumed) == 0 and held == wanted == held_and_wanted_words(clean)[0]
    assert {'zebraa', 'zebrab', 'zebrac'} <= held.keys()


def test_a_build_splits_its_texts_in_groups_and_others_can_save_meanwhile(tmp_path, monkeypatch):
    names = [f'{number:02}.md' for number in range(10)]
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in names}})
    for name in names:
        workspaces.write('ws-a', name, _note(name) + b'edited')
    groups, prepare_commit = [], lexical.prepare_commit

    def counted(conn):
        if waiting := conn.execute('SELECT count(*) FROM lexical_pending').fetchone()[0]:
            groups.append(waiting)
            # As a memory saved now would: it waits, then fails, while a build holds the storage both share.
            served.payloads.prepare_texts([f'A memory saved during group {len(groups)}.'])
        prepare_commit(conn)

    monkeypatch.setattr(lexical, 'BATCH_ROWS', 6)
    monkeypatch.setattr(lexical, 'prepare_commit', counted)
    with closing(connections.open_db(workspaces.served_path())) as served:
        candidate, _result = workspaces.candidate('ws-a')

    held, wanted = held_and_wanted_words(candidate)
    assert held == wanted and _waiting(candidate) == 0
    # An edited file is one text less and one more. The fourth file finds the texts of three waiting and joins them.
    assert groups == [8, 8, 4]
