"""An edit to a discovered file that an ignore line now names is decided without opening the file."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from watchdog.events import FileModifiedEvent

from tests._helpers.opens import counted_opens
from tests._helpers.watching import wait_for

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')

_NOTE = '# {title}\n\nThis note records a decision and the reason for it, written for a person to read.\n'


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(768, dtype=np.float32) for _ in texts]

    def close(self):
        """No native model allocation to release."""


# The new line names the file itself, or the folder that holds it.
@pytest.mark.parametrize('line', ['notes/guide.md', 'notes/'], ids=['file', 'folder'])
def test_an_edit_to_a_discovered_file_an_ignore_line_now_names_never_opens_it(monkeypatch, line):
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.config import LiveReindexConfig, load_config
    from daecore.daemon import sync_policy
    from daecore.retrieval import embedders, rebuild
    from daecore.server.lifecycle import close_serving, get_context
    from daecore.workspace.registry import load_registry
    from tests._helpers.watching import CorpusHarness
    from tests._server_test_helpers import configured_server

    configured_server(
        'schema_version = 2\n'
        '[[workspace."ws-test".sources]]\n'
        'name = "docs"\npath = "docs"\nfiles = ["*"]\n'
        '[workspace."ws-test".discovery]\nenabled = true\n',
        live_reindex=LiveReindexConfig(quiet_window_ms=50, max_wait_ms=50),
    )
    root = Path(load_registry().get('ws-test').root_path)
    # A repository, so its `.gitignore` applies.
    (root / '.git').mkdir()
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (root / 'docs').mkdir()
    (root / 'docs' / 'declared.md').write_text(_NOTE.format(title='declared'), encoding='utf-8')
    guide = root / 'notes' / 'guide.md'
    guide.parent.mkdir()
    guide.write_text(_NOTE.format(title='guide'), encoding='utf-8')
    with mock.patch.dict(os.environ), mock.patch.object(embedders, 'make_embedder',
                                                         mock.Mock(return_value=_FakeEmbedder())):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        rebuild.build_global_index(load_config(repo_root=root), load_registry())

    models, observers = [], []
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_kwargs: models.append('embedder') or _FakeEmbedder())

    def observer():
        instance = PollingObserver(timeout=60)
        observers.append(instance)
        return instance

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    def stored():
        from contextlib import closing

        from daecore.storage.index import connections, file_ledger

        with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
            row = file_ledger.read_file(conn, 'ws-test', 'notes/guide.md')
            passages = conn.execute("SELECT COUNT(*) FROM chunks WHERE workspace_id='ws-test' "
                                    "AND source_path='notes/guide.md'").fetchone()[0]
            return row, passages

    serving = get_context()
    try:
        serving.watchers.start_corpus()
        harness = CorpusHarness(serving, root, observers)
        (root / '.gitignore').write_text(f'{line}\n', encoding='utf-8')
        guide.write_text(_NOTE.format(title='edited guide'), encoding='utf-8')
        assert stored()[1] == 1
        with counted_opens(guide) as opens:
            harness.emit(FileModifiedEvent(str(guide)))

            def settled():
                queue = serving.watchers.snapshot()['corpus']
                return (queue['queue_depth'], queue['inflight'], queue['dirty_scopes']) == (0, 0, 0) and [
                    row for row in harness.receipts() if row.get('source_path') == 'notes/guide.md']

            rows = wait_for(settled, timeout=20)
        # The stale passage is withdrawn, and nothing read, decoded or embedded the file.
        assert [row['kind'] for row in rows] == ['file_turn']
        assert opens[guide] == 0 and models == []
        # The withdrawal is published: sync then finds the workspace current, so it never refreshes it.
        assert stored() == (None, 0)
    finally:
        close_serving()
