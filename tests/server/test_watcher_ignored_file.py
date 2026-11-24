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


def test_an_edit_to_a_discovered_file_an_ignore_line_now_names_never_opens_it(monkeypatch):
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.config import LiveReindexConfig, load_config
    from daecore.daemon import sync_policy
    from daecore.retrieval import embedders, freshness, workspace_resolution
    from daecore.retrieval.build import global_build
    from daecore.server.lifecycle import close_serving, get_context
    from daecore.workspace.registry import load_registry
    from tests._helpers.watching import CorpusHarness
    from tests._server_test_helpers import configured_server
    from tests.admission._support import _inject_stub_prototypes, _MarkerEmbedder

    configured_server(
        'schema_version = 2\n'
        '[[workspace."ws-test".sources]]\n'
        'name = "docs"\npath = "docs"\nfiles = ["*"]\n'
        '[workspace."ws-test".discovery]\ncascade = true\n',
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
    # The admission gate's model stage and its reference documents answer at once.
    _inject_stub_prototypes(monkeypatch)
    teacher = _MarkerEmbedder({'JUNKMARK': [0., 1.]}, [1., 0.])
    models = []

    def admission_embedder(**_kwargs):
        models.append('admission')
        return SimpleNamespace(embed=lambda texts, **_options: teacher(texts), close=lambda: None)

    monkeypatch.setattr(embedders, 'make_admission_embedder', admission_embedder)
    with mock.patch.dict(os.environ), mock.patch.object(embedders, 'make_embedder',
                                                         mock.Mock(return_value=_FakeEmbedder())):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        global_build.build_global_index(load_config(repo_root=root), load_registry())

    observers = []

    def observer():
        instance = PollingObserver(timeout=60)
        observers.append(instance)
        return instance

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    def changed_for_sync():
        config = load_config(repo_root=root)
        served = workspace_resolution.resolve_workspace_config(
            load_registry().get('ws-test'), embedder_model=config.embedder_model,
            manifest_index_path=config.index_path, persistent_admission_cache=False,
        )
        return freshness.files_changed_since_indexed(served).paths

    serving = get_context()
    try:
        serving.watchers.start_corpus()
        harness = CorpusHarness(serving, root, observers)
        (root / '.gitignore').write_text('notes/guide.md\n', encoding='utf-8')
        guide.write_text(_NOTE.format(title='edited guide'), encoding='utf-8')
        # Sync now finds the workspace behind on this file.
        assert changed_for_sync() == (guide.resolve(),)
        models.clear()
        with counted_opens(guide) as opens:
            harness.emit(FileModifiedEvent(str(guide)))

            def settled():
                queue = serving.watchers.snapshot()['corpus']
                return (queue['queue_depth'], queue['inflight'], queue['dirty_scopes']) == (0, 0, 0) and [
                    row for row in harness.receipts() if row.get('source_path') == 'notes/guide.md']

            rows = wait_for(settled, timeout=20)
        # The stale passage is withdrawn, and nothing read, decoded or embedded the file.
        assert [(row['kind'], row['inserted'], row['deleted']) for row in rows] == [('no_chunks', 0, 1)]
        assert opens[guide] == 0 and models == []
        # The withdrawal is published: sync then finds the workspace current, so it never refreshes it.
        assert changed_for_sync() == ()
    finally:
        close_serving()
