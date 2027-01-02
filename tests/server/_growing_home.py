"""A served home whose files and memories can be multiplied, for tests of what an operation costs at size."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from types import SimpleNamespace

from daecore.config import load_authority, load_config, resolve_workspace_policy
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.retrieval.embedders import embed_passages
from daecore.retrieval.name_history import reconcile_name_history
from daecore.retrieval.name_scan import scan_workspace
from daecore.retrieval.rebuild import rebuild_index
from daecore.server.lifecycle import get_context
from daecore.server.memory_projection import MemoryProjection
from daecore.storage.index import connections
from daecore.workspace.registry import load_registry
from tests._helpers.records import commit_test_records, make_record
from tests._helpers.replies import shown_packet
from tests._server_test_helpers import configured_server

WORKSPACE, SHOWN_AS = 'ws-test', 'test'
_SETTINGS = (f'schema_version = 2\n[workspace."{WORKSPACE}".discovery]\nenabled = true\n'
             f'[[workspace."{WORKSPACE}".sources]]\nname = "records"\npath = "filler"\nfiles = ["*.json"]\n')
_NOTE = '# {title}\n\nThis note records what was decided about {title} and why, for a person to read.\n'


def _vector(text: str) -> list[float]:
    """Close together for the texts about the guide, and a direction of its own for any other."""
    import numpy as np

    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'little')
    return (np.random.default_rng(seed).standard_normal(768) + 9 * ('guide' in text)).astype('float32').tolist()


MODEL = SimpleNamespace(embed=lambda texts, **_options: [_vector(text) for text in texts], close=lambda: None,
                        execution_identity=('stand-in', 0))


def _serve_stand_in(monkeypatch) -> None:
    from daecore.inference.model import registry
    from daecore.server import model_residency

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    # A load in the background would count with whichever operation runs beside it.
    monkeypatch.setenv('DAECORE_SEARCH_PRELOAD', '0')
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_args, **_options: None)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_options: MODEL)


class GrowingHome:
    """One workspace and its memory store, served in this process with a stand-in for the search model."""

    def __init__(self, monkeypatch) -> None:
        _serve_stand_in(monkeypatch)
        server, _ = configured_server(_SETTINGS)
        self.tools = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}
        self.called: set[str] = set()
        self.root = Path(load_registry().get(WORKSPACE).root_path)
        self.config = replace(load_config(), workspace_id=WORKSPACE, repo_root=self.root)
        self.numbers = count(1)
        self._size = 0
        self._serving = get_context()
        self._store = self._serving.memory_store()
        projection = MemoryProjection(
            config=self._serving.config, model=lambda: MODEL, store=lambda: self._store,
            handoff=SimpleNamespace(take=lambda *_args, **_options: None, discard_record=lambda _id: None))
        self._worker = OutboxDrainer(self._store.database, project=projection.project, remove=projection.remove,
                                     project_links=projection.links, publish_file=projection.publish_file)

    def grow(self, size: int) -> None:
        """Bring the home to ``size`` unrelated files and memories and serve them from a fresh build.

        The keyword index merges its parts every few commits. After a fresh build the same operations meet the same
        merges at every size."""
        added = range(self._size, size)
        for number in added:
            self.write(f'filler/file-{number}.md', f'filler {number}')
        now = datetime.now(UTC)
        commit_test_records(self._store.database, [
            make_record(f'Unrelated memory {number}.', created_at=now) for number in added])
        rebuild_index(self.config, load_registry(), cold=True)
        while queued := self._store.database.pending_projection():
            for item in queued:
                self._store.database.complete_projection(item.seq)  # The build took these memories from the store.
        self._serving.warm()
        self._check_file_names()
        self._size = size

    def _check_file_names(self) -> None:
        """List the files and look for those that memories name, as the hourly check does."""
        capture = self._store.capture_name_targets()
        policy = resolve_workspace_policy(load_authority('ordinary'), WORKSPACE)
        with closing(connections.open_db(self.config.index_path)) as conn:
            scan = scan_workspace(conn, root=self.root, workspace_id=WORKSPACE, policy_hash=policy.policy_hash, boot_id='test')
        assert reconcile_name_history(self._store, self._serving.config(), [scan], registry=load_registry(), boot_id='test',
                                      capture=capture).published

    def write(self, path: str, title: str) -> str:
        target = self.root / path
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps({'about': title}) if target.suffix == '.json' else _NOTE.format(title=title),
                          encoding='utf-8')
        return path

    def update(self, path: str) -> None:
        """Bring one changed, new or deleted file into the index, as the watcher does."""
        action = self._serving.file_turns.observe(self.config, path, embed=lambda chunks: embed_passages(chunks, MODEL))
        assert action in {'indexed', 'withdrawn'}, action

    def call(self, tool: str, **arguments) -> dict:
        self.called.add(tool)
        packet = shown_packet(self.tools[tool](**arguments))
        assert packet['ok'], f"{tool} {arguments}: {packet['code']}, {packet['error']}"
        return packet

    def change(self, tool: str, **arguments) -> dict:
        """Call a tool that writes memory, and publish what it wrote to search."""
        packet = self.call(tool, model=None, **arguments)
        assert self._worker.drain_once()
        return packet
