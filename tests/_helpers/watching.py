"""Drive the real watchdog dispatcher and queue through their OS boundary."""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from watchdog.events import FileSystemEvent
from watchdog.observers.polling import PollingObserver

from daecore.observability import query_log

# A quiet window for tests whose events must overflow a one-slot queue: every
# event arrives before the first is due, even on a loaded machine.
OVERFLOW_QUIET_MS = 1000


def wait_for(predicate, *, timeout: float = 20.0):
    # Watcher workers are threads a loaded machine can take seconds to schedule;
    # waiting longer costs nothing once the expected state arrives.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        threading.Event().wait(0.01)
    raise AssertionError('watcher did not reach the expected state')


@contextmanager
def unreadable_workspace_list():
    """Damage the workspace list for the block, so a file change cannot be matched to its workspace."""
    from daecore.workspace.registry import (
        RegistryError,
        load_registry,
        registry_copy_path,
        registry_path,
    )
    from tests._helpers.workspace_registry import damage_beyond_repair

    saved = {path: path.read_bytes() for path in (registry_copy_path(), registry_path())}
    damage_beyond_repair()
    try:
        with pytest.raises(RegistryError):
            load_registry()
        yield
    finally:
        for path, payload in saved.items():
            path.write_bytes(payload)


def record_native_closes(monkeypatch):
    """Observe actual Windows handle closes across supported watchdog backends."""
    from watchdog.observers import winapi

    closed, lock = [], threading.Lock()
    close = winapi.CloseHandle

    def recorded(handle):
        with lock:
            closed.append(handle)
            # A duplicate must fail the oracle without closing a reused handle.
            return close(handle) if closed.count(handle) == 1 else True

    monkeypatch.setattr(winapi, 'CloseHandle', recorded)
    return closed


def register_watch_root(root, *, name='ws-watched', declarations=1):
    """Register the folder a daemon watcher should own, with its actual source settings."""
    from daecore.workspace.registry import WorkspaceEntry
    from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
    from tests._helpers.workspace_registry import register_workspace

    register_workspace(WorkspaceEntry(name, name, str(root)))
    stanza = ''.join(docs_source_stanza(name, name=f'docs_{i}', path=f'docs/{i}') + '\n'
                     for i in range(declarations))
    sync_authority_with_registry({name: stanza})


@dataclass
class CorpusHarness:
    serving: object
    root: Path
    observers: list[PollingObserver]
    index_path: Path = field(init=False)

    def __post_init__(self):
        self.index_path = self.serving.config().index_path

    def emit(self, *events: FileSystemEvent, observer=None) -> None:
        if observer is None:
            observer = next(item for item in self.observers
                            if item.is_alive() and any(Path(emitter.watch.path) == self.root for emitter in item.emitters))
        for event in events:
            matches = [emitter.watch for emitter in observer.emitters
                       if Path(event.src_path).is_relative_to(emitter.watch.path)]
            assert matches
            observer.event_queue.put((event, max(matches, key=lambda watch: len(Path(watch.path).parts))))
        # Watchdog accounts for a queued event after its actual handler returns.
        wait_for(lambda: observer.event_queue.unfinished_tasks == 0)

    def restart(self) -> None:
        from daecore.server.lifecycle import close_serving, get_context

        close_serving()
        self.serving = get_context()
        self.serving.watchers.start_corpus()
        assert self.observers[-1].is_alive()

    def file(self, key):
        """The last committed state visible to a reader while the watcher may be writing."""
        from contextlib import closing

        from daecore.storage.index import connections, file_ledger

        with closing(connections.open_db_readonly(self.index_path, allow_wal=True)) as conn:
            return file_ledger.read_file(conn, 'ws-test', key)

    def receipts(self, kind: str | None = None) -> list[dict]:
        path = query_log.reindex_log_path()
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        from daecore.observability.semconv import validate_event_record

        for row in rows:
            assert not validate_event_record('reindex_events', row, file=path.name), row
        return rows if kind is None else [row for row in rows if row['kind'] == kind]


def apply_file_turn(cfg, path):
    """Deliver a single edit and complete any survey the serving dispatcher requested."""
    from daecore.retrieval.embedders import embed_passages
    from daecore.server.lifecycle import ServingContext
    from tests._helpers.chunk_geometry import FakeEmbedder

    with ServingContext(cfg) as serving:
        def embed(chunks):
            return embed_passages(chunks, FakeEmbedder())

        action = serving.file_turns.observe(cfg, path.relative_to(cfg.repo_root).as_posix(), embed=embed)
        if action in {'survey', 'policy', 'confirm'}:
            serving.file_turns.check_workspace(cfg, trigger='sync')
            serving.file_turns.drain_ready(cfg, embed=embed)
        return action
