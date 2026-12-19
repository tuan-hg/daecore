"""A service with two registered workspaces whose walks, index builds and ledger requests are the test's to answer."""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._helpers.watching import CorpusHarness

DISCOVERING = '[workspace."{scope}".discovery]\nenabled = true\n'


@dataclass
class TwoWorkspaces:
    """``ws-a`` and ``ws-b``. ``ends`` says how each one's walk ends, ``recorded`` what the ledger answers a request."""
    serving: object
    folders: dict[str, Path]
    observers: list
    ends: dict = field(default_factory=dict)
    recorded: str = 'owed'
    automatic: bool = True
    walked: list[str] = field(default_factory=list)
    builds: list[dict] = field(default_factory=list)
    requested: list[tuple[str, str]] = field(default_factory=list)

    @property
    def watchers(self):
        return self.serving.watchers

    @property
    def watched(self) -> int:
        return self.watchers.snapshot()['corpus']['watch_count']

    def emit(self, *events) -> None:
        """Deliver events of the folders as the system does."""
        CorpusHarness(self.serving, self.folders['ws-a'], self.observers).emit(*events, observer=self.observers[-1])


def change_entry(scope: str, **changes) -> None:
    from daecore.workspace.registry import load_registry
    from tests._helpers.workspace_registry import save_registry

    registry = load_registry()
    save_registry(replace(registry, workspaces=tuple(
        replace(entry, **changes) if entry.workspace_id == scope else entry for entry in registry.workspaces)))


def receipts(*, about: str) -> list[dict]:
    """The log lines about one workspace, without their time and process."""
    from daecore.observability.query_log import reindex_log_path

    path = reindex_log_path()
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    return [{key: value for key, value in row.items() if key not in {'ts', 'pid', 'scope'}}
            for row in rows if row.get('scope') == about]


@contextmanager
def two_workspace_service(tmp_path: Path, monkeypatch, *, stanza: str = DISCOVERING):
    """Nothing is watched until the test starts it, and no walk or build runs."""
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.daemon import sync_policy
    from daecore.retrieval import rebuild
    from daecore.retrieval.file_turns import FileTurnDispatcher, Walked, WalkResult
    from daecore.server.lifecycle import ServingContext
    from daecore.workspace.registry import WorkspaceEntry
    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.serving_index import config_for_index
    from tests._helpers.workspace_registry import register_workspace

    folders, observers = {f'ws-{name}': tmp_path / name for name in ('a', 'b')}, []
    for scope, folder in folders.items():
        folder.mkdir()
        register_workspace(WorkspaceEntry(scope, folder.name, str(folder)))
    sync_authority_with_registry({scope: stanza.format(scope=scope) for scope in folders})

    def observer():
        observers.append(PollingObserver(timeout=60))
        return observers[-1]

    def walk(_turns, config, *, trigger, **_options):
        if trigger == 'policy':
            service.walked.append(config.workspace_id)
        return WalkResult(service.ends.get(config.workspace_id, Walked.COMPLETE))

    def request(_turns, config, reason, **_options):
        service.requested.append((config.workspace_id, reason))
        return service.recorded

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=service.automatic))
    monkeypatch.setattr(FileTurnDispatcher, 'check_workspace', walk)
    monkeypatch.setattr(FileTurnDispatcher, 'request', request)
    monkeypatch.setattr(rebuild, 'rebuild_index', lambda *_a, **_kw: pytest.fail('only a returning workspace is built'))
    with ServingContext(replace(config_for_index(tmp_path / 'index.db'), is_global=True)) as serving:
        service = TwoWorkspaces(serving, folders, observers)
        yield service
