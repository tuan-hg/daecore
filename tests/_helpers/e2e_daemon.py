"""End-to-end daemon harness for the test suite.

Spawns the in-process reconciler loop + Bus drain thread in a tempdir
and exposes the operations e2e tests need to exercise the composed
daemon (reconciler → BreachWatcher → sentinel → recall-gate refusal).

In-process not subprocess: the wiring under test lives above the network
layer, so booting a real socket adds ~1s per test without coverage gain.

Isolation strategy:
  1. The reconciler loop, snapshot writer, and meta-store bootstrap
     receive ``home`` as an explicit parameter — that is the primary
     guarantee no test writes land outside the tempdir.
  2. ``daecore.paths.home`` is also patched as a belt-and-suspenders
     for any code path that lazily resolves the home directory at call
     time (e.g., ``mcp_tool_guard``-decorated tools). The patch covers
     lazy-import resolvers; modules that bind ``home`` at import time
     are unaffected — the explicit parameter handles those.
Caller-visible effect: the harness never writes outside its tempdir,
because the production code paths exercised by the e2e tier all consume
either the parameter or the patched accessor.
"""
from __future__ import annotations

import contextlib
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

from daecore.archon.breach import BreachKind, BreachState, BreachWatcher
from daecore.archon.bus import ArchonBus
from daecore.cli.daemon_commands import (
    RECONCILER_STATE_SNAPSHOT_FILENAME,
    _start_reconciler_loop,
)


class E2EDaemon:
    """Started in-process daemon scoped to a single test."""

    def __init__(
        self,
        *,
        home: Path,
        cadence_sec: float = 0.05,
        master_key: bytes | None = None,
    ):
        self.home: Path = home
        self.cadence_sec: float = cadence_sec
        self.master_key: bytes | None = master_key
        self.stop_event: threading.Event = threading.Event()
        self.registry: Any | None = None
        self._home_patch: Any | None = None

    def _start(self) -> None:
        # Patch home BEFORE start so the first reconciler iteration
        # never touches the real ``~/.daecore``.
        self._home_patch = patch('daecore.paths.home', return_value=self.home)
        self._home_patch.start()
        # When encryption is enabled, the daemon's storage-attach helper
        # short-circuits on a missing meta.enc; pre-bootstrap the file so
        # the chain reconciler picks it up on the first cycle.
        if self.master_key is not None:
            from daecore.storage.meta_store import open_meta_store
            bootstrap = open_meta_store(self.home, self.master_key)
            bootstrap._connection()
            bootstrap.close()
        self.registry = _start_reconciler_loop(
            home=self.home,
            master_key=self.master_key,
            cadence_sec=self.cadence_sec,
            stop_event=self.stop_event,
            snapshot_each_iteration=True,
        )

    def _stop(self) -> None:
        self.stop_event.set()
        # Brief grace for loop + drain threads to observe stop_event.
        time.sleep(0.5)
        if self._home_patch is not None:
            self._home_patch.stop()
            self._home_patch = None

    def seed_breach(
        self,
        *,
        kind: str = BreachKind.PAGE_CHECKSUM_MISMATCH,
        affected_path: str | None = None,
    ) -> BreachState:
        """Write sentinel through the production writer path.

        Goes via ``check_page_checksum`` so the on-disk format matches
        what the real detection path emits — a raw file write would
        diverge and the recall gate could behave differently.
        """
        watcher = BreachWatcher(self.home)
        return watcher.check_page_checksum(
            conn=None,
            verifier=lambda _c: False,
            affected_path=affected_path
            or str(self.home / 'projects' / 'fixture' / 'store.enc'),
        )

    def current_sentinel(self) -> BreachState:
        return BreachWatcher(self.home).current_state()

    def call_guarded_tool(
        self,
        wrapped: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        return wrapped(*args, **kwargs)

    def read_snapshot(self) -> dict | None:
        import json
        snapshot = self.home / '.archon' / RECONCILER_STATE_SNAPSHOT_FILENAME
        if not snapshot.exists():
            return None
        return json.loads(snapshot.read_text(encoding='utf-8'))

    def bus(self) -> ArchonBus | None:
        return getattr(self.registry, '_bus', None)

    def meta_store(self) -> Any | None:
        """Return the attached meta-store, or ``None`` when no master_key."""
        if self.registry is None:
            return None
        from daecore.archon.reconcilers import ChainIntegrityReconciler
        for r in self.registry.all():
            if isinstance(r, ChainIntegrityReconciler):
                return getattr(r, '_meta', None)
        return None

    def recent_evaluations(self) -> list:
        from daecore import server as _server
        return list(getattr(_server, '_recent_reconciler_evaluations', []))

    def wait_for_cycle(self, n: int = 1, timeout_sec: float = 5.0) -> None:
        """Block until ``n`` reconciler cycles have completed.

        Polls evaluation count so a loaded machine doesn't false-negative;
        a fixed sleep at cadence×n is flaky under CPU contention.
        """
        if self.registry is None:
            raise RuntimeError('E2EDaemon not started; call spawn() first')
        target = self._evaluation_count() + n * len(self.registry.reconciler_ids())
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self._evaluation_count() >= target:
                return
            time.sleep(0.02)
        raise TimeoutError(
            f'reconciler did not complete {n} cycles within {timeout_sec}s '
            f'(saw {self._evaluation_count()} evaluations; needed {target})'
        )

    def _evaluation_count(self) -> int:
        from daecore import server as _server
        return len(getattr(_server, '_recent_reconciler_evaluations', []))


@contextlib.contextmanager
def spawn_daemon(
    cadence_sec: float = 0.05,
    *,
    master_key: bytes | None = None,
) -> Iterator[E2EDaemon]:
    """Yield a started :class:`E2EDaemon` in a tempdir; clean up on exit.

    Supply ``master_key`` (32-byte random) to enable encrypted meta-store
    + per-project backend wiring — required for tests that exercise
    DecisionLog or chain_anchor writes.
    """
    tmp = Path(tempfile.mkdtemp(prefix='daecore-e2e-'))
    daemon = E2EDaemon(
        home=tmp, cadence_sec=cadence_sec, master_key=master_key,
    )
    try:
        daemon._start()
        yield daemon
    finally:
        daemon._stop()
        shutil.rmtree(tmp, ignore_errors=True)
