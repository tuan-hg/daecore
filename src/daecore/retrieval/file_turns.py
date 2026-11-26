"""Dispatch served ledger work, yielding the writer to waiting edits between files."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from datetime import UTC, datetime
from threading import Condition

from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval import sweep, workspace_resolution
from daecore.retrieval.build.ledger_rows import ledger_time
from daecore.storage.index import connections, file_ledger, generations


class FileTurnDispatcher:
    """One per serving lifetime. Each caller runs its own turn under the serving writer and generation lease."""

    def __init__(self, index_updates):
        self._index_updates = index_updates
        self._order = Condition()
        self._foreground = 0
        self._background_active = False

    @contextmanager
    def _connection(self, config, *, foreground):
        # Register before trying the writer. A released writer lock alone gives no precedence to a waiting edit.
        with self._order:
            if foreground:
                self._foreground += 1
            else:
                self._order.wait_for(lambda: not self._foreground and not self._background_active)
                self._background_active = True
        try:
            with self._index_updates(), ExitStack() as held:
                # A waiting refresh retries the lease. Leave it free between those attempts.
                if generations.manual_build_priority_requested_by_other():
                    yield None
                    return
                try:
                    held.enter_context(generations.generation_lease(config.index_path))
                except generations.GenerationLeaseHeldError:
                    yield None
                    return
                if generations.index_exists(config.index_path):
                    with closing(connections.open_db(config.index_path)) as conn:
                        yield conn
                else:
                    yield None
        finally:
            with self._order:
                if foreground:
                    self._foreground -= 1
                else:
                    self._background_active = False
                self._order.notify_all()

    def _turn(self, config, key, *, foreground, embed, now):
        with self._connection(config, foreground=foreground) as conn:
            if conn is None:
                return 'deferred'
            policy = workspace_resolution.available_workspace_policy(config)
            if policy is None:
                return 'deferred'
            turns = sweep.workspace_turns(config, conn, config.workspace_id, config.repo_root,
                                          sources=sweep.workspace_sources(policy), policy_sha256=policy.policy_hash,
                                          ignore_rules=WorkspaceIgnore(config.repo_root, policy.ignore_patterns),
                                          embed=embed, now=now or datetime.now(UTC))
            return turns.take(key) if turns is not None else 'deferred'

    def foreground(self, config, key: str, *, embed, now: datetime | None = None) -> str | None:
        """Run this workspace-relative key. Return None if its workspace, generation lease or due mark is unavailable."""
        action = self._turn(config, key, foreground=True, embed=embed, now=now)
        return None if action in {'deferred', 'policy'} else action

    def drain(self, config, *, embed, now: datetime | None = None, on_turn=None) -> dict[str, int]:
        """Visit pending pages once. A busy generation lease ends the pass with the counts completed so far."""
        done = Counter()
        after = ''
        while after is not None:
            with self._connection(config, foreground=False) as conn:
                if conn is None:
                    break
                page = file_ledger.due_page(conn, config.workspace_id, ledger_time(now or datetime.now(UTC)), after=after)
            if page is None:
                break
            keys, after = page
            for key in keys:
                action = self._turn(config, key, foreground=False, embed=embed, now=now)
                if action in {'deferred', 'policy'}:
                    return dict(done)
                if action is not None:
                    done[action] += 1
                    if on_turn is not None:
                        on_turn(key, action)
        return dict(done)
