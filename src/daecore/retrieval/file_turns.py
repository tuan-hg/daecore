"""Dispatch served ledger work, yielding the writer to waiting edits between files."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Condition

from daecore import eligibility
from daecore.config import Config
from daecore.ignore_policy import WorkspaceIgnore, ignore_file_digest
from daecore.retrieval import sweep, workspace_resolution
from daecore.retrieval.build.ledger_rows import ledger_time
from daecore.retrieval.corpus_date import GitState
from daecore.stage_timings import stage
from daecore.storage.index import connections, errors, file_ledger, generations


@dataclass(frozen=True)
class PassResult:
    """Why the writer stopped and how many files took each action."""
    end: str
    counts: dict[str, int]


@dataclass(frozen=True)
class MarkedEdit:
    """The serving generation that accepted this edit before its quiet window."""
    config: Config
    key: str
    generation: tuple
    action: str | None


class FileTurnDispatcher:
    """One per serving lifetime. Each caller runs its own turn under the serving writer and generation lease."""

    def __init__(self, index_updates, *, withheld, contract_fault):
        self._contract_fault = contract_fault
        self._withheld = withheld
        self._index_updates = index_updates
        self._order = Condition()
        self._foreground = 0
        self._background_active = False
        self._surveyed_request = {}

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
                    yield 'deferred'
                    return
                try:
                    held.enter_context(generations.generation_lease(config.index_path))
                except generations.GenerationLeaseHeldError:
                    yield 'deferred'
                    return
                if self._withheld(config.workspace_id):
                    yield 'index-fault'
                    return
                if not generations.index_exists(config.index_path):
                    yield 'no-index'
                    return
                from daecore.retrieval.build.identity import passage_geometry_for_config
                from daecore.retrieval.file_passages import check_index_contracts

                fault = None
                with stage('open'):
                    conn = held.enter_context(closing(connections.open_db(config.index_path)))
                    try:
                        check_index_contracts(conn, passage_geometry_for_config(config))
                    except (errors.PassageGeometryMismatchError, errors.EmbeddingCompatibilityMismatchError) as exc:
                        fault = exc
                if fault is not None:
                    self._contract_fault(fault)
                    yield 'contract'
                    return
                yield conn
        finally:
            with self._order:
                if foreground:
                    self._foreground -= 1
                else:
                    self._background_active = False
                self._order.notify_all()

    def mark_edit(self, config, key):
        with self._connection(config, foreground=True) as conn:
            if isinstance(conn, str):
                return conn
            policy = workspace_resolution.available_workspace_policy(config)
            if policy is None:
                return 'deferred'
            action = sweep.mark_observed(conn, config, key, policy, datetime.now(UTC))
            return MarkedEdit(config, key, generations.generation_token(config.index_path), action)

    def _turn(self, config, key, *, foreground, embed, now, observe=False, marked=None, git_state=None):
        with self._connection(config, foreground=foreground) as conn:
            if isinstance(conn, str):
                return conn
            policy = workspace_resolution.available_workspace_policy(config)
            if policy is None:
                return 'deferred'
            now = now or datetime.now(UTC)
            if observe:
                if marked is not None and marked.key == key and marked.generation == generations.generation_token(config.index_path):
                    signal = marked.action
                else:
                    signal = sweep.mark_observed(conn, config, key, policy, now)
                if signal:
                    return signal
            turns = sweep.workspace_turns(config, conn, config.workspace_id, config.repo_root,
                                          sources=sweep.workspace_sources(policy), policy_sha256=policy.policy_hash,
                                          ignore_rules=WorkspaceIgnore(config.repo_root, policy.ignore_patterns),
                                          embed=embed, now=now or datetime.now(UTC), git_state=git_state)
            return turns.take(key) if turns is not None else 'policy'

    def foreground(self, config, key: str, *, embed, now: datetime | None = None) -> str | None:
        """Run this workspace-relative key. Return None if its workspace, generation lease or due mark is unavailable."""
        action = self._turn(config, key, foreground=True, embed=embed, now=now)
        return None if action in {'deferred', 'policy', 'index-fault', 'no-index', 'contract'} else action

    def observe(self, config, key: str, *, embed, now=None, marked=None):
        """Persist the edit and give it the next turn, under the current workspace policy."""
        return self._turn(config, key, foreground=True, embed=embed, now=now, observe=True, marked=marked)

    def request(self, config, reason: str):
        """Record a lost-event request in the generation that will have to answer it."""
        with self._connection(config, foreground=True) as conn:
            if isinstance(conn, str):
                return conn
            if workspace_resolution.available_workspace_policy(config) is None:
                return 'deferred'
            sweep.owe_sweep(conn, config.workspace_id, reason, datetime.now(UTC))
        return 'owed'

    def check_workspace(self, config, *, trigger, survey_with=None, scheduled=True):
        """Apply policy and compare this workspace. Only an explicit sync releases a proven mass loss."""
        with self._connection(config, foreground=False) as conn:
            if isinstance(conn, str):
                return PassResult(conn, {})
            policy = workspace_resolution.available_workspace_policy(config)
            if policy is None:
                return PassResult('deferred', {})
            scope, root = config.workspace_id, Path(config.repo_root)
            sources = sweep.workspace_sources(policy)
            current = file_ledger.read_workspace(conn, scope)
            # A failed or held look retries on the normal cadence. A new loss, policy,
            # or served generation wakes it sooner, even when the last look was incomplete.
            request = (generations.generation_token(config.index_path), policy.policy_hash,
                       current.sweep_requested if current else None, current.policy_owed if current else None)
            if trigger == 'timer' and not scheduled and self._surveyed_request.get(scope) == request:
                return PassResult('current', {})
            full = trigger == 'sync'
            now = datetime.now(UTC)
            looked = None

            def look():
                nonlocal looked
                if looked is None:
                    options = dict(declarations=policy.sources, discovers=policy.discovery.enabled,
                                   ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns))
                    looked = (survey_with(eligibility.SurveyWalk(root, **options)) if survey_with is not None
                              else eligibility.survey_workspace(root, **options))
                return looked

            args = dict(sources=sources, policy_sha256=policy.policy_hash, now=now, release_held=full)
            surveyed = look()
            present = workspace_resolution.available_workspace_policy(config)
            if present is None:
                return PassResult('deferred', {})
            if (present.policy_hash != policy.policy_hash or
                    any(ignore_file_digest(Path(path), in_tree=in_tree) != digest
                        for path, in_tree, digest in surveyed.ignore_files)):
                sweep.owe_sweep(conn, scope, 'policy changed during the survey', now)
                return PassResult('policy', {})
            self._surveyed_request[scope] = request
            if sweep.needs_policy_pass(conn, scope, policy.policy_hash, survey=surveyed):
                applied = sweep.apply_policy(conn, scope, root, look, **args)
                if not applied.applied:
                    return PassResult('held' if applied.sweep.held else 'incomplete', {})
                if not full:
                    return PassResult('complete' if applied.sweep.complete else 'incomplete', {'examined': len(surveyed.files)})
            result = sweep.sweep_workspace(conn, scope, root, look, fingerprint_all=full, **args)
            end = 'held' if result.held else 'complete' if result.complete else 'incomplete'
            return PassResult(end, {'examined': len(surveyed.files)})

    def drain_pass(self, config, *, embed, now=None, on_turn=None):
        """Seek through pending keys once, reporting contention separately from exhaustion. The pass reads each
        repository its files live in once, for all of their dates."""
        done = Counter()
        after = ''
        unexamined = False
        pending = False
        with closing(GitState()) as git_state:
            while after is not None:
                with self._connection(config, foreground=False) as conn:
                    if isinstance(conn, str):
                        return PassResult(conn, dict(done))
                    page = file_ledger.due_page(conn, config.workspace_id, ledger_time(now or datetime.now(UTC)),
                                                after=after)
                if page is None:
                    break
                pending = True
                keys, after = page
                for key in keys:
                    action = self._turn(config, key, foreground=False, embed=embed, now=now, git_state=git_state)
                    if action in {'deferred', 'policy', 'index-fault', 'no-index', 'contract'}:
                        return PassResult(action, dict(done))
                    if action is not None:
                        unexamined |= action == 'unexamined'
                        done[action] += 1
                        if on_turn is not None:
                            on_turn(key, action)
        if unexamined:
            return PassResult('unexamined', dict(done))
        return PassResult('visited' if done else 'waiting' if pending else 'empty', dict(done))

    def drain_ready(self, config, *, embed, now=None, on_turn=None):
        """Restart at the first key after a productive pass. A blocked or unreadable file waits for a later tick."""
        total = Counter()
        while True:
            result = self.drain_pass(config, embed=embed, now=now, on_turn=on_turn)
            total.update(result.counts)
            if result.end != 'visited':
                return PassResult(result.end, dict(total))

    def drain(self, config, *, embed, now=None, on_turn=None):
        """Counts for one pass of the pending keys."""
        return self.drain_pass(config, embed=embed, now=now, on_turn=on_turn).counts
