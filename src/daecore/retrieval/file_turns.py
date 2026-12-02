"""Dispatch served ledger work, yielding the writer to waiting edits between files."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Condition, local

from daecore import eligibility
from daecore.config import Config
from daecore.ignore_policy import WorkspaceIgnore, ignore_file_digest
from daecore.retrieval import file_ingest, sweep, workspace_resolution
from daecore.retrieval.build.ledger_rows import ledger_time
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


class _TurnIndex:
    """A descriptor and the contract verified on it. Only accessed under this turn's writer and lease."""

    def __init__(self):
        self.conn = None
        self.generation = None
        self.contract = None
        self.geometry = None

    def close(self):
        conn, self.conn = self.conn, None
        self.contract = None
        self.geometry = None
        if conn is not None:
            conn.close()

    def open(self, config, *, shared):
        from daecore.inference import profile
        from daecore.inference.passage_geometry import passage_geometry_for_config
        from daecore.retrieval.file_passages import check_index_contracts

        if shared:
            token = generations.generation_token(config.index_path)
            if token[0] < 0:
                # A direct descriptor has no publication pointer.
                info = Path(config.index_path).stat()
                token = (info.st_dev, info.st_ino)
            generation = (config.index_path, token)
            if self.generation != generation:
                self.close()
                self.generation = generation
        if self.conn is None:
            with stage('open'):
                self.conn = connections.open_db(config.index_path)
        with stage('verify_contract'):
            geometry = passage_geometry_for_config(config)
            active = None
            if shared:
                # SQLite advances data_version only for another connection's commits.
                # Our own file commits do not invalidate the checked descriptor.
                active = profile.active_profile()
                contract = (self.conn.execute('PRAGMA data_version').fetchone()[0], geometry.counter.identity,
                            geometry.max_total_tokens, active.profile)
                if self.contract == contract:
                    return
            check_index_contracts(self.conn, geometry, active=active)
            self.geometry = geometry
            if shared:
                self.contract = contract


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
        self._drain = local()

    @contextmanager
    def drain_index(self):
        """Share an index only across consecutive work on this drain's thread, including its final page."""
        if getattr(self._drain, 'index', None) is not None:
            yield
            return
        with closing(_TurnIndex()) as index:
            self._drain.index = index
            try:
                yield
            finally:
                del self._drain.index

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
                index = getattr(self._drain, 'index', None)
                shared = index is not None
                if not shared:
                    index = held.enter_context(closing(_TurnIndex()))
                try:
                    index.open(config, shared=shared)
                except (errors.PassageGeometryMismatchError, errors.EmbeddingCompatibilityMismatchError) as exc:
                    index.close()
                    self._contract_fault(exc)
                    yield 'contract'
                    return
                except BaseException:
                    index.close()
                    raise
                try:
                    yield index
                finally:
                    if shared:
                        # Closing a one-turn descriptor discarded uncommitted SQL and staged payloads.
                        # Restore the same boundary before giving up either writer lock.
                        try:
                            index.conn.rollback()
                        except BaseException:
                            index.close()
                            raise
        finally:
            with self._order:
                if foreground:
                    self._foreground -= 1
                else:
                    self._background_active = False
                self._order.notify_all()

    def mark_edit(self, config, key):
        with self._connection(config, foreground=True) as index:
            if isinstance(index, str):
                return index
            policy = workspace_resolution.available_workspace_policy(config)
            if policy is None:
                return 'deferred'
            action = sweep.mark_observed(index.conn, config, key, policy, datetime.now(UTC))
            return MarkedEdit(config, key, generations.generation_token(config.index_path), action)

    def _turn(self, config, key, *, foreground, embed, now, observe=False, marked=None, run=None):
        with self._connection(config, foreground=foreground) as index:
            if isinstance(index, str):
                return index
            conn = index.conn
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
                                          embed=embed, now=now or datetime.now(UTC), run=run,
                                          checked_geometry=index.geometry, watched_edit=observe)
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
        with self._connection(config, foreground=True) as index:
            if isinstance(index, str):
                return index
            if workspace_resolution.available_workspace_policy(config) is None:
                return 'deferred'
            sweep.owe_sweep(index.conn, config.workspace_id, reason, datetime.now(UTC))
        return 'owed'

    def check_workspace(self, config, *, trigger, survey_with=None, scheduled=True):
        """Apply policy and compare this workspace. Only an explicit sync releases a proven mass loss."""
        with self._connection(config, foreground=False) as index:
            if isinstance(index, str):
                return PassResult(index, {})
            conn = index.conn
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
                result = applied.sweep
            else:
                result = None
            if full or result is None:
                result = sweep.sweep_workspace(conn, scope, root, look, fingerprint_all=full, **args)
            end = 'held' if result.held else 'complete' if result.complete else 'incomplete'
            return PassResult(end, {'examined': len(surveyed.files)})

    def drain_pass(self, config, *, embed, now=None, on_turn=None):
        """Read due files before withdrawals, reporting contention separately from exhaustion. The pass
        shares one run of file reads (``file_ingest.FileRun``)."""
        with self.drain_index(), file_ingest.FileRun(config.workspace_id) as run:
            return self._drain_pass(config, embed=embed, now=now, on_turn=on_turn, run=run)

    def _drain_pass(self, config, *, embed, now, on_turn, run):
        done = Counter()
        pages = file_ledger.TurnPages()
        unexamined = False
        pending = False
        while pages.after is not None:
            with self._connection(config, foreground=False) as index:
                if isinstance(index, str):
                    return PassResult(index, dict(done))
                keys = pages.next_page(index.conn, config.workspace_id, ledger_time(now or datetime.now(UTC)))
            if keys is None:
                continue
            pending = True
            for key in keys:
                action = self._turn(config, key, foreground=False, embed=embed, now=now, run=run)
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
        with self.drain_index(), file_ingest.FileRun(config.workspace_id) as run:
            while True:
                result = self._drain_pass(config, embed=embed, now=now, on_turn=on_turn, run=run)
                total.update(result.counts)
                if result.end != 'visited':
                    return PassResult(result.end, dict(total))
                run.next_pass()

    def drain(self, config, *, embed, now=None, on_turn=None):
        """Counts for one pass of the pending keys."""
        return self.drain_pass(config, embed=embed, now=now, on_turn=on_turn).counts
