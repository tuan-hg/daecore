"""Dispatch served ledger work, yielding the writer to waiting edits between files."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Condition, Lock, local

from daecore import eligibility
from daecore.config import Config
from daecore.ignore_policy import WorkspaceIgnore, ignore_file_digest
from daecore.retrieval import file_ingest, sweep, workspace_resolution
from daecore.retrieval.build.ledger_rows import ledger_time
from daecore.retrieval.survey_storage import runtime_survey_storage
from daecore.stage_timings import stage
from daecore.storage.index import connections, errors, file_ledger, generations
from daecore.time_utils import utc_now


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


def _generation(config):
    token = generations.generation_token(config.index_path)
    if token[0] < 0:
        # A direct descriptor has no publication pointer.
        info = Path(config.index_path).stat()
        token = (info.st_dev, info.st_ino)
    return config.index_path, token


@dataclass(frozen=True)
class _Compared:
    """What a workspace's last comparison answered, and the settings it was read under."""
    generation: tuple
    policy_hash: str
    sweep_requested: int | None
    policy_owed: str | None
    settings: tuple | None = field(compare=False)


class _EditWaiting(Exception):
    """Roll back a long membership publication so a waiting edit can start."""


# How many times one listing is compared with a fresh snapshot when a turn changed a row the pass would change.
_COMPARISONS = 3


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
            generation = _generation(config)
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
        self._compared: dict[str, _Compared] = {}
        self._drain = local()
        # One small reader kept between timer ticks, with the generation it reads.
        self._rows = None
        self._rows_lock = Lock()

    def settled(self, config) -> str | None:
        """What a timer pass would answer while this workspace owes nothing; None when it must run.

        This reads the live rows and takes neither the writer nor the lease, so it can run every second. Rows also
        show work another process left, such as a `daecore sync` stopped before it read the files it marked.
        Anything this cannot read or does not recognize goes to the full pass, which decides and reports it.
        """
        with self._rows_lock:
            try:
                generation = _generation(config)
                if self._rows is not None and self._rows[0] != generation:
                    self._close_rows()  # Whatever this answers, a replaced index must not be held open.
                compared = self._compared.get(config.workspace_id)
                if (compared is None or compared.generation != generation or compared.settings is None
                        or compared.settings != workspace_resolution.policy_inputs(config)):
                    return None
                if self._rows is None:
                    self._rows = generation, connections.open_db_readonly(
                        config.index_path, allow_wal=True, metadata_only=True)
                conn = self._rows[1]
                current = file_ledger.read_workspace(conn, config.workspace_id)
                if (current is None or current.sweep_requested != compared.sweep_requested
                        or current.policy_owed != compared.policy_owed):
                    return None
                work = file_ledger.pending_work(conn, config.workspace_id, ledger_time(utc_now()))
            except Exception:  # noqa: BLE001 - the full pass meets the same fault and reports it
                self._close_rows()
                return None
        return {None: 'complete', 'waiting': 'waiting'}.get(work)

    def _close_rows(self):
        rows, self._rows = self._rows, None
        if rows is not None:
            rows[1].close()

    def close(self):
        """Let the index go while no timer runs, so its file can be replaced or removed. A later tick opens it again."""
        with self._rows_lock:
            self._close_rows()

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
    def _connection(self, config, *, foreground, raise_when_held=False, wait_for_lease=None):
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

                def acquire():
                    held.enter_context(generations.generation_lease(config.index_path))

                # A sync restarts a contested survey with a fresh snapshot. During
                # the drain it retries just this lease, retaining earlier file outcomes.
                if wait_for_lease is not None:
                    wait_for_lease(acquire)
                else:
                    try:
                        acquire()
                    except generations.GenerationLeaseHeldError:
                        if raise_when_held:
                            raise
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
            action = sweep.mark_observed(index.conn, config, key, policy, utc_now())
            return MarkedEdit(config, key, generations.generation_token(config.index_path), action)

    def _turn(self, config, key, *, foreground, embed, now, observe=False, marked=None, run=None, wait_for_lease=None):
        with self._connection(config, foreground=foreground, wait_for_lease=wait_for_lease) as index:
            if isinstance(index, str):
                return index
            conn = index.conn
            policy = workspace_resolution.available_workspace_policy(config)
            if policy is None:
                return 'deferred'
            now = now or utc_now()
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
                                          embed=embed, now=now or utc_now(), run=run,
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
            sweep.owe_sweep(index.conn, config.workspace_id, reason, utc_now())
        return 'owed'

    @runtime_survey_storage()
    def check_workspace(self, config, *, trigger, survey_with=None, scheduled=True,
                        watch: sweep.SettleWatch | None = None, wait_turn=False):
        """Apply policy and compare this workspace. Only an explicit sync releases a proven mass loss.
        ``watch`` hears the files the look finds and the comparison's progress. With ``wait_turn``, an
        index another holder has raises ``GenerationLeaseHeldError`` instead of deferring, so a caller
        holding operator priority can wait for it."""
        watch = watch or sweep.SettleWatch()
        # Close the snapshot before the last writable descriptor so SQLite can checkpoint the WAL.
        # drain_index retains a descriptor, while _connection releases the lease and writer each turn.
        with self.drain_index(), ExitStack() as held:
            with self._connection(config, foreground=False, raise_when_held=wait_turn) as index:
                if isinstance(index, str):
                    return PassResult(index, {})
                # Before the policy, so an edit made during this read is seen next time.
                settings = workspace_resolution.policy_inputs(config)
                policy = workspace_resolution.available_workspace_policy(config)
                if policy is None:
                    return PassResult('deferred', {})
                scope, root = config.workspace_id, Path(config.repo_root)
                generation = _generation(config)
                current = file_ledger.read_workspace(index.conn, scope)
                request = _Compared(generation, policy.policy_hash, current.sweep_requested if current else None,
                                    current.policy_owed if current else None, settings)
                if trigger == 'timer' and not scheduled and self._compared.get(scope) == request:
                    self._compared[scope] = request
                    return PassResult('current', {})
                reader = held.enter_context(closing(connections.open_db_readonly(
                    config.index_path, allow_wal=True, metadata_only=True)))
                version = reader.execute('PRAGMA data_version').fetchone()[0]
                reader.execute('BEGIN')
                current = file_ledger.read_workspace(reader, scope)

            options = dict(declarations=policy.sources, discovers=policy.discovery.enabled,
                           ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns))
            surveyed = (survey_with(eligibility.SurveyWalk(root, retain_discovery_listing=False, found=watch.found,
                                                            **options))
                        if survey_with is not None else eligibility.survey_workspace(root, found=watch.found, **options))
            full = trigger == 'sync'
            now = utc_now()
            stopped = None

            @contextmanager
            def publish(compared):
                nonlocal stopped, version
                # Name observation commits on this same database during a shared walk, and
                # edits to other workspaces can commit too. Validate only rows this pass
                # would change, from its original snapshot, before reacquiring the writer.
                expected = {key: file_ledger.read_file(reader, scope, key) for key in compared.affected_keys()}
                reader.rollback()
                checked_version = reader.execute('PRAGMA data_version').fetchone()[0]
                def rows_changed(conn, *, holding_writer=False):
                    for key, row in expected.items():
                        if holding_writer:
                            checkpoint()
                        if file_ledger.read_file(conn, scope, key) != row:
                            return True
                    return False

                if checked_version != version and rows_changed(reader):
                    stopped = 'overlap'
                    yield None
                    return
                changed = any(ignore_file_digest(Path(path), in_tree=in_tree) != digest
                              for path, in_tree, digest in surveyed.ignore_files)
                with self._connection(config, foreground=False, raise_when_held=wait_turn) as index:
                    if isinstance(index, str):
                        stopped = index
                    elif _generation(config) != generation:
                        stopped = 'incomplete'
                    else:
                        present = workspace_resolution.available_workspace_policy(config)
                        if present is None:
                            stopped = 'deferred'
                        elif changed or present.policy_hash != policy.policy_hash:
                            sweep.owe_sweep(index.conn, scope, 'policy changed during the survey', now)
                            stopped = 'policy'
                        elif (expected and reader.execute('PRAGMA data_version').fetchone()[0] != checked_version
                              and rows_changed(index.conn, holding_writer=True)):
                            stopped = 'overlap'
                    yield None if stopped else index.conn
                    if not stopped:
                        # A sync may make a second comparison after applying policy. Start its
                        # snapshot here, before releasing the writer that applied the first.
                        snapshot()

            def snapshot():
                nonlocal version
                version = reader.execute('PRAGMA data_version').fetchone()[0]
                reader.execute('BEGIN')
                file_ledger.read_workspace(reader, scope)

            def checkpoint():
                with self._order:
                    if self._foreground:
                        raise _EditWaiting

            try:
                args = dict(sources=sweep.workspace_sources(policy), policy_sha256=policy.policy_hash, now=now,
                            release_held=full, publish=publish, checkpoint=checkpoint)
                # A turn may change a row this pass would change while it lists, as when the watcher withdraws a file
                # that a new ignore line names. Compare the same listing with a fresh snapshot rather than defer.
                for _ in range(_COMPARISONS):
                    stopped, result = None, None
                    if sweep.needs_policy_pass(reader, scope, policy.policy_hash, survey=surveyed):
                        applied = sweep.apply_policy(reader, scope, root, lambda: surveyed, watch=watch, **args)
                        if not applied.applied:
                            if stopped == 'overlap':
                                snapshot()
                                continue
                            if stopped:
                                self._compared.pop(scope, None)
                            else:
                                self._compared[scope] = request
                            return PassResult(stopped or ('held' if applied.sweep.held else 'incomplete'), {})
                        result = applied.sweep
                    if full or result is None:
                        result = sweep.sweep_workspace(reader, scope, root, lambda: surveyed, fingerprint_all=full,
                                                       requested_before=current.sweep_requested if current else 0,
                                                       watch=watch, **args)
                        if stopped == 'overlap':
                            snapshot()
                            continue
                    break
                else:
                    stopped = 'incomplete'
            except _EditWaiting:
                self._compared.pop(scope, None)
                return PassResult('incomplete', {})
            if stopped:
                self._compared.pop(scope, None)
                return PassResult(stopped, {})
            self._compared[scope] = request
            watch.looked(result)
            end = 'held' if result.held else 'complete' if result.complete else 'incomplete'
            return PassResult(end, {'examined': result.examined})

    def read_before_survey(self, config, *, embed, run, before_read):
        """Give durable read work one turn before a possibly cold walk on the same thread."""
        now = utc_now()
        with self._connection(config, foreground=False) as index:
            if isinstance(index, str):
                return None
            key = file_ledger.first_queued_read(index.conn, config.workspace_id, ledger_time(now))
        if key is None:
            return None
        before_read()
        action = self._turn(config, key, foreground=False, embed=embed, now=now, run=run)
        return None if action in {'policy', 'deferred', 'contract', 'no-index', 'index-fault'} else action

    def drain_pass(self, config, *, embed, now=None, on_turn=None):
        """Read due files before withdrawals, reporting contention separately from exhaustion. The pass
        shares one run of file reads (``file_ingest.FileRun``)."""
        with self.drain_index(), file_ingest.FileRun(config.workspace_id) as run:
            return self._drain_pass(config, embed=embed, now=now, on_turn=on_turn, run=run)

    def _drain_pass(self, config, *, embed, now, on_turn, run, watch=None, wait_for_lease=None):
        done = Counter()
        pages = file_ledger.TurnPages()
        unexamined = False
        pending = False
        while pages.after is not None:
            with self._connection(config, foreground=False, wait_for_lease=wait_for_lease) as index:
                if isinstance(index, str):
                    return PassResult(index, dict(done))
                at = ledger_time(now or utc_now())
                if watch is not None and pages.after == '':
                    watch.reads(sum(len(due) for due in file_ledger.due_files(index.conn, config.workspace_id, at)))
                keys = pages.next_page(index.conn, config.workspace_id, at)
            if keys is None:
                continue
            pending = True
            for key in keys:
                if watch is not None:
                    watch.turn(key)
                action = self._turn(config, key, foreground=False, embed=embed, now=now, run=run,
                                    wait_for_lease=wait_for_lease)
                if watch is not None:
                    watch.turned(key, action)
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

    def drain_ready(self, config, *, embed, now=None, on_turn=None, run=None, watch=None, wait_for_lease=None):
        """Restart at the first key after a productive pass. A blocked or unreadable file waits for a later tick.
        ``watch`` hears each pass's due files and turns. A manual sync shares its ``wait_for_lease`` with
        the workspace comparison, every page and every file so a wait never repeats completed work."""
        total = Counter()
        with self.drain_index(), (nullcontext(run) if run is not None else file_ingest.FileRun(config.workspace_id)) as run:
            while True:
                result = self._drain_pass(config, embed=embed, now=now, on_turn=on_turn, run=run, watch=watch,
                                          wait_for_lease=wait_for_lease)
                total.update(result.counts)
                if result.end != 'visited':
                    return PassResult(result.end, dict(total))
                run.next_pass()

    def drain(self, config, *, embed, now=None, on_turn=None):
        """Counts for one pass of the pending keys."""
        return self.drain_pass(config, embed=embed, now=now, on_turn=on_turn).counts
