"""Who has the served index: waiting edits go before background work, and each turn checks the index it opens."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from threading import Condition, local

from daecore.retrieval import workspace_resolution
from daecore.stage_timings import stage
from daecore.storage.index import connections, errors, pointer
from daecore.storage.index.generations import build_priority, lease


class TurnRefused(Exception):
    """The turn cannot begin now. ``reason`` is the word its caller answers with."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class EditWaiting(Exception):
    """Roll back a long membership publication so a waiting edit can start."""


def defer_when_held(acquire: Callable[[], object]) -> None:
    """Take the generation lease, or refuse the turn while another holder has it."""
    try:
        acquire()
    except lease.GenerationLeaseHeldError:
        raise TurnRefused('deferred') from None


def raise_when_held(acquire: Callable[[], object]) -> None:
    """Take the generation lease, or tell a caller that can wait for it that another holder has it."""
    acquire()


def serving_generation(config) -> tuple:
    token = pointer.generation_token(config.index_path)
    if token[0] < 0:
        # A direct descriptor has no publication pointer.
        info = Path(config.index_path).stat()
        token = (info.st_dev, info.st_ino)
    return config.index_path, token


class OpenIndex:
    """A descriptor and the contract verified on it. Only accessed under this turn's writer and lease."""

    def __init__(self):
        self.conn = None
        self.geometry = None
        self._generation = None
        self._contract = None

    def close(self) -> None:
        conn, self.conn = self.conn, None
        self._contract = None
        self.geometry = None
        if conn is not None:
            conn.close()

    def open(self, config, *, shared: bool) -> None:
        """Open the index and check its contract. A shared one stays open while its generation serves, and is
        checked again only after another connection has committed."""
        if shared:
            self._let_go_if_replaced(config)
        if self.conn is None:
            with stage('open'):
                self.conn = connections.open_db(config.index_path)
        with stage('verify_contract'):
            self._verify(config, shared=shared)

    def _let_go_if_replaced(self, config) -> None:
        generation = serving_generation(config)
        if self._generation != generation:
            self.close()
            self._generation = generation

    def _verify(self, config, *, shared: bool) -> None:
        from daecore.inference import profile
        from daecore.inference.passage_geometry import passage_geometry_for_config
        from daecore.retrieval.file_passages import check_index_contracts

        geometry = passage_geometry_for_config(config)
        active = contract = None
        if shared:
            # SQLite advances data_version only for another connection's commits.
            # Our own file commits do not invalidate the checked descriptor.
            active = profile.active_profile()
            contract = (self.conn.execute('PRAGMA data_version').fetchone()[0], geometry.counter.identity,
                        geometry.max_total_tokens, active.profile)
            if self._contract == contract:
                return
        check_index_contracts(self.conn, geometry, active=active)
        self.geometry, self._contract = geometry, contract

    def discard_uncommitted(self) -> None:
        """Leave the next turn of a shared index what closing one would: no uncommitted SQL or staged payloads."""
        try:
            self.conn.rollback()
        except BaseException:
            self.close()
            raise


class IndexTurns:
    """Give each piece of work its turn at the served index, under the serving writer and the generation lease."""

    def __init__(self, index_updates, *, withheld, contract_fault):
        self._index_updates = index_updates
        self._withheld = withheld
        self._contract_fault = contract_fault
        self._order = Condition()
        self._edits = 0
        self._background_active = False
        self._kept = local()

    @contextmanager
    def keep_index(self):
        """Share an index only across consecutive work on this thread, including its final page."""
        if getattr(self._kept, 'index', None) is not None:
            yield
            return
        with closing(OpenIndex()) as index:
            self._kept.index = index
            try:
                yield
            finally:
                del self._kept.index

    @contextmanager
    def turn(self, config, *, foreground: bool, take_lease=defer_when_held):
        """Give the open index once this work may have it, or raise :class:`TurnRefused` saying why it may not.

        ``take_lease`` decides what happens while another holder has the generation: refuse the turn, raise, or wait
        and retry just the lease."""
        with self._in_order(foreground=foreground), self._index_updates(), ExitStack() as held:
            self._admit(config, held, take_lease)
            index = getattr(self._kept, 'index', None)
            shared = index is not None
            if not shared:
                index = held.enter_context(closing(OpenIndex()))
            self._open(index, config, shared=shared)
            try:
                yield index
            finally:
                if shared:
                    index.discard_uncommitted()

    @contextmanager
    def workspace_turn(self, config, *, foreground: bool, take_lease=defer_when_held):
        """A turn with the workspace's current policy, refused while its registration does not serve this root."""
        with self.turn(config, foreground=foreground, take_lease=take_lease) as index:
            policy = workspace_resolution.available_workspace_policy(config)
            if policy is None:
                raise TurnRefused('deferred')
            yield index, policy

    def give_way(self) -> None:
        """Stop background work that holds the writer when an edit waits for it."""
        with self._order:
            if self._edits:
                raise EditWaiting

    @contextmanager
    def _in_order(self, *, foreground: bool):
        # Register before trying the writer. A released writer lock alone gives no precedence to a waiting edit.
        with self._order:
            if foreground:
                self._edits += 1
            else:
                self._order.wait_for(lambda: not self._edits and not self._background_active)
                self._background_active = True
        try:
            yield
        finally:
            with self._order:
                if foreground:
                    self._edits -= 1
                else:
                    self._background_active = False
                self._order.notify_all()

    def _admit(self, config, held: ExitStack, take_lease) -> None:
        # A waiting refresh retries the lease. Leave it free between those attempts.
        if build_priority.manual_build_priority_requested_by_other():
            raise TurnRefused('deferred')
        take_lease(lambda: held.enter_context(lease.generation_lease(config.index_path)))
        if self._withheld(config.workspace_id):
            raise TurnRefused('index-fault')
        if not pointer.index_exists(config.index_path):
            raise TurnRefused('no-index')

    def _open(self, index: OpenIndex, config, *, shared: bool) -> None:
        try:
            index.open(config, shared=shared)
        except (errors.PassageGeometryMismatchError, errors.EmbeddingCompatibilityMismatchError) as exc:
            index.close()
            self._contract_fault(exc)
            raise TurnRefused('contract') from exc
        except BaseException:
            index.close()
            raise
