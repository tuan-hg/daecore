"""What each workspace's last comparison answered, so that a quiet tick needs no turn."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock

from daecore.retrieval import workspace_resolution
from daecore.retrieval.build.ledger_rows import ledger_time
from daecore.retrieval.file_turns.index_turns import serving_generation
from daecore.storage.index import connections, file_ledger


@dataclass(frozen=True)
class Compared:
    """What a workspace's last comparison answered, and the settings it was read under."""
    generation: tuple
    policy_hash: str
    sweep_requested: int | None
    policy_owed: str | None
    settings: tuple | None = field(compare=False)

    @classmethod
    def now(cls, config, policy, settings: tuple | None, workspace) -> Compared:
        """What a comparison begun now would answer, from the workspace's ledger record."""
        return cls(serving_generation(config), policy.policy_hash, workspace.sweep_requested if workspace else None,
                   workspace.policy_owed if workspace else None, settings)

    def made_under(self, config, generation: tuple) -> bool:
        """Whether the same index serves and nothing that decides the workspace's policy has changed."""
        return (self.generation == generation and self.settings is not None
                and self.settings == workspace_resolution.policy_inputs(config))

    def answers(self, workspace) -> bool:
        """Whether the ledger asks for nothing newer than this comparison answered."""
        return (workspace is not None and workspace.sweep_requested == self.sweep_requested
                and workspace.policy_owed == self.policy_owed)


class LastComparisons:
    """The last comparison of each workspace, and one small reader kept between timer ticks to check it."""

    def __init__(self):
        self._compared: dict[str, Compared] = {}
        # The kept reader, with the generation it reads.
        self._rows = None
        self._rows_lock = Lock()

    def remember(self, scope: str, compared: Compared) -> None:
        self._compared[scope] = compared

    def forget(self, scope: str) -> None:
        self._compared.pop(scope, None)

    def is_last(self, scope: str, compared: Compared) -> bool:
        return self._compared.get(scope) == compared

    def settled(self, config, now: datetime) -> str | None:
        """What a timer pass would answer while this workspace owes nothing; None when it must run.

        This reads the live rows and takes neither the writer nor the lease, so it can run every second. Rows also
        show work another process left, such as a `daecore sync` stopped before it read the files it marked.
        Anything this cannot read or does not recognize goes to the full pass, which decides and reports it.
        """
        with self._rows_lock:
            try:
                return self._answer(config, now)
            except Exception:  # noqa: BLE001 - the full pass meets the same fault and reports it
                self._close_rows()
                return None

    def _answer(self, config, now: datetime) -> str | None:
        generation = serving_generation(config)
        if self._rows is not None and self._rows[0] != generation:
            self._close_rows()  # Whatever this answers, a replaced index must not be held open.
        compared = self._compared.get(config.workspace_id)
        if compared is None or not compared.made_under(config, generation):
            return None
        if self._rows is None:
            self._rows = generation, connections.open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)
        conn = self._rows[1]
        if not compared.answers(file_ledger.read_workspace(conn, config.workspace_id)):
            return None
        work = file_ledger.pending_work(conn, config.workspace_id, ledger_time(now))
        return {None: 'complete', 'waiting': 'waiting'}.get(work)

    def _close_rows(self) -> None:
        rows, self._rows = self._rows, None
        if rows is not None:
            rows[1].close()

    def close(self) -> None:
        """Let the index go while no timer runs, so its file can be replaced or removed. A later tick opens it again."""
        with self._rows_lock:
            self._close_rows()
