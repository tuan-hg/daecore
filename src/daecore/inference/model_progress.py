"""Show what preparing the models takes, how far each one is, and how it ended."""
from __future__ import annotations

import contextlib
import sys
import threading

from daecore import term
from daecore.inference.model.hub_transfer import TransferState, observe_transfers
from daecore.term import format_bytes


def report_capacity_preparation(preparation, *, rerun: str, stream, error_stream=None) -> bool:
    """Show measured space separately from removal and refuse unproved capacity."""
    error_stream = stream if error_stream is None else error_stream
    if preparation.cleanup is not None:
        _report_cleanup(preparation, stream, error_stream)
    if preparation.after.transfers:
        _report_need(preparation.after, stream)
    if not preparation.allowed:
        _refuse(preparation, rerun, error_stream)
    return preparation.allowed


def _report_cleanup(preparation, stream, error_stream) -> None:
    removed, errors, deferred = (preparation.cleanup[name] for name in ('bytes_removed', 'errors', 'deferred'))
    term.step('info', 'Cleanup',
              detail=f'removed {format_bytes(removed)} of file data' if removed else 'no file data removed', stream=stream)
    if errors:
        term.step('warn', 'Cleanup incomplete', detail=errors[0], stream=error_stream)
    if deferred:
        term.step('info', 'Cleanup deferred', stream=stream,
                  detail=f'{term.count(deferred, "item")} still protected or busy; {term.for_details("daecore status -v")}')
    before, after = preparation.before.free_disk_bytes, preparation.after.free_disk_bytes
    if before is not None and after is not None:
        term.step('info', 'Volume free space',
                  detail=f'{format_bytes(before)} before · {format_bytes(after)} after', stream=stream)


def _report_need(plan, stream) -> None:
    at_least = 'at least ' if plan.has_unknown_sizes else ''
    kept_at_least = 'at least ' if any(item.installed_bytes is None for item in plan.transfers) else ''
    free, kept = plan.free_disk_bytes, plan.known_installed_bytes
    after = f', {kept_at_least}{format_bytes(kept)} after' if kept else ''
    available = f'{format_bytes(free)} available' if free is not None else 'available space unknown'
    term.step('info', 'Disk space', stream=stream,
              detail=f'needs {at_least}{format_bytes(plan.known_required_disk_bytes)} while it works{after} · {available}')


def _refuse(preparation, rerun: str, stream) -> None:
    if preparation.sufficient is None:
        term.step('fail', 'Cannot establish disk capacity for model preparation',
                  detail='required sizes or available space are unknown; nothing was downloaded',
                  fix=f'check model storage with `daecore doctor -v`, then run `{rerun}`', stream=stream)
        return
    needed, free = preparation.after.known_required_disk_bytes, preparation.after.free_disk_bytes
    term.step('fail', 'Not enough disk space for model preparation',
              detail=(f'requires at least {format_bytes(needed)} but only {format_bytes(free)} is free; '
                      'nothing was downloaded'),
              fix=f'free {format_bytes(needed - free)} on the model volume, then run {rerun}', stream=stream)


_NAMES = {'embedder': 'the embedding model', 'reranker': 'the reranker'}


def model_name(role: str) -> str:
    """A model's name at the start of a row."""
    return _NAMES[role].removeprefix('the ').capitalize()


def prepare_or_refuse(config, *, rerun: str, stream, collect, capacity, require_mapping):
    """Prepare the models, or refuse before downloading when the work
    cannot fit; ``None`` after a refusal. The caller supplies the shared
    capacity preparation, its bound post-preparation model collection and
    the bound relevance-mapping check."""
    from daecore.inference.model_preparation import prepare_models

    if not report_capacity_preparation(capacity(), rerun=rerun, stream=stream):
        return None
    return prepare_models(
        config, observe=model_preparation_observer(rerun=rerun), collect=collect,
        require_mapping=require_mapping,
    )


def _is_terminal(stream) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def _waiting_note(refusal) -> str:
    """What a check waits for: for memory, with what is free against what the check needs."""
    from daecore.inference.failures import memory_kind
    from daecore.term.formatting import measured

    if not refusal.capacity_refused:
        return 'waiting for other model work'
    need, free = refusal.evidence.required_bytes, refusal.evidence.available_bytes
    figures = f' · {measured(free, need, unit="bytes")}' if need and free is not None else ''
    return f'waiting for free {memory_kind(refusal)}{figures}'


class _ModelRow:
    """One model's row while preparation works on it: its download, its test and each wait, then how it ended.

    Every change and the end take one lock, because the download reports from a thread of its own: a late report must
    not repaint a row that has ended."""

    def __init__(self, task, role: str, fix=None, *, next_work: str = 'Testing') -> None:
        self._task, self._role, self._name, self._fix = task, role, _NAMES[role], fix
        self._next_work = next_work
        self._outcome = None
        self._transfer: TransferState | None = None
        self._told_wait = self._ended = False
        self._lock = threading.RLock()

    def __call__(self, outcome) -> None:
        self._outcome = outcome

    def waiting(self, refusal) -> None:
        note = _waiting_note(refusal)
        with self._lock:
            self._task.become(f'Testing {self._name}', note)
        # Captured output shows no row until the check ends, so it gets one lasting line when the wait begins.
        if not self._told_wait and not _is_terminal(sys.stdout):
            term.step('info', note[:1].upper() + note[1:], persistent=True, stream=sys.stdout)
        self._told_wait = True

    def transfer(self, state: TransferState) -> None:
        with self._lock:
            if self._ended:
                return
            self._transfer = state
            if state.done >= state.total:
                self._task.become(f'{self._next_work} {self._name}')
            elif state.waiting and not state.fetched:
                self._task.become(f'Downloading {self._name}', state.waiting)
            else:
                self._task.become(f'Downloading {self._name}')
                # Beside a bar there is room for the cause only.
                cause = state.waiting.partition(',')[0]
                self._task.measure(state.done, state.total, unit='bytes', note=cause, remote=state.steady)

    def leave(self) -> None:
        """End the row with the bytes that arrived, if any did."""
        with self._lock:
            self._ended, state = True, self._transfer
            complete = state is not None and state.fetched and state.done >= state.total
            self._task.stop(label=f'{model_name(self._role)} downloaded', lasting=bool(complete),
                            detail=format_bytes(state.fetched) if complete else None)

    def end(self, failure: BaseException | None) -> None:
        with self._lock:
            self._ended = True
            if isinstance(failure, KeyboardInterrupt):
                self._task.stop('interrupted')
            else:
                self._stop(None if failure is not None else self._outcome)

    def _stop(self, outcome) -> None:
        from daecore.inference.model_preparation import PREPARE_DEGRADED, PREPARE_READY

        name, state = model_name(self._role), self._transfer
        if outcome is None:
            self._task.stop('fail', label=f'{name} not ready', detail='preparation did not complete')
        elif outcome.state == PREPARE_READY:
            fetched = f'{format_bytes(state.fetched)} downloaded' if state is not None and state.fetched else None
            self._task.stop(label=f'{name} ready', detail=fetched, lasting=fetched is not None)
        else:
            missing = state is not None and state.done < state.total
            problem = 'not used' if outcome.state == PREPARE_DEGRADED else 'not downloaded' if missing else 'not ready'
            self._task.stop('warn' if outcome.state == PREPARE_DEGRADED else 'fail', label=f'{name} {problem}',
                            detail=outcome.detail, path=outcome.path, fix=self._fix(outcome))


@contextlib.contextmanager
def show_download(role: str):
    """Show a model's download where its files are fetched ahead of its test. A failure is the caller's to tell."""
    with term.task(f'Checking {_NAMES[role]}', stream=sys.stdout) as task:
        row = _ModelRow(task, role, next_work='Checking')
        try:
            with observe_transfers(row.transfer):
                yield
        finally:
            row.leave()


def model_preparation_observer(*, rerun: str, fixes: bool = True):
    """A ``prepare_models`` observer: one live row per model that says whether it is downloading, waiting or being
    tested, and ends with the mark its outcome earned. A model that search can do without never ends as a failed one.
    An outcome with a remedy closes with a fix that ends in ``rerun``, the command that prepares the models again,
    unless ``fixes`` is false because the calling command closes with the fix."""

    def fix(outcome) -> str | None:
        return f'{outcome.remedy}, then run {rerun}' if fixes and outcome.remedy else None

    @contextlib.contextmanager
    def observe(role: str, _model: str):
        with term.task(f'Testing {_NAMES[role]}', stream=sys.stdout) as task:
            row = _ModelRow(task, role, fix)
            try:
                with observe_transfers(row.transfer):
                    yield row
            except BaseException as exc:
                # A display that fails here must not replace the preparation's own failure.
                with contextlib.suppress(Exception):
                    row.end(exc)
                raise
            row.end(None)

    return observe
