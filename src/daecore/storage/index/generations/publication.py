"""Check a built index and serve it from now on, with one atomic change of the pointer.

A build never replaces the served file. SQLite pairs the ``-wal`` and ``-shm``
files with a database by NAME: after a rename over ``index.db`` while another
process holds the old database open, the next open pairs the NEW database with
the STALE files beside it and replays foreign frames into it ("database disk
image is malformed", with no error at the swap). Each generation has a name of
its own, so its side files can never meet another database.

The first commit publishes an irreversible activation marker before the
pointer; ``storage.index.pointer`` applies the fail-closed rule it sets.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from daecore._atomic_file import publication_area
from daecore.file_replace import durable_replace, read_while_replaced
from daecore.operation_files.publication import staged_file
from daecore.storage.index.pointer import (
    GenerationActivationError,
    Pointer,
    encode_activation,
    encode_pointer,
    generation_activation_marker,
    is_activated,
    pointer_path,
)


class IndexIntegrityError(RuntimeError):
    """A built index file failed SQLite's integrity verification."""


class PointerDurabilityError(RuntimeError):
    """The generation pointer could not be durably committed to storage.

    ``committed`` says on which side of the replacement, the commit point, it
    failed. ``False``: the replacement was never attempted, so the served
    pointer is intact and a caller may discard the built target. ``True``: it
    failed at or after the attempt, and the pointer may already name the target,
    because a filesystem can apply a rename and then report a failure. Callers
    ask :func:`generation_may_be_referenced` instead of reading this.
    """

    def __init__(self, message: str, *, committed: bool = False) -> None:
        super().__init__(message)
        self.committed = committed


def generation_may_be_referenced(exc: BaseException) -> bool:
    """Whether a failed :func:`commit_generation` may have installed the pointer over its target.

    Every builder asks this before it discards what it built: removing a file
    that the pointer names would destroy the index after it became the served
    one. Any other exception comes before the commit point.
    """
    return isinstance(exc, PointerDurabilityError) and exc.committed


@dataclass(frozen=True)
class IndexVerification:
    """The exact scope established by an index integrity check."""

    schema_version: str | None
    payloads_verified: bool


def verify_index_file(
    path: str | Path,
    *,
    encryption_key: bytes | None = None,
    allow_wal: bool = False,
) -> IndexVerification:
    """Raise IndexIntegrityError unless SQLite's quick check and the payload check pass.

    A build counts as successful only once the file itself verifies: a damaged
    index once shipped behind a refresh that exited 0.

    Uncheckpointed WAL data is refused, which is right for a fresh candidate
    that no writer holds. Checking a generation that may be served needs
    ``allow_wal=True``, because a running service keeps its WAL non-empty.
    """
    from daecore.security.key_material import KeyMaterialUnavailableError
    from daecore.storage.index.key import IndexKeyUnavailable

    try:
        from daecore.storage.index import connections, metadata, schema

        conn = connections.open_db_readonly(
            path, encryption_key=encryption_key, allow_wal=allow_wal,
        )
        try:
            row = conn.execute('PRAGMA quick_check').fetchone()
            version = metadata.get_meta(conn, 'schema_version')
            payloads_verified = version == str(schema.SCHEMA_VERSION)
            if payloads_verified:
                from daecore.storage.index.payloads import verify_payloads

                verify_payloads(conn)
        finally:
            conn.close()
    except (IndexKeyUnavailable, KeyMaterialUnavailableError):
        # Key resolution failing is an environmental condition, not evidence
        # about the artifact. Wrapping it as corruption would make callers
        # delete a legitimately-built generation over a transient keystore
        # hiccup; let it surface as the key-availability problem it is.
        raise
    except Exception as e:
        raise IndexIntegrityError(
            f'index verification could not run on {path}: {e}'
        ) from e
    verdict = str(row[0]) if row else '(no result)'
    if verdict != 'ok':
        raise IndexIntegrityError(
            f'index at {path} failed PRAGMA quick_check: {verdict}'
        )
    return IndexVerification(version, payloads_verified)


def commit_generation(
    base: str | Path,
    built_path: Path,
    *,
    encryption_key: bytes | None = None,
) -> Pointer:
    """Verify the built file, then serve it from now on with one durable replacement of the pointer.

    A crash leaves the pointer wholly old or wholly new, as far as the
    filesystem honors a write-through rename. One between the marker and the
    pointer fails closed by design. The previous generation stays on disk for
    readers that have it open.

    The replacement is the commit point: a failure before it raises with
    ``committed=False``, one at or after it with ``committed=True``. The latter
    still raises, because the operator must learn that the pointer is suspect,
    but the pointer may already name ``built_path``, so callers consult
    :func:`generation_may_be_referenced` before they discard anything.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.storage.index.key import plain_sqlite_can_read
    from daecore.testing.crashpoints import crashpoint

    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    base = Path(base)
    prefix = base.name + '.gen-'
    if not built_path.name.startswith(prefix):
        raise ValueError(f'{built_path} is not a generation of {base}')
    generation = int(built_path.name.removeprefix(prefix))
    verification = verify_index_file(built_path, encryption_key=encryption_key)
    crashpoint('generation-verified-pre-marker')
    if plain_sqlite_can_read(built_path):
        raise GenerationActivationError(
            f'generation {built_path} is plaintext; encrypted generations are mandatory'
        )

    # Publish the irreversible generations marker BEFORE the pointer. A crash
    # in this narrow window fails closed on restart instead of reopening a
    # stale base-file index. A subsequent retry can finish the pointer commit.
    if not is_activated(base):
        marker = generation_activation_marker(base)
        with staged_file(publication_area(marker)) as staged:
            staged.write(encode_activation(time.time()))
            with staged.publication() as temp:
                durable_replace(temp, marker)
    crashpoint('activation-marker-published')

    selected = Pointer(generation=generation, path=built_path, created_at=time.time())
    _install(base, selected)
    if verification.payloads_verified:
        _record_replacement(base, generation, int(verification.schema_version))
    return selected


def _install(base: Path, selected: Pointer) -> None:
    """Replace the pointer once its new bytes are on the disk, and read them back."""
    from daecore.testing.crashpoints import crashpoint

    path, data = pointer_path(base), encode_pointer(selected)
    # A flush failure here (a full or failing device) aborts publication rather
    # than renaming a pointer whose bytes may never reach disk: the activation
    # marker already forbids base-file fallback, so a half-published pointer
    # must fail closed, not silently install.
    replacement_attempted = False
    try:
        with staged_file(publication_area(path)) as staged:
            crashpoint('pointer-stage-open')
            staged.write(data)
            crashpoint('pointer-tmp-fsynced')
            # A filesystem may apply the rename before its flush fails. From
            # that attempt onward, callers must preserve the named generation.
            with staged.publication() as tmp:
                replacement_attempted = True
                durable_replace(tmp, path)
    except OSError as exc:
        raise PointerDurabilityError(
            f'could not durably publish the generation pointer for {base}: {exc}',
            committed=replacement_attempted,
        ) from exc
    crashpoint('pointer-replace-mid')

    # On a filesystem that cannot honor the write-through rename this is the
    # last chance to catch a torn or unflushed pointer before it is trusted.
    # The replacement already ran, so from here every failure is committed:
    # loud, but forbidding the caller to destroy what the pointer may serve.
    try:
        installed = read_while_replaced(path)
    except OSError as exc:
        raise PointerDurabilityError(
            f'could not read back the generation pointer at {path}: {exc}',
            committed=True,
        ) from exc
    if installed != data:
        raise PointerDurabilityError(
            f'generation pointer at {path} did not read back the committed bytes',
            committed=True,
        )


def _record_replacement(base: Path, generation: int, schema_version: int) -> None:
    """Note that a verified index replaced the rejected ones kept for diagnosis, so that their time can run out."""
    from daecore.storage.index.diagnostics import mark_replacement

    log = logging.getLogger(__name__)
    try:
        for outcome in mark_replacement(base, generation=generation, schema_version=schema_version):
            log.warning('Index diagnostics retained: %s', outcome.reason)
    except Exception as exc:  # noqa: BLE001 - receipt failure cannot undo an already verified publication
        log.warning('Index diagnostic replacement evidence was not saved; data retained: %s', exc)
