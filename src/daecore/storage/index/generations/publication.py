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

import json
import time
from dataclasses import dataclass
from pathlib import Path

from daecore._atomic_file import publication_area
from daecore._durable_file import durable_replace
from daecore.storage.index.pointer import (
    _ACTIVATION_MARKER_SCHEMA,
    _POINTER_SCHEMA,
    GenerationActivationError,
    Pointer,
    _generation_activation_enabled,
    generation_activation_marker,
    pointer_path,
)


class IndexIntegrityError(RuntimeError):
    """A built index file failed SQLite's integrity verification."""


class PointerDurabilityError(RuntimeError):
    """The generation pointer could not be durably committed to storage.

    ``committed`` locates the failure against the pointer replacement — the
    commit point. ``False`` means the replacement was never attempted: the
    previously served pointer is intact and the built target is unreferenced,
    so a caller may discard it. ``True`` means the failure happened at or after
    the replacement attempt: the installed pointer may already name the target
    (a failed replace is ambiguous on filesystems that can apply the rename
    before reporting the failure, and a readback failure follows a replace
    that ran), so deleting the target could strand every reader on a dangling
    pointer that forbids base-file fallback. Callers gate cleanup on
    :func:`generation_may_be_referenced` rather than reading this directly.
    """

    def __init__(self, message: str, *, committed: bool = False) -> None:
        super().__init__(message)
        self.committed = committed


def generation_may_be_referenced(exc: BaseException) -> bool:
    """Whether a failed commit may have installed the pointer over its target.

    The discard gate for every builder that cleans up after a failed
    :func:`commit_generation`: when this returns ``True`` the activation
    pointer may (or does) already name the generation the builder produced, and
    unlinking that file would leave a dangling pointer whose every read fails
    closed — the built index would be destroyed AFTER becoming the served one.
    Any other exception is pre-commit by construction, so discarding the
    target is safe.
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
    """PRAGMA quick_check gate — raise IndexIntegrityError unless 'ok'.

    Build success is claimed only after the artifact itself verifies: the
    2026-07-07 corruption shipped behind an exit-0 refresh, so the exit code
    of the build is explicitly not trusted as the success signal.

    The default refuses uncheckpointed WAL data, which is right for a freshly
    built candidate no writer holds. Checking a generation that may be served
    needs ``allow_wal=True``: a running daemon keeps its WAL non-empty, so the
    default would answer "not verifiable" for its whole uptime.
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
    """Verify the built file, then install it with one durable pointer write.

    The pointer is staged in private owned work, flushed to stable
    storage, atomically renamed over the live pointer, and read back to confirm
    the committed bytes reached disk. On NTFS the rename is issued write-through,
    so a crash leaves the pointer either wholly the previous one or wholly the
    new one, never torn; filesystems that cannot honor a write-through rename
    get that ordering only to the extent they support it. A failure to durably
    stage the pointer aborts before the rename; a crash after the activation
    marker but before the pointer fails closed by design. The previous
    generation stays intact on disk for in-flight readers and one-cycle
    rollback.

    The rename is the commit point, and the exception contract encodes it:
    failures before the replacement attempt raise with ``committed=False``,
    failures at or after it with ``committed=True``. A post-replacement
    verification failure still raises — the operator must learn the pointer is
    suspect — but the pointer may already name ``built_path``, so callers
    consult :func:`generation_may_be_referenced` before discarding anything.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    # Function-scoped like every other import in this module: the crashpoint
    # boundaries below are inert instrumentation, and binding them lazily keeps
    # a test-only package off this module's import graph.
    from daecore.testing.crashpoints import crashpoint

    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    base = Path(base)
    name = built_path.name
    prefix = base.name + '.gen-'
    if not name.startswith(prefix):
        raise ValueError(f'{built_path} is not a generation of {base}')
    generation = int(name[len(prefix):])
    verification = verify_index_file(built_path, encryption_key=encryption_key)
    crashpoint('generation-verified-pre-marker')

    from daecore.storage.index.key import plain_sqlite_can_read

    if plain_sqlite_can_read(built_path):
        raise GenerationActivationError(
            f'generation {built_path} is plaintext; encrypted generations are mandatory'
        )

    # Publish the irreversible generations marker BEFORE the pointer. A crash
    # in this narrow window fails closed on restart instead of reopening a
    # stale base-file index. A subsequent retry can finish the pointer commit.
    _write_activation_marker(base)
    crashpoint('activation-marker-published')

    pp = pointer_path(base)
    payload = json.dumps({
        'schema': _POINTER_SCHEMA,
        'generation': generation,
        'filename': name,
        'created_at': time.time(),
    })
    data = payload.encode('utf-8')
    # Stage the pointer durably BEFORE the rename. A flush failure here (a full
    # or failing device) aborts publication rather than renaming a pointer whose
    # bytes may never reach disk: the activation marker already forbids base-file
    # fallback, so a half-published pointer must fail closed, not silently
    # install. The tmp is cleaned up so a retry starts from a clean slate.
    replacement_attempted = False
    try:
        with publication_area(pp).atomic_file() as staged:
            crashpoint('pointer-stage-open')
            staged.write(data)
            crashpoint('pointer-tmp-fsynced')
            # A filesystem may apply the rename before its flush fails. From
            # that attempt onward, callers must preserve the named generation.
            with staged.publication() as tmp:
                replacement_attempted = True
                durable_replace(tmp, pp)
    except OSError as exc:
        raise PointerDurabilityError(
            f'could not durably publish the generation pointer for {base}: {exc}',
            committed=replacement_attempted,
        ) from exc
    crashpoint('pointer-replace-mid')

    # Read the installed pointer back and confirm it holds the exact committed
    # bytes. On a filesystem that cannot honor the write-through rename this is
    # the last chance to catch a torn or unflushed pointer before it is trusted.
    # The replacement already ran, so from here every failure is committed:
    # loud, but forbidding the caller to destroy what the pointer may serve.
    try:
        installed = pp.read_bytes()
    except OSError as exc:
        raise PointerDurabilityError(
            f'could not read back the generation pointer at {pp}: {exc}',
            committed=True,
        ) from exc
    if installed != data:
        raise PointerDurabilityError(
            f'generation pointer at {pp} did not read back the committed bytes',
            committed=True,
        )
    created_at = time.time()
    if verification.payloads_verified:
        import logging

        from daecore.storage.index.diagnostics import mark_replacement

        try:
            for outcome in mark_replacement(base, generation=generation, schema_version=int(verification.schema_version)):
                logging.getLogger(__name__).warning('Index diagnostics retained: %s', outcome.reason)
        except Exception as exc:  # noqa: BLE001 - receipt failure cannot undo an already verified publication
            logging.getLogger(__name__).warning('Index diagnostic replacement evidence was not saved; data retained: %s', exc)
    return Pointer(generation=generation, path=built_path, created_at=created_at)


def _write_activation_marker(base: Path) -> None:
    marker = generation_activation_marker(base)
    if _generation_activation_enabled(base):
        return
    payload = json.dumps({
        'schema': _ACTIVATION_MARKER_SCHEMA,
        'activated_at': time.time(),
    }, sort_keys=True)
    with publication_area(marker).atomic_file() as staged:
        staged.write(payload.encode('utf-8'))
        with staged.publication() as temp:
            durable_replace(temp, marker)
