"""The full rebuild of the global index."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from daecore.config import Config
from daecore.inference import residency
from daecore.retrieval import embedders
from daecore.retrieval.build import residency as build_residency
from daecore.storage.index import connections, metadata, model_policy

LAST_INDEX_DURATION_MS_META = 'last_index_duration_ms'


def discard_generation(target: Path) -> None:
    """Best-effort removal of an uncommitted generation file + its sidecars."""
    for f in (target, Path(str(target) + '-wal'), Path(str(target) + '-shm')):
        try:
            f.unlink()
        except OSError:
            pass


def resolve_rebuild_source(index_path: str | Path) -> tuple[Path, bool]:
    """Resolve the served source for a rebuild and expose pointer repair state.

    Reads must fail closed when generations are activated but the pointer is
    unusable. Rebuilds are the recovery path, so they substitute the logical
    base while carrying an explicit flag that routing code uses to force the
    global repair path.
    """
    from daecore.storage.index import pointer

    base = Path(index_path)
    try:
        return pointer.resolve_index_path(base), False
    except pointer.GenerationActivationError:
        return base, True


def _plan_build_residency(config: Config, serving: Path, *, cold: bool, embedder_factory=None):
    """The residency decision and the build's embedder lease.

    Choose the cold profile when no populated index serves this root or when the operator requested a cold build.
    """
    build_class = (
        residency.BuildClass.COLD
        if cold or not existing_index_is_populated(str(serving))
        else residency.BuildClass.FULL
    )
    embedder_providers = embedders.embed_providers_for_model(
        getattr(config, 'embedder_model', None) or model_policy.EMBED_MODEL,
    )
    residency_decision = build_residency.residency_gate(
        config,
        build_class,
        embedder_providers=embedder_providers,
    )
    embed_lease = embedders.BuildEmbedderLease(
        model_id=config.embedder_model,
        providers=embedder_providers,
        cpu_batch_cap=residency_decision.batch_cap,
        embedder_factory=embedder_factory,
    )
    return residency_decision, embed_lease


def finish_global_build(config: Config, result: dict, *, started: float) -> None:
    """Stamp the duration of a successful foreground publication under the generation lease."""
    if 'publication_incomplete' not in result:
        duration_ms = (time.perf_counter() - started) * 1000
        result[LAST_INDEX_DURATION_MS_META] = duration_ms
        _record_last_index_duration(str(config.index_path), duration_ms)


def _record_last_index_duration(db_path: str, duration_ms: float) -> None:
    """Persist the last successful full-index duration as index metadata."""

    try:
        conn = connections.open_db(db_path)
        try:
            metadata.set_meta(conn, LAST_INDEX_DURATION_MS_META, f'{duration_ms:.3f}')
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - the duration is metadata; a failure is warned, never fatal
        from daecore.term import emit_line
        emit_line(
            f"  WARNING: could not record last index duration: {exc}",
            stream=sys.stderr,
        )


def existing_index_is_populated(db_path: str) -> bool:
    """RO probe: does an existing index file have ≥1 chunk row?

    The empty-rebuild guard must refuse to replace a populated serving
    generation. Treats corrupt/unreadable as "not populated" so a legitimate
    rebuild can replace a broken file.

    A live WAL is not that condition. The served generation carries one
    whenever a daemon is running, so the read takes the committed WAL
    snapshot; the forensic default would raise, the blanket except below would
    read that as "not populated", and the guard would silently stand down for
    the whole time a daemon is up. The same false answer picks a COLD build
    class over FULL.
    """
    p = Path(db_path)
    from daecore.storage.index.generations import index_exists
    from daecore.storage.index.pointer import GenerationActivationError
    try:
        if not index_exists(p):
            return False
    except GenerationActivationError:
        # Activated but pointerless: no generation can be served or read, so
        # for every consumer of this probe the installation holds no usable
        # index. Raising here would wedge the very rebuild that heals the
        # pointer (this probe sits on the build-class and fallback decisions),
        # and a leftover legacy base file is forbidden content that must not
        # count as populated either.
        return False
    try:
        ro_conn = connections.open_db_readonly(db_path, allow_wal=True, metadata_only=True)
        try:
            row = ro_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            if not row:
                return False
            return ro_conn.execute('SELECT 1 FROM chunks LIMIT 1').fetchone() is not None
        finally:
            ro_conn.close()
    except Exception:  # noqa: BLE001 — unreadable/corrupt is intentionally not populated
        return False
