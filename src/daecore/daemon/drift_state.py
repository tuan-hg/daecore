"""Boot-time drift snapshot — the pure-detection record for package drift.

The daemon boot pass and the CLI dispatch preamble both record what the
installed package expects versus what the on-disk artifacts carry, into
``<home>/drift-state.json``. Detection is read-only: this module reads cheap
fingerprints through :mod:`daecore.reconcile` and persists the snapshot.
Converging the drift it records belongs to the explicit owner commands the
plan names, driven by `daecore update`.

The snapshot names which axes it actually probed. The CLI preamble records
only the index axes (schema, embedder) — pure reads that never open the
encrypted store — while the daemon records the full set including the
classifier axis, which requires unsealing the store the preamble must not
touch on every invocation. ``axes_probed`` keeps an index-only snapshot from
being read as a daemon snapshot that also cleared the classifier axis.

Persistence never creates the home: the snapshot is only meaningful when an
index or store already exists to have drifted, and those live under the home,
so a fresh/uninstalled home is left with zero entries.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from daecore.paths import home

DRIFT_STATE_FILENAME = "drift-state.json"
SNAPSHOT_SCHEMA_VERSION = 1


def drift_state_path(home_dir: Path | None = None) -> Path:
    """Path of the snapshot file under the resolved home.

    Never created here — writing the snapshot is the only thing that
    materialises it, so a home that never ran a detection pass has no file
    and :func:`read_snapshot` reads that as "no snapshot yet".
    """
    return (home_dir or home()) / DRIFT_STATE_FILENAME


@dataclass(frozen=True)
class DriftSnapshot:
    """What one detection pass observed.

    ``axes`` maps each probed fingerprint (``schema_version``,
    ``embedder_model``, and ``classifier_version`` when the store axis was
    probed) to the stored value, or ``None`` when the anchor is absent or
    known-mismatched — matching the drift planner's convention that a
    ``None`` anchor always re-fires its rule. ``axes_probed`` names which axes
    this pass actually read; ``drifted_rules`` names the migration rules whose
    stored anchor no longer matches the installed package (the detection
    result). ``seed_drift`` carries an externally-newer pipx seed when
    detected.

    The snapshot is detection-only: every field is recomputed from scratch on
    each pass, so its many writers (the daemon boot pass and every throttled
    CLI preamble) can safely last-write-wins.
    """

    captured_at: str
    source: str  # 'daemon' | 'cli'
    axes: dict[str, str | None] = field(default_factory=dict)
    axes_probed: tuple[str, ...] = ()
    drifted_rules: tuple[str, ...] = ()
    seed_drift: dict[str, str] | None = None
    schema_version: int = SNAPSHOT_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "captured_at": self.captured_at,
            "source": self.source,
            "axes": dict(self.axes),
            "axes_probed": list(self.axes_probed),
            "drifted_rules": list(self.drifted_rules),
            "seed_drift": self.seed_drift,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DriftSnapshot:
        return cls(
            captured_at=data["captured_at"],
            source=data.get("source", "unknown"),
            axes=dict(data.get("axes") or {}),
            axes_probed=tuple(data.get("axes_probed") or ()),
            drifted_rules=tuple(data.get("drifted_rules") or ()),
            seed_drift=data.get("seed_drift"),
            schema_version=int(data.get("schema_version", SNAPSHOT_SCHEMA_VERSION)),
        )


def read_snapshot(path: Path | None = None) -> DriftSnapshot | None:
    """Read the snapshot, tolerant of absence and corruption.

    Returns ``None`` when the file does not exist (no pass has run) or cannot
    be parsed into a known-shape snapshot: detection is best-effort and a
    malformed snapshot must never crash a boot or a CLI command; the next
    pass overwrites it.
    """
    target = path or drift_state_path()
    try:
        raw = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict) or "captured_at" not in data:
        return None
    try:
        return DriftSnapshot.from_dict(data)
    except (KeyError, TypeError, ValueError):
        return None


def write_snapshot(snapshot: DriftSnapshot, path: Path | None = None) -> bool:
    """Atomically write the snapshot under an EXISTING home.

    Returns ``True`` when written, ``False`` when skipped or failed. The home
    is never created here: a missing home means nothing is installed to have
    drifted, so writing would provision the very entries the zero-state gate
    forbids. The write is temp-file + :func:`os.replace` so a concurrent
    reader (the daemon boot pass and a CLI preamble can race) never observes a
    half-written file.
    """
    target = path or drift_state_path()
    parent = target.parent
    if not parent.exists():
        return False
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONTROL_PLANE, Effect.MUTATE)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(
            json.dumps(snapshot.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, target)
        return True
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


def _emit_drift_event(source: str, drifted_rules, seed) -> None:
    """Record a detected drift to daemon_events.jsonl — best-effort."""
    try:
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(
            'reconcile.drift_detected',
            'info',
            source=source,
            drifted_rules=list(drifted_rules),
            seed_newer_version=(seed.seed_version if seed is not None else None),
        )
    except Exception:  # noqa: BLE001 — detection must survive a log-write hiccup
        pass


def _emit_snapshot_write_failed(source: str, drifted_rules, seed) -> None:
    """Record that a drift-bearing snapshot could not be persisted — best-effort.

    Fires ONLY when a pass detected real drift (or a seed) AND the snapshot
    write failed: a zero-drift snapshot that fails to persist loses nothing, so
    it stays silent. This names the actual harm — detected drift whose on-disk
    record every downstream consumer reads was lost.
    """
    try:
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(
            'reconcile.snapshot_write_failed',
            'error',
            source=source,
            drifted_rules=list(drifted_rules),
            seed_newer_version=(seed.seed_version if seed is not None else None),
        )
    except Exception:  # noqa: BLE001 — detection must survive a log-write hiccup
        pass


def capture(
    config,
    *,
    source: str,
    include_store_axis: bool,
    environ: dict | None = None,
    path: Path | None = None,
) -> DriftSnapshot | None:
    """Run one detection pass and persist its snapshot.

    ``include_store_axis`` gates the classifier axis: the daemon boot pass
    passes ``True`` (full three-axis), the CLI dispatch preamble ``False``
    (index axes only — reading the classifier would unseal the encrypted store
    on every command). With the store axis off, only index-subject rules are
    assessed; the classifier rule is left to the daemon.

    Returns the snapshot that was written, or ``None`` when nothing is
    installed to have drifted (no eligible rule and no seed drift) — in which
    case nothing is written, so a fresh home keeps zero entries.

    Detection only. The cross-package readers are imported lazily so this
    module's module-level imports stay leaf-only (the package-layering
    contract); converging the drift the snapshot records belongs to the
    explicit owner commands the plan names.
    """
    from daecore.daemon.update import detect_seed_drift
    from daecore.reconcile import (
        RECONCILE_RULES,
        eligible_rules,
        index_fingerprints,
        package_fingerprints,
        plan_reconciliations,
        resolve_classifier_fingerprint,
        store_classifier_version,
    )

    if include_store_axis:
        eligible = eligible_rules(config)
    else:
        # The classifier rule's subject is the store, which this pass must not
        # open: eligibility for a store rule opens it, so only the
        # index-subject rules are offered for assessment here.
        eligible = eligible_rules(
            config, tuple(rule for rule in RECONCILE_RULES if rule.subject == 'index'),
        )

    seed = detect_seed_drift(environ)
    if not eligible and seed is None:
        # Nothing installed to have drifted and no external seed — writing a
        # snapshot would provision the very entries the zero-state gate forbids.
        return None

    index_axes, index_classifier, has_index = index_fingerprints(config)
    axes: dict[str, str | None] = dict(index_axes)
    probed = ['schema_version', 'embedder_model']
    if include_store_axis:
        store_classifier = store_classifier_version(config)
        axes['classifier_version'] = resolve_classifier_fingerprint(
            index_classifier, store_classifier, has_index,
        )
        probed.append('classifier_version')

    package = package_fingerprints(eligible, config)
    drifted = plan_reconciliations(axes, package, rules=eligible)

    snapshot = DriftSnapshot(
        captured_at=_utcnow_iso(),
        source=source,
        axes=axes,
        axes_probed=tuple(probed),
        drifted_rules=tuple(rule.name for rule in drifted),
        seed_drift=(
            {'seed_version': seed.seed_version, 'active_version': seed.active_version}
            if seed is not None else None
        ),
    )
    persisted = write_snapshot(snapshot, path)
    if snapshot.drifted_rules or seed is not None:
        _emit_drift_event(source, snapshot.drifted_rules, seed)
        if not persisted:
            # The snapshot carried real drift but could not be persisted (a
            # temp-file os.replace over a reader-held file can fail on Windows).
            # Downstream consumers read the snapshot from disk, so record the lost
            # write loudly here — the daemon surfacing pass independently treats a
            # MISSING snapshot as unknown (not clean) and re-plans live, so the
            # drift is still reported; this event keeps the failed persist from
            # reading as a silently-successful detection.
            _emit_snapshot_write_failed(source, snapshot.drifted_rules, seed)
    return snapshot


_CLI_DRIFT_MIN_INTERVAL_SEC = 600.0


def _is_fresh(captured_at: str, interval_sec: float) -> bool:
    try:
        ts = datetime.fromisoformat(captured_at)
    except ValueError:
        return False
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return (datetime.now(UTC) - ts).total_seconds() < interval_sec


def capture_cli_preamble(
    config,
    *,
    environ: dict | None = None,
    path: Path | None = None,
    min_interval_sec: float = _CLI_DRIFT_MIN_INTERVAL_SEC,
) -> DriftSnapshot | None:
    """Watermark-gated index-only capture for the CLI dispatch preamble.

    Reads the existing snapshot first (a tiny file) and skips the heavier index
    reads when one was written within ``min_interval_sec`` — every command must
    stay cheap, and drift only changes on a package/install event. Returns the
    existing (fresh) snapshot, the newly written one, or ``None`` when nothing
    is installed to have drifted.
    """
    existing = read_snapshot(path)
    if existing is not None and _is_fresh(existing.captured_at, min_interval_sec):
        return existing
    return capture(
        config, source='cli', include_store_axis=False, environ=environ, path=path,
    )
