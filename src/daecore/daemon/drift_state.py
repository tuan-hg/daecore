"""Boot-time drift snapshot — the pure-detection record for auto-convergence.

The daemon boot pass and the CLI dispatch preamble both record what the
installed package expects versus what the on-disk artifacts carry, into
``<home>/drift-state.json``. Detection is deliberately split from execution:
this module only reads cheap fingerprints and persists the snapshot; running
the reconciliations the snapshot implies is a separate, daemon-owned concern.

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
from datetime import UTC, datetime, timedelta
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
    known-mismatched — matching the reconcile planner's convention that a
    ``None`` anchor always re-fires its rule. ``axes_probed`` names which axes
    this pass actually read; ``drifted_rules`` names the reconcile rules whose
    stored anchor no longer matches the installed package (the detection
    result). ``seed_drift`` carries an externally-newer pipx seed when
    detected.

    The snapshot is detection-only: every field is recomputed from scratch on
    each pass, so its many writers (the daemon boot pass and every throttled
    CLI preamble) can safely last-write-wins. The reconciliation lifecycle's
    accumulating retry/backoff state lives in a SEPARATE single-writer file
    (:func:`rule_failures_path`) the convergence executor owns under
    ``reconcile.lock`` — keeping it here would let an idempotent detection
    write clobber a pending failure record.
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
    contract); running the reconciliations the snapshot implies is a separate,
    daemon-owned step.
    """
    from daecore.cli.reconcile_commands import (
        _eligible_rules,
        _index_fingerprints,
        _package_fingerprints,
        _resolve_classifier_fingerprint,
        _store_classifier_version,
    )
    from daecore.cli.update_reconcile import plan_reconciliations
    from daecore.daemon.auto_update import detect_seed_drift

    eligible = _eligible_rules(config)
    if not include_store_axis:
        # The classifier rule's subject is the store, which this pass must not
        # open — assess only the index-subject rules here.
        eligible = tuple(rule for rule in eligible if rule.subject == 'index')

    seed = detect_seed_drift(environ)
    if not eligible and seed is None:
        # Nothing installed to have drifted and no external seed — writing a
        # snapshot would provision the very entries the zero-state gate forbids.
        return None

    index_axes, index_classifier, has_index = _index_fingerprints(config)
    axes: dict[str, str | None] = dict(index_axes)
    probed = ['schema_version', 'embedder_model']
    if include_store_axis:
        store_classifier = _store_classifier_version(config)
        axes['classifier_version'] = _resolve_classifier_fingerprint(
            index_classifier, store_classifier, has_index,
        )
        probed.append('classifier_version')

    package = _package_fingerprints(eligible, config)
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
            # write loudly here — the convergence executor independently treats a
            # MISSING snapshot as unknown (not clean) and re-plans, so detection
            # still converges; this event keeps the failed persist from reading as
            # a silently-successful detection.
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


# --- Durable per-rule retry/backoff state (reconciliation lifecycle) ---------
#
# The convergence executor records a failed auto-reconcile rule as
# ``{rule: {attempts, last_error, next_eligible_at}}`` so a transient failure
# retries with exponential backoff across boots, and a rule that keeps failing
# surfaces (a doctor FAIL) and stops auto-firing until an operator reconcile
# clears it. This map is persisted in its OWN file, not the drift snapshot:
# the snapshot is idempotent detection with many writers (last-write-wins),
# whereas this is accumulating state with exactly ONE writer — the executor,
# under ``reconcile.lock``. Co-locating them would let a detection write
# clobber a pending failure record. The mutators below are pure dict
# transforms; the executor reads-then-writes the file around them.

RECONCILE_FAILURES_FILENAME = "reconcile-failures.json"
RULE_FAILURE_ATTEMPTS_CAP = 3
_BACKOFF_BASE_SEC = 60.0
_BACKOFF_CAP_SEC = 24 * 60 * 60.0  # 24h


def rule_failures_path(home_dir: Path | None = None) -> Path:
    """Path of the retry-state file under the resolved home.

    Never created here — only :func:`write_rule_failures` materialises it, so
    a home that never recorded a reconcile failure has no file and
    :func:`read_rule_failures` reads that as "no pending failures".
    """
    return (home_dir or home()) / RECONCILE_FAILURES_FILENAME


def read_rule_failures(path: Path | None = None) -> dict[str, dict]:
    """Read the retry-state map, tolerant of absence and corruption.

    Returns ``{}`` when the file does not exist or cannot be parsed into a
    dict: the executor treats a missing/garbage record as "nothing backing
    off", and the next write overwrites it. Only entries whose value is itself
    a dict are kept, so a partially-corrupt file degrades to its valid rows.
    """
    target = path or rule_failures_path()
    try:
        raw = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def write_rule_failures(
    rule_failures: dict[str, dict], path: Path | None = None,
) -> bool:
    """Atomically write the retry-state map under an EXISTING home.

    Returns ``True`` when written, ``False`` when skipped or failed. Like
    :func:`write_snapshot`, the home is never created here — a missing home
    means nothing is installed to have failed a reconcile, so writing would
    provision the very entries the zero-state gate forbids. An EMPTY map still
    writes (``{}``) so clearing the last failure durably erases the backoff.
    The write is temp-file + :func:`os.replace` so a concurrent reader (doctor,
    a status probe) never observes a half-written file.
    """
    target = path or rule_failures_path()
    parent = target.parent
    if not parent.exists():
        return False
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONTROL_PLANE, Effect.MUTATE)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(
            json.dumps(rule_failures, indent=2, sort_keys=True) + "\n",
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


def next_backoff_seconds(attempts: int, *, base: float = _BACKOFF_BASE_SEC,
                         cap: float = _BACKOFF_CAP_SEC) -> float:
    """Exponential backoff ``base * 2**(attempts-1)`` capped at ``cap``."""
    if attempts <= 0:
        return 0.0
    return min(base * (2 ** (attempts - 1)), cap)


def record_rule_failure(
    rule_failures: dict[str, dict], rule: str, error: object, *, now_iso: str,
    base: float = _BACKOFF_BASE_SEC, cap: float = _BACKOFF_CAP_SEC,
) -> dict[str, dict]:
    """Return ``rule_failures`` with one more recorded failure for ``rule``.

    Increments the attempt count, stores the error, and schedules
    ``next_eligible_at`` a backoff interval out. Pure: the input is not mutated.
    """
    prev = rule_failures.get(rule) or {}
    attempts = int(prev.get('attempts', 0)) + 1
    try:
        base_time = datetime.fromisoformat(now_iso)
    except ValueError:
        base_time = datetime.now(UTC)
    next_at = (base_time + timedelta(
        seconds=next_backoff_seconds(attempts, base=base, cap=cap),
    )).isoformat()
    updated = dict(rule_failures)
    updated[rule] = {
        'attempts': attempts,
        'last_error': str(error),
        'next_eligible_at': next_at,
    }
    return updated


def clear_rule_failure(rule_failures: dict[str, dict], rule: str) -> dict[str, dict]:
    """Return ``rule_failures`` without ``rule`` (it reconciled cleanly)."""
    if rule not in rule_failures:
        return rule_failures
    updated = dict(rule_failures)
    del updated[rule]
    return updated


def rule_is_eligible(
    rule_failures: dict[str, dict], rule: str, *,
    attempts_cap: int = RULE_FAILURE_ATTEMPTS_CAP,
) -> bool:
    """False while ``rule`` is backing off or has exhausted its retry cap.

    A rule with no failure record is eligible. One past its ``next_eligible_at``
    is eligible again (backoff elapsed). One at/over ``attempts_cap`` is NOT —
    it needs an operator ``reconcile`` to clear the record first.
    """
    rec = rule_failures.get(rule)
    if not rec:
        return True
    if int(rec.get('attempts', 0)) >= attempts_cap:
        return False
    next_at = rec.get('next_eligible_at')
    if not next_at:
        return True
    try:
        deadline = datetime.fromisoformat(next_at)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=UTC)
        return datetime.now(UTC) >= deadline
    except (TypeError, ValueError):
        return True
