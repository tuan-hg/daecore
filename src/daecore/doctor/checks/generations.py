"""Index-generation health checks.

The corpus index is served side-by-side: each build writes a fresh
``index.db.gen-NNNN`` and installs it by atomically rewriting a tiny pointer
file (see :mod:`daecore.storage.index_generations`). That scheme closes the
stale-sidecar corruption class, but it introduces states an operator could
previously observe only by listing the index directory by hand:

  - ``index-generation``       — one row composed from three probes sharing
    the pointer resolution: which generation is served (including the
    fail-closed state where generations are activated but the pointer no
    longer resolves), the served generation's own SQLite verdict, and
    whether its publication actually completed or was interrupted after
    the pointer flip.
  - ``generation-artifacts``   — reclaimable residue: superseded generations
    beyond retention, the retired legacy file, sidecars orphaned from their
    database, and quarantined build candidates held for forensics.

Every row is a pure read of already-persisted state and tolerant by
construction: an unexpected read error degrades to SKIP with the reason
rather than aborting the doctor run.
"""

from __future__ import annotations

import time
from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding, coarse_age, doctor_status_rank
from daecore.storage.index_generations import (
    DEFAULT_KEEP,
    GenerationActivationError,
    GenerationSnapshot,
    IndexIntegrityError,
    capture_generation_snapshot,
    generation_activation_marker,
    numeric_generations,
    orphaned_generation_sidecars,
    pointer_path,
    verify_index_file,
)

# Terminal publication phase written by post-flip reconciliation. Any other
# recorded phase on a SERVED generation means publication was interrupted.
_PUBLICATION_COMPLETE = 'complete'
_PUBLICATION_TABLE = 'build_publication'
_QUARANTINE_MARKER = '.quarantined-'


def _index_base(config) -> Path:
    """The LOGICAL index base, never doctor's resolved-generation pin.

    Every generation artifact — the pointer, the activation marker, the
    generation files themselves — is named relative to the base. Doctor pins
    ``index_path`` to the RESOLVED generation file for the run, so a check that
    read ``config.index_path`` would search beside ``index.db.gen-0007`` and
    conclude the installation is pre-generational.
    """
    return Path(getattr(config, '_doctor_index_base', config.index_path))


def _quarantined_stamps(base: Path) -> list[int]:
    """Nanosecond stamps of quarantined candidate DATABASES.

    A quarantine moves the database AND its ``-wal`` / ``-shm`` sidecars under
    one ``.quarantined-<ns>`` stem, so counting file names would report three
    candidates where one was rejected. Only the bare stem counts.
    """
    out: list[int] = []
    pattern = f'{base.name}.gen-*{_QUARANTINE_MARKER}*'
    for candidate in base.parent.glob(pattern):
        _head, _sep, tail = candidate.name.rpartition(_QUARANTINE_MARKER)
        if tail.isdigit():
            out.append(int(tail))
    return out


def _uncheckpointed_wal(path: Path) -> bool:
    """Whether *path* carries WAL data the evidence-only prober will refuse.

    Mirrors the exact predicate in ``storage.open_db_readonly``. Verification
    opens the generation ``immutable``, which cannot see uncheckpointed frames,
    so the prober refuses rather than reading a partial picture. That refusal
    arrives wrapped as an integrity error, and it must never be reported as
    corruption — it says nothing about the artifact's bytes.
    """
    try:
        wal = Path(f'{path}-wal')
        return wal.exists() and bool(wal.stat().st_size)
    except OSError:
        return False


def _snapshot(config) -> GenerationSnapshot:
    pinned = getattr(config, '_doctor_index_snapshot', None)
    if isinstance(pinned, GenerationSnapshot):
        return pinned
    return capture_generation_snapshot(_index_base(config))


def _generation_pointer_finding(
    config, snapshot: GenerationSnapshot,
) -> DoctorFinding:
    """Which generation is served, and whether the pointer still resolves.

    Outcomes:
      - FAIL — generations are activated but the pointer is missing, malformed,
        or names a generation that is gone. This is the FAIL-CLOSED state: the
        activation marker permanently forbids falling back to the legacy file,
        so every read refuses to serve until a verified rebuild reinstalls a
        pointer. The message names that rebuild.
      - FAIL — a pointer exists but does not resolve, with no activation marker.
        ``read_pointer`` reports this as the pre-generational ``None`` (legacy
        fallback is still permitted without the marker), which is
        indistinguishable from "nothing built yet" unless the pointer file
        itself is observed.
      - OK   — a pointer resolves; the message names the served generation.
      - OK   — no pointer and no marker: a fresh or pre-generational
        installation, which is a normal state and not an operator problem.
    """
    base = _index_base(config)
    if snapshot.generation is not None:
        return DoctorFinding(
            'index-generation', 'OK', f'serving generation {snapshot.generation}',
        )
    try:
        stray_pointer = pointer_path(base).exists()
    except OSError as exc:
        return DoctorFinding(
            'index-generation',
            'SKIP',
            f'the generation pointer could not be read: {type(exc).__name__}',
            detail=f'{type(exc).__name__}: {exc}',
        )
    if stray_pointer:
        return DoctorFinding(
            'index-generation',
            'FAIL',
            'a generation pointer is present but does not resolve to a '
            'generation on disk; run `daecore refresh` to rebuild the index '
            'and reinstall the pointer',
        )
    return DoctorFinding(
        'index-generation', 'OK', 'no generation published yet',
    )


def _check_generation_artifacts(config) -> DoctorFinding:
    """Reclaimable residue around the served generation.

    Current + one predecessor is the STEADY STATE (the predecessor is the
    instant-rollback artifact and keeps serving readers that opened it just
    before a flip), so retention is only exceeded beyond ``DEFAULT_KEEP``.
    Every arm is advisory: these files are reclaimed on the next prune, and
    quarantined candidates are deliberately retained as forensic evidence.
    """
    try:
        snapshot = _snapshot(config)
    except GenerationActivationError:
        return DoctorFinding(
            'generation-artifacts',
            'SKIP',
            'the generation pointer is unusable, so retention has no anchor '
            'until it is healed',
        )
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'generation-artifacts',
            'SKIP',
            f'generation files could not be listed: {type(exc).__name__}',
            detail=f'{type(exc).__name__}: {exc}',
        )
    base = _index_base(config)

    try:
        generations = numeric_generations(base)
        legacy_present = generation_activation_marker(base).exists() and base.exists()
        sidecars = orphaned_generation_sidecars(base)
        quarantined = _quarantined_stamps(base)
    except OSError as exc:
        return DoctorFinding(
            'generation-artifacts',
            'SKIP',
            f'generation files could not be listed: {type(exc).__name__}',
            detail=f'{type(exc).__name__}: {exc}',
        )

    survivors = {
        number for number, _path in sorted(generations, reverse=True)[:max(DEFAULT_KEEP, 1)]
    }
    if snapshot.generation is not None:
        survivors.add(snapshot.generation)
    superseded = [number for number, _path in generations if number not in survivors]

    problems: list[str] = []
    if legacy_present:
        problems.append(
            'the legacy pre-generation index file is still on disk'
        )
    if superseded:
        problems.append(
            f'{len(superseded)} superseded generation(s) beyond retention'
        )
    if sidecars:
        problems.append(
            f'{len(sidecars)} orphaned sidecar(s) with no generation file'
        )
    if quarantined:
        newest = coarse_age(time.time() - (max(quarantined) / 1_000_000_000))
        problems.append(
            f'{len(quarantined)} quarantined build candidate(s), newest {newest} old'
        )

    if problems:
        # INFO, not WARN: the row's own prose says the system self-reclaims
        # (next prune) and the remediation is advisory-only — a status that
        # demands attention for a self-resolving state is a permanent nag.
        return DoctorFinding(
            'generation-artifacts',
            'INFO',
            '; '.join(problems)
            + ' — superseded files are reclaimed by the next prune, and '
            'quarantined candidates are kept as evidence until the janitor '
            'retires them',
        )
    return DoctorFinding(
        'generation-artifacts',
        'OK',
        f'{len(generations)} generation(s) on disk, no reclaimable residue',
    )


def _generation_integrity_finding(
    config, snapshot: GenerationSnapshot,
) -> DoctorFinding:
    """SQLite's own verdict on the SERVED generation.

    Outcomes:
      - SKIP — nothing is served (the pointer arm owns that state; a
        second FAIL row would only duplicate it).
      - SKIP — the index key or keystore is unavailable, or the evidence-only
        prober refused the file (a locked database, uncheckpointed WAL data).
        None of these is evidence ABOUT the artifact: reporting them as
        corruption would push an operator to destroy a legitimately-built
        generation over a transient environment condition.
      - FAIL — the artifact itself did not verify.
      - OK   — it verified.
    """
    from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
    from daecore.storage.index_key import IndexKeyUnavailable

    if snapshot.generation is None:
        return DoctorFinding(
            'index-generation', 'SKIP', 'no generation is served yet',
        )

    try:
        verify_index_file(snapshot.path)
    except (IndexKeyUnavailable, KeystoreUnavailableError) as exc:
        return DoctorFinding(
            'index-generation',
            'SKIP',
            'the index key is unavailable, so integrity could not be verified',
            detail=f'{type(exc).__name__}: {exc}',
        )
    except IndexIntegrityError as exc:
        # The helper collapses "could not run" and "ran and failed" into one
        # error type, so the ONE environmental condition that is invisible to
        # the caller — uncheckpointed WAL data the prober refuses — is
        # re-tested here rather than inferred from the exception. Re-testing at
        # failure time also covers a flush that landed mid-verification.
        # Everything else stays a corruption verdict: this fails LOUD, so a
        # future change to the helper cannot silently mask real corruption.
        if _uncheckpointed_wal(snapshot.path):
            return DoctorFinding(
                'index-generation',
                'SKIP',
                'the served generation has uncheckpointed WAL data, so its '
                'integrity could not be verified',
                detail=f'{type(exc).__name__}: {exc}',
            )
        return DoctorFinding(
            'index-generation',
            'FAIL',
            f'generation {snapshot.generation} failed integrity verification; '
            f'run `daecore refresh` to rebuild the index',
            detail=str(exc),
        )
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'index-generation',
            'SKIP',
            f'integrity verification could not run: {type(exc).__name__}',
            detail=f'{type(exc).__name__}: {exc}',
        )
    return DoctorFinding(
        'index-generation',
        'OK',
        f'generation {snapshot.generation} passed integrity verification',
    )


def _generation_publication_finding(
    config, snapshot: GenerationSnapshot,
) -> DoctorFinding:
    """Whether the SERVED generation's publication ran to completion.

    Publication state is recorded inside the generation itself and survives
    finalization by design, so a crash between the atomic pointer flip and
    post-flip reconciliation is detectable here — and only here.

    ABSENCE IS NORMAL: a generation built before publication state existed, or
    one that completed and had its state cleaned, carries no row. Only a
    recorded, non-terminal phase on a generation that is ALREADY BEING SERVED
    is a problem.

    The row is read with direct SQL rather than through the build-state reader:
    ``doctor`` sits above ``storage`` in the package layering, not above
    ``retrieval``, and this one tolerant read does not justify a new
    architecture edge. The table and its columns are stable.
    """
    from daecore import storage

    if snapshot.generation is None:
        return DoctorFinding(
            'index-generation', 'SKIP', 'no generation is served yet',
        )

    # The served generation can receive committed projection writes after
    # publication, so it is read through SQLite's WAL-aware path (the
    # evidence-only prober refuses uncheckpointed WAL data) with SQL mutation
    # prohibited on the connection — the same treatment `read_index_profile`
    # gives the active generation.
    try:
        conn = storage.open_db(str(snapshot.path))
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'index-generation',
            'SKIP',
            f'the served generation could not be opened: {type(exc).__name__}',
            detail=f'{type(exc).__name__}: {exc}',
        )
    try:
        conn.execute('PRAGMA query_only=ON')
        present = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (_PUBLICATION_TABLE,),
        ).fetchone()
        row = (
            conn.execute(
                f'SELECT phase, generation FROM {_PUBLICATION_TABLE} '
                'WHERE singleton = 1'
            ).fetchone()
            if present is not None
            else None
        )
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'index-generation',
            'SKIP',
            f'publication state could not be read: {type(exc).__name__}',
            detail=f'{type(exc).__name__}: {exc}',
        )
    finally:
        conn.close()

    if row is None:
        return DoctorFinding(
            'index-generation',
            'OK',
            f'generation {snapshot.generation} records no incomplete publication',
        )
    phase = str(row[0])
    recorded_generation = row[1]
    if recorded_generation is None or int(recorded_generation) != snapshot.generation:
        return DoctorFinding(
            'index-generation',
            'OK',
            f'generation {snapshot.generation} records no incomplete publication',
        )
    if phase == _PUBLICATION_COMPLETE:
        return DoctorFinding(
            'index-generation',
            'OK',
            f'generation {snapshot.generation} completed publication',
        )
    return DoctorFinding(
        'index-generation',
        'FAIL',
        f'generation {snapshot.generation} is being served but its publication '
        f'did not complete (recorded phase `{phase}`); run '
        f'`daecore refresh --all` to detect and complete it',
    )

def _check_index_generation(config) -> DoctorFinding:
    """One verdict for the served generation: pointer, artifact, publication.

    The three probes share one pointer resolution and previously SKIP-cascaded
    into each other as separate rows. A single row keeps the causality: an
    unusable pointer means nothing downstream can be verified; a served
    generation carries SQLite's own verdict on its artifact; and a recorded
    non-terminal publication phase on a generation that is already served is
    crash residue visible only here.
    """
    try:
        snapshot = _snapshot(config)
    except GenerationActivationError:
        return DoctorFinding(
            'index-generation',
            'FAIL',
            'index generations are activated but the generation pointer is '
            'missing, malformed, or names a generation that is no longer on '
            'disk; reads fail closed until it is reinstalled — run `daecore '
            'refresh` to rebuild the index and heal the pointer',
        )
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'index-generation',
            'SKIP',
            f'the generation pointer could not be read: {type(exc).__name__}',
            detail=f'{type(exc).__name__}: {exc}',
        )
    pointer = _generation_pointer_finding(config, snapshot)
    if pointer.status != 'OK' or pointer.message == 'no generation published yet':
        return DoctorFinding(
            'index-generation', pointer.status, pointer.message,
            detail=pointer.detail,
        )
    integrity = _generation_integrity_finding(config, snapshot)
    publication = _generation_publication_finding(config, snapshot)
    arms = (integrity, publication)
    worst = max(arms, key=lambda finding: doctor_status_rank(finding.status))
    if doctor_status_rank(worst.status) >= doctor_status_rank('INFO'):
        actionable = [
            finding for finding in arms
            if doctor_status_rank(finding.status) >= doctor_status_rank('INFO')
        ]
        details = '; '.join(f.detail for f in actionable if f.detail)
        return DoctorFinding(
            'index-generation', worst.status,
            '; '.join(f.message for f in actionable),
            detail=details or None,
        )
    caveats = [f.message for f in (integrity, publication) if f.status == 'SKIP']
    caveat_details = [
        f.detail for f in (integrity, publication)
        if f.status == 'SKIP' and f.detail
    ]
    message = pointer.message
    if caveats:
        message += ' (' + '; '.join(caveats) + ')'
    return DoctorFinding(
        'index-generation',
        'OK',
        message,
        detail='; '.join(caveat_details) or None,
    )
