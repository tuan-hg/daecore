"""Generation-health doctor matrix — pointer, artifacts, integrity, publication.

The generational index scheme (``storage.index_generations``) is the corruption
fix: each build writes ``index.db.gen-NNNN`` and installs it with one atomic
pointer flip. Its failure states were observable only by reading the filesystem
by hand. These four checks make each one a doctor row.

Fault models pinned here, one per verdict branch (each test dies if its branch
is deleted or inverted):

``generation-pointer``
  - The FAIL-CLOSED state (activation marker present, pointer missing /
    malformed / dangling) reads as healthy or crashes doctor. This is the state
    in which every read refuses to serve, so a silent OK is the worst possible
    verdict. Its message must name ``daecore refresh`` — the only recovery —
    so remediation wording cannot drift away from the one command that heals it.
  - A pointer naming a deleted generation with no activation marker reads as a
    healthy pre-generational home (``read_pointer`` returns ``None`` there,
    which is indistinguishable from "nothing built yet" unless the pointer file
    itself is stat'd).
  - A genuinely pre-generational home reads as broken (false alarm on every
    fresh install).
  - The check reads ``config.index_path`` instead of ``_doctor_index_base``,
    so under doctor's snapshot proxy (which repoints ``index_path`` at the
    RESOLVED generation file) it looks for a pointer beside a generation file
    and finds none.

``generation-artifacts``
  - The healthy current+predecessor layout (``DEFAULT_KEEP`` == 2) warns, making
    the row permanently noisy and therefore ignored.
  - Superseded generations accreting beyond retention go unreported (disk
    starvation).
  - A quarantined candidate's ``-wal``/``-shm`` sidecars are counted as
    separate candidates, inflating the count 3x.
  - The legacy bare ``index.db`` lingering after activation goes unreported —
    it is dead weight that any pointer-skipping read would silently serve.
  - A sidecar orphaned from its generation file goes unreported; nothing else
    ever revisits those (rediscovery keys on bare filenames).

``generation-integrity``
  - A key-unavailable / keystore-down environment is reported as CORRUPTION,
    which would push an operator to destroy a legitimately-built generation
    over a transient keystore hiccup. It must SKIP.
  - Real corruption in the SERVED generation reads as OK.
  - It double-FAILs the missing-pointer state that ``generation-pointer``
    already owns.

``generation-publication``
  - A generation whose publication never completed (crash between the pointer
    flip and reconciliation) serves silently as if healthy.
  - Absence of publication state is treated as failure, which would FAIL every
    legacy and every fully-completed-then-cleaned generation.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from daecore.doctor.checks import (
    _check_generation_artifacts,
    _check_generation_integrity,
    _check_generation_pointer,
    _check_generation_publication,
)
from daecore.doctor.checks._common import coarse_age
from daecore.storage.index_generations import (
    commit_generation,
    generation_activation_marker,
    generation_path,
    pointer_path,
)

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_doctor_domains_share_one_coarse_age_formatter():
    assert coarse_age(-1) == 'unknown'
    assert coarse_age(3599) == '59m'
    assert coarse_age(3600) == '1h'
    assert coarse_age(86400) == '1d'


# --- fixtures ---------------------------------------------------------------


class _Cfg:
    """Minimal config stand-in: the checks only read the index location.

    ``base`` mirrors doctor's ``_IndexSnapshotConfig`` proxy, which repoints
    ``index_path`` at the resolved generation file and carries the logical base
    separately. Passing it exercises the same attribute contract production uses.
    """

    def __init__(self, index_path, base=None):
        self.index_path = Path(index_path)
        if base is not None:
            self._doctor_index_base = Path(base)


def _valid_db(path: Path) -> Path:
    """A minimal real encrypted database (passes PRAGMA quick_check)."""
    from daecore import storage

    conn = storage.open_db(path)
    try:
        conn.execute('CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY)')
        conn.commit()
    finally:
        conn.close()
    return path


def _publish(base: Path, generation: int) -> Path:
    """Build and install one generation through the real helpers."""
    target = generation_path(base, generation)
    _valid_db(target)
    commit_generation(base, target)
    return target


# --- generation-pointer -----------------------------------------------------


def test_pointer_ok_names_the_served_generation_number(tmp_path):
    base = tmp_path / 'index.db'
    _publish(base, 1)

    finding = _check_generation_pointer(_Cfg(base))

    assert finding.status == 'OK'
    assert '1' in finding.message


def test_pointer_fail_closed_when_activated_pointer_is_missing(tmp_path):
    base = tmp_path / 'index.db'
    _publish(base, 1)
    pointer_path(base).unlink()
    assert generation_activation_marker(base).exists()

    finding = _check_generation_pointer(_Cfg(base))

    assert finding.status == 'FAIL'
    # Remediation-drift kill: this is the only command that heals the state.
    assert 'daecore refresh' in finding.message


def test_pointer_fail_closed_when_activated_pointer_is_malformed(tmp_path):
    base = tmp_path / 'index.db'
    _publish(base, 1)
    # Truncated JSON — the classic torn/partial-write shape.
    pointer_path(base).write_text('{"generation": 1, "filen', encoding='utf-8')

    finding = _check_generation_pointer(_Cfg(base))

    assert finding.status == 'FAIL'
    assert 'daecore refresh' in finding.message


def test_pointer_fail_closed_when_activated_pointer_is_dangling(tmp_path):
    base = tmp_path / 'index.db'
    target = _publish(base, 1)
    target.unlink()  # valid pointer JSON, but its generation file is gone

    finding = _check_generation_pointer(_Cfg(base))

    assert finding.status == 'FAIL'
    assert 'daecore refresh' in finding.message


def test_pointer_fails_when_unactivated_pointer_target_is_missing(tmp_path):
    """A pointer naming a deleted generation, with no activation marker.

    ``read_pointer`` returns ``None`` here (legacy fallback is still permitted
    without the marker), which is byte-identical to "nothing built yet" unless
    the pointer file itself is observed. Reporting OK would hide a broken
    installation behind the fresh-install verdict.
    """
    base = tmp_path / 'index.db'
    pointer_path(base).write_text(
        json.dumps({'schema': 1, 'generation': 4, 'filename': 'index.db.gen-0004'}),
        encoding='utf-8',
    )
    assert not generation_activation_marker(base).exists()

    finding = _check_generation_pointer(_Cfg(base))

    assert finding.status == 'FAIL'


def test_pointer_is_quiet_on_a_pre_generational_home(tmp_path):
    base = tmp_path / 'index.db'

    finding = _check_generation_pointer(_Cfg(base))

    assert finding.status == 'OK'


def test_pointer_resolves_the_logical_base_under_doctors_snapshot_proxy(tmp_path):
    """Doctor pins ``index_path`` to the RESOLVED generation file.

    A check that reads ``config.index_path`` would look for a pointer beside
    ``index.db.gen-0001`` and conclude the home is pre-generational.
    """
    base = tmp_path / 'index.db'
    target = _publish(base, 1)

    finding = _check_generation_pointer(_Cfg(target, base=base))

    assert finding.status == 'OK'
    assert '1' in finding.message


def test_pointer_skips_rather_than_crashing_on_an_unexpected_read_error(
    tmp_path, monkeypatch,
):
    base = tmp_path / 'index.db'
    _publish(base, 1)
    monkeypatch.setattr(
        'daecore.doctor.checks.generations.read_pointer',
        lambda _base: (_ for _ in ()).throw(RuntimeError('disk went away')),
    )

    finding = _check_generation_pointer(_Cfg(base))

    assert finding.status == 'SKIP'


# --- generation-artifacts ---------------------------------------------------


def test_artifacts_ok_on_the_healthy_current_plus_predecessor_layout(tmp_path):
    """current + one predecessor IS the steady state (DEFAULT_KEEP == 2)."""
    base = tmp_path / 'index.db'
    _publish(base, 1)
    _publish(base, 2)

    finding = _check_generation_artifacts(_Cfg(base))

    assert finding.status == 'OK'


def test_artifacts_warns_with_a_count_of_generations_beyond_retention(tmp_path):
    base = tmp_path / 'index.db'
    for n in (1, 2, 3):
        _valid_db(generation_path(base, n))
    _publish(base, 4)
    _publish(base, 5)
    # Survivors: the two newest (4, 5) plus the pointer's own (5) -> 1, 2, 3 are
    # reclaimable dead weight.

    finding = _check_generation_artifacts(_Cfg(base))

    assert finding.status == 'WARN'
    assert '3' in finding.message


def test_artifacts_warns_on_a_lingering_legacy_index_after_activation(tmp_path):
    base = tmp_path / 'index.db'
    _publish(base, 1)
    # The pre-generation bare file, still on disk — a PLAINTEXT relic from
    # before the encrypted cutover, which is exactly what the check reports.
    sqlite3.connect(str(base)).close()

    finding = _check_generation_artifacts(_Cfg(base))

    assert finding.status == 'WARN'
    assert 'legacy' in finding.message.lower()


def test_artifacts_warns_on_a_sidecar_orphaned_from_its_generation(tmp_path):
    base = tmp_path / 'index.db'
    _publish(base, 1)
    # A -wal with no generation file: crash debris between a victim's unlinks.
    # Rediscovery keys on bare filenames, so nothing else revisits this.
    generation_path(base, 9).with_name(
        generation_path(base, 9).name + '-wal'
    ).write_bytes(b'')

    finding = _check_generation_artifacts(_Cfg(base))

    assert finding.status == 'WARN'
    assert 'sidecar' in finding.message.lower()


def test_artifacts_counts_quarantined_candidates_not_their_sidecars(tmp_path):
    """One quarantined candidate is ONE candidate, not three files.

    ``_quarantine_generation`` moves the database AND its ``-wal``/``-shm``
    sidecars under the same ``.quarantined-<ns>`` stem; counting file names
    would report 3.
    """
    base = tmp_path / 'index.db'
    _publish(base, 1)
    stem = f'{generation_path(base, 2).name}.quarantined-{time.time_ns()}'
    for suffix in ('', '-wal', '-shm'):
        base.with_name(stem + suffix).write_bytes(b'')

    finding = _check_generation_artifacts(_Cfg(base))

    assert finding.status == 'WARN'
    assert 'quarantine' in finding.message.lower()
    assert '1 ' in finding.message
    assert '3' not in finding.message


def test_artifacts_skips_rather_than_crashing_on_an_unexpected_read_error(
    tmp_path, monkeypatch,
):
    base = tmp_path / 'index.db'
    _publish(base, 1)
    monkeypatch.setattr(
        'daecore.doctor.checks.generations.read_pointer',
        lambda _base: (_ for _ in ()).throw(RuntimeError('disk went away')),
    )

    finding = _check_generation_artifacts(_Cfg(base))

    assert finding.status == 'SKIP'


# --- generation-integrity ---------------------------------------------------


def test_integrity_ok_on_a_healthy_served_generation(tmp_path):
    base = tmp_path / 'index.db'
    _publish(base, 1)

    finding = _check_generation_integrity(_Cfg(base))

    assert finding.status == 'OK'


def _corrupt_an_interior_page(target: Path) -> None:
    """Damage a b-tree page while leaving the file header intact.

    The header must survive: a file whose header is destroyed is
    indistinguishable from an ENCRYPTED file, which is a different verdict
    entirely (see the plaintext-unreadable test below). This shape is what real
    page-level corruption looks like — the database opens, and ``quick_check``
    is what discovers the damage.
    """
    page_size = 4096
    with target.open('r+b') as handle:
        handle.seek(page_size * 2)
        handle.write(b'\xde\xad\xbe\xef' * 256)


def test_integrity_fails_when_the_served_generation_fails_quick_check(tmp_path):
    from daecore import storage

    base = tmp_path / 'index.db'
    target = generation_path(base, 1)
    conn = storage.open_db(str(target))
    try:
        conn.execute('CREATE TABLE t (id INTEGER PRIMARY KEY, payload TEXT)')
        conn.executemany(
            'INSERT INTO t (payload) VALUES (?)', [(f'row-{n}' * 8,) for n in range(600)],
        )
        conn.commit()
    finally:
        conn.close()
    commit_generation(base, target)
    _corrupt_an_interior_page(target)

    finding = _check_generation_integrity(_Cfg(base))

    assert finding.status == 'FAIL', finding
    assert 'daecore refresh' in finding.message


def test_integrity_fails_when_the_generation_cannot_decrypt_with_the_home_key(tmp_path):
    """Bytes the home key cannot decrypt are a loud serving failure.

    Encryption is mandatory and the home has exactly one master key, so a
    served generation whose pages fail decryption is unreadable in exactly
    the way recall would experience it — the verdict must be loud (rebuild
    guidance), never a quiet skip. Key UNAVAILABILITY is the environmental
    case and keeps its own SKIP (see the next test).
    """
    base = tmp_path / 'index.db'
    target = _publish(base, 1)
    target.write_bytes(b'this is not a database' * 64)

    finding = _check_generation_integrity(_Cfg(base))

    assert finding.status == 'FAIL', finding
    assert 'daecore refresh' in finding.message


def test_integrity_skips_when_the_index_key_is_unavailable(tmp_path, monkeypatch):
    """Key resolution failing is environmental, never evidence about the file.

    Reporting it as corruption would push an operator to destroy a
    legitimately-built generation over a transient keystore outage.
    """
    from daecore.storage.index_key import IndexKeyUnavailable

    base = tmp_path / 'index.db'
    _publish(base, 1)

    def _no_key(_path):
        raise IndexKeyUnavailable('keystore is locked')

    monkeypatch.setattr(
        'daecore.doctor.checks.generations.verify_index_file', _no_key,
    )

    finding = _check_generation_integrity(_Cfg(base))

    assert finding.status == 'SKIP'
    assert 'corrupt' not in finding.message.lower()


def test_integrity_skips_when_the_generation_has_uncheckpointed_wal(tmp_path):
    """A busy index is not a corrupt one.

    Verification opens the generation ``immutable``, which cannot observe
    uncheckpointed frames, so the prober refuses — and that refusal arrives
    wrapped in the SAME error type a real corruption verdict uses. Reporting it
    as corruption would tell an operator to rebuild a perfectly good index
    every time a projection write was still in the WAL.
    """
    from daecore import storage

    base = tmp_path / 'index.db'
    target = _publish(base, 1)
    conn = storage.open_db(str(target))
    try:
        conn.execute('CREATE TABLE pending (x)')
        conn.commit()
        assert Path(f'{target}-wal').stat().st_size, 'fixture must leave WAL data'

        finding = _check_generation_integrity(_Cfg(base))
    finally:
        conn.close()

    assert finding.status == 'SKIP'
    assert 'corrupt' not in finding.message.lower()


def test_integrity_skips_when_no_generation_is_served(tmp_path):
    """``generation-pointer`` owns that FAIL; this row must not double-report."""
    base = tmp_path / 'index.db'

    finding = _check_generation_integrity(_Cfg(base))

    assert finding.status == 'SKIP'


# --- generation-publication -------------------------------------------------


def _record_phase(target: Path, phase: str, *, generation: int | None = None) -> None:
    """Write publication state with the real writer the build path uses."""
    from daecore import storage
    from daecore.retrieval.build.state import record_publication_phase

    conn = storage.open_db(str(target))
    try:
        record_publication_phase(conn, phase=phase, generation=generation)
        conn.commit()
    finally:
        conn.close()


def test_publication_is_quiet_when_no_state_was_ever_recorded(tmp_path):
    """Absence is normal: a legacy generation, or one completed and cleaned."""
    base = tmp_path / 'index.db'
    _publish(base, 1)

    finding = _check_generation_publication(_Cfg(base))

    assert finding.status == 'OK'


def test_publication_ok_when_the_served_generation_completed(tmp_path):
    base = tmp_path / 'index.db'
    target = _publish(base, 1)
    _record_phase(target, 'complete', generation=1)

    finding = _check_generation_publication(_Cfg(base))

    assert finding.status == 'OK'


def test_publication_fails_when_the_served_generation_never_completed(tmp_path):
    """A crash between the pointer flip and reconciliation.

    The generation IS being served, so silence here means serving a half-
    published index indefinitely.
    """
    base = tmp_path / 'index.db'
    target = generation_path(base, 1)
    _valid_db(target)
    _record_phase(target, 'pre-flip-complete', generation=1)
    commit_generation(base, target)

    finding = _check_generation_publication(_Cfg(base))

    assert finding.status == 'FAIL'
    assert 'daecore refresh' in finding.message


def test_publication_ignores_state_inherited_from_an_older_generation(tmp_path):
    """A scoped clone did not earn its predecessor's publication receipt."""
    base = tmp_path / 'index.db'
    target = generation_path(base, 2)
    _valid_db(target)
    _record_phase(target, 'pre-flip-complete', generation=1)
    commit_generation(base, target)

    finding = _check_generation_publication(_Cfg(base))

    assert finding.status == 'OK'
    assert 'no incomplete publication' in finding.message


def test_publication_skips_when_the_served_generation_cannot_be_opened(tmp_path):
    base = tmp_path / 'index.db'
    target = _publish(base, 1)
    target.write_bytes(b'not a database')

    finding = _check_generation_publication(_Cfg(base))

    assert finding.status == 'SKIP'


def test_publication_skips_when_no_generation_is_served(tmp_path):
    base = tmp_path / 'index.db'

    finding = _check_generation_publication(_Cfg(base))

    assert finding.status == 'SKIP'
