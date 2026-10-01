"""Recovery copy and stable-save detection for the configuration authority.

A save counts as stable only after two identical content-aware observations
followed by a confirming read — same-size/timestamp edits remain visible, and
write-in-place editors or torn writes settle before application.
The recovery copy is machine-owned, byte-exact (comments included), and
replaced atomically.
"""
from __future__ import annotations

import os
from pathlib import Path

from daecore.config import (
    StableSaveDetector,
    file_stamp,
    read_recovery_copy,
    restore_validated_authority,
    update_recovery_copy,
)


def _write(path: Path, payload: bytes, *, mtime_ns: int) -> None:
    path.write_bytes(payload)
    os.utime(path, ns=(mtime_ns, mtime_ns))


def test_new_identity_settles_then_reports_stable_change(tmp_path: Path) -> None:
    target = tmp_path / 'daecore.toml'
    detector = StableSaveDetector()
    _write(target, b'a = 1\n', mtime_ns=1_000)

    first, payload = detector.observe(target)
    assert (first, payload) == ('settling', None)
    second, payload = detector.observe(target)
    assert second == 'stable-change'
    assert payload == b'a = 1\n'


def test_stable_change_repeats_until_marked_applied(tmp_path: Path) -> None:
    target = tmp_path / 'daecore.toml'
    detector = StableSaveDetector()
    _write(target, b'a = 1\n', mtime_ns=1_000)
    detector.observe(target)
    state, _payload = detector.observe(target)
    assert state == 'stable-change'
    # Not yet applied: the change keeps surfacing.
    state, payload = detector.observe(target)
    assert (state, payload) == ('stable-change', b'a = 1\n')

    detector.mark_applied(file_stamp(target))
    assert detector.observe(target) == ('unchanged', None)


def test_mutating_file_never_reports_stable(tmp_path: Path) -> None:
    target = tmp_path / 'daecore.toml'
    detector = StableSaveDetector()
    _write(target, b'a = 1\n', mtime_ns=1_000)
    assert detector.observe(target)[0] == 'settling'
    _write(target, b'a = 2\n', mtime_ns=2_000)
    assert detector.observe(target)[0] == 'settling'
    _write(target, b'a = 3\n', mtime_ns=3_000)
    assert detector.observe(target)[0] == 'settling'
    assert detector.observe(target)[0] == 'stable-change'


def test_same_size_and_mtime_content_change_is_detected(tmp_path: Path) -> None:
    target = tmp_path / 'daecore.toml'
    detector = StableSaveDetector()
    _write(target, b'a = 1\n', mtime_ns=1_000)
    detector.observe(target)
    detector.observe(target)
    detector.mark_applied(file_stamp(target))

    _write(target, b'a = 2\n', mtime_ns=1_000)
    assert detector.observe(target)[0] == 'settling'
    state, payload = detector.observe(target)
    assert (state, payload) == ('stable-change', b'a = 2\n')


def test_stable_unreadable_path_is_not_mistaken_for_absence(tmp_path: Path) -> None:
    target = tmp_path / 'daecore.toml'
    detector = StableSaveDetector()
    target.mkdir()

    assert detector.observe(target) == ('settling', None)
    assert detector.observe(target) == ('stable-unreadable', None)


def test_torn_write_during_read_stays_settling(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / 'daecore.toml'
    detector = StableSaveDetector()
    _write(target, b'a = 1\n', mtime_ns=1_000)
    detector.observe(target)

    original_read_bytes = Path.read_bytes

    def racing_read(self: Path) -> bytes:
        payload = original_read_bytes(self)
        # Simulate a writer landing between the read and the confirming stat.
        _write(target, b'a = 999\n', mtime_ns=9_000)
        return payload

    monkeypatch.setattr(Path, 'read_bytes', racing_read)
    state, payload = detector.observe(target)
    assert (state, payload) == ('settling', None)


def test_absence_needs_two_polls(tmp_path: Path) -> None:
    target = tmp_path / 'daecore.toml'
    detector = StableSaveDetector()
    _write(target, b'a = 1\n', mtime_ns=1_000)
    detector.observe(target)
    detector.observe(target)
    detector.mark_applied(file_stamp(target))

    target.unlink()
    assert detector.observe(target) == ('settling', None)
    assert detector.observe(target) == ('stable-absent', None)


def test_transient_middle_read_is_not_returned_as_the_confirmed_payload(tmp_path, monkeypatch):
    target = tmp_path / 'daecore.toml'
    payload = b'schema_version = 2\n'
    target.write_bytes(payload)
    detector = StableSaveDetector()
    assert detector.observe(target) == ('settling', None)
    original = Path.read_bytes
    reads = 0

    def transient_read(self):
        nonlocal reads
        if self == target:
            reads += 1
            # The file returns to its original bytes before confirmation.
            if reads == 2:
                return b'schema_version = 999\n'
        return original(self)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'read_bytes', transient_read)
        assert detector.observe(target) == ('settling', None)
    assert detector.observe(target) == ('stable-change', payload)


def test_never_present_file_is_unchanged_after_baseline(tmp_path: Path) -> None:
    target = tmp_path / 'daecore.toml'
    detector = StableSaveDetector()
    detector.mark_applied(file_stamp(target))  # baseline: absent
    assert detector.observe(target) == ('unchanged', None)


def test_recovery_copy_round_trips_exact_bytes(tmp_path: Path) -> None:
    recovery = tmp_path / 'daecore.toml.last-valid'
    payload = b'# operator comment\nschema_version = 2\n'
    assert update_recovery_copy(payload, recovery) is True
    assert read_recovery_copy(recovery) == payload
    # Identical payload: no rewrite reported.
    assert update_recovery_copy(payload, recovery) is False
    assert update_recovery_copy(payload + b'# more\n', recovery) is True
    assert read_recovery_copy(recovery) == payload + b'# more\n'


def test_restore_validated_authority_never_overwrites_an_active_file(tmp_path: Path) -> None:
    active = tmp_path / 'daecore.toml'
    payload = b'# validated bytes\nschema_version = 2\n'
    assert restore_validated_authority(active, payload) is True
    assert active.read_bytes() == payload
    active.write_bytes(payload + b'# saved by user\n')
    assert restore_validated_authority(active, payload) is False
    assert active.read_bytes() == payload + b'# saved by user\n'
