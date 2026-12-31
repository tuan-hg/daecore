from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore.daemon.relocation.state as relocation_state
import daecore.storage.database as database
from daecore import home_pointer
from daecore.daemon.relocation.outcome import SERVICE_ON_DEMAND
from daecore.daemon.relocation.planning import plan_relocate_home
from daecore.relay_support import home_location
from tests._helpers.scanner import only_windows_refuses

# These tests are about the copy; on one drive a move renames the folder unless told otherwise.
pytestmark = pytest.mark.usefixtures('moves_copy')


def test_relocate_home_refuses_virtualized_target(tmp_path):
    from daecore.daemon.relocation.planning import plan_relocate_home

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "OneDrive" / "daecore"

    plan = plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "relocate" in plan.action_hint


def test_relocate_plan_refuses_property_unsafe_target_with_rule(monkeypatch, tmp_path):
    from daecore.daemon.relocation import planning
    from daecore.storage.database import FsSafetyVerdict

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "mapped" / "daecore"
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict(
            "unsafe",
            "drive-remote",
            "injected remote volume",
            path,
            False,
        ),
    )

    plan = planning.plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "drive-remote" in plan.reason
    assert "injected remote volume" in plan.reason


def test_relocate_plan_refuses_indeterminate_target(monkeypatch, tmp_path):
    from daecore.daemon.relocation import planning
    from daecore.storage.database import FsSafetyVerdict

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "unknown" / "daecore"
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict(
            "indeterminate",
            "resolve-failed",
            "injected resolution failure",
            path,
            False,
        ),
    )

    plan = planning.plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "resolve-failed" in plan.reason


def test_relocate_plan_refuses_a_target_that_is_not_on_a_fixed_drive(monkeypatch, tmp_path):
    from daecore.daemon.relocation import planning

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "stick" / "daecore"
    probed = []
    monkeypatch.setattr(database, "fixed_drive_refusal", lambda path: probed.append(path) or "E: is removable media")

    plan = planning.plan_relocate_home(current, target)

    assert plan.allowed is False
    assert plan.reason == "the target is not on a fixed local drive: E: is removable media"
    assert probed == [target]


@pytest.mark.parametrize("where", ["inside", "around"])
def test_relocate_plan_refuses_the_folder_that_holds_the_private_python(tmp_path, where):
    """Those files outlive every home: a home there would carry them on its next move, and its purge delete them."""
    from _daecore_entry import managed_python_root

    current = tmp_path / "current"
    current.mkdir()
    kept = managed_python_root().parent
    target = kept / "home" if where == "inside" else kept.parent

    plan = plan_relocate_home(current, target)

    assert plan.allowed is False
    assert plan.reason == f"the target overlaps {kept.resolve()}, which holds Daecore's private Python and the agent connection program"


def test_relocate_plan_requires_original_recovery_for_a_sealed_residual(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.relocation import planning
    from daecore.daemon.relocation.state import (
        publish_relocation_marker,
        relocation_staging_path,
    )
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target"
    staging = relocation_staging_path(target)
    staging.mkdir()
    publish_relocation_marker(
        staging,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
    )
    (staging / "partial.bin").write_bytes(b"partial")
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = planning.plan_relocate_home(source, target)

    assert plan.allowed is False
    assert 'original maintenance recovery journal' in plan.reason
    assert (staging / "partial.bin").is_file()


def test_relocate_rerun_refuses_when_promoted_target_is_the_only_live_copy(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.relocation import mover, planning
    from daecore.daemon.relocation.state import (
        payload_tree_sha256,
        publish_relocation_marker,
    )
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    target = tmp_path / "target"
    target.mkdir()
    live_payload = target / "memory" / "records.jsonl"
    live_payload.parent.mkdir()
    live_payload.write_text('{"id":"only-copy"}\n', encoding="utf-8")
    publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="verified",
        payload_sha256=payload_tree_sha256(target),
    )
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = planning.plan_relocate_home(source, target)
    result = mover.move_home_payload(
        planning.plan_relocate_home(source, target),
        before_move=lambda: None,
    )

    assert plan.allowed is False
    assert "source" in plan.reason
    assert result.moved is False
    assert live_payload.read_text(encoding="utf-8") == '{"id":"only-copy"}\n'


def test_relocate_plan_refuses_overlapping_source_and_target(monkeypatch, tmp_path):
    from daecore.daemon.relocation import planning
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    source.mkdir()
    target = source / "nested-target"
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = planning.plan_relocate_home(source, target)

    assert plan.allowed is False
    assert "overlap" in plan.reason


def test_relocate_plan_refuses_an_inert_source_home(monkeypatch, tmp_path):
    from daecore.daemon.relocation import planning
    from daecore.daemon.relocation.state import publish_relocation_marker
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    publish_relocation_marker(
        source,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
        reason="relocate-staging",
    )
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = planning.plan_relocate_home(source, target)

    assert plan.allowed is False
    assert "inert" in plan.reason


def test_relocate_plan_normalizes_relative_paths_before_sealing(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.relocation import planning
    from daecore.storage.database import FsSafetyVerdict

    monkeypatch.chdir(tmp_path)
    Path("source").mkdir()
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = planning.plan_relocate_home(Path("source"), Path("target"))

    assert plan.allowed is True
    assert plan.source == tmp_path / "source"
    assert plan.target == tmp_path / "target"


def test_payload_move_preserves_files_backup_and_sealed_receipt(tmp_path):
    """Payload movement retains bytes, leaves the source untouched, and seals an exact receipt."""
    from daecore.daemon.relocation.mover import move_home_payload

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "memory").mkdir()
    (source / "memory" / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    # Mock a running daemon by writing a current-schema pidfile.
    (source / "daemon.pid").write_text(
        json.dumps({"schema": 3, "state": "running", "pid": 12345,
                    "host": "127.0.0.1", "port": 7424}),
        encoding="utf-8",
    )

    target = tmp_path / "local" / "daecore"

    result = move_home_payload(
        plan_relocate_home(source, target),
    )

    assert result.moved is True
    assert result.dry_run is False

    # Files copied. Until the new location is recorded the source is still the home, unmarked.
    assert source.is_dir()
    assert not (source / 'daecore.retired.json').exists()
    assert (target / "memory" / "records.jsonl").exists()

    # Receipt written.
    marker_data = json.loads((target / "relocation.json").read_text(encoding="utf-8"))
    assert marker_data["source"] == str(source)
    assert marker_data["target"] == str(target)
    # The record of the location is the activation; the receipt tells nobody to set a variable.
    assert "DAECORE_HOME" not in json.dumps(marker_data)
    assert len(marker_data["receipt_hash"]) == 64
    assert not (target / "daecore.retired.json").exists()
    from daecore.daemon.relocation.state import relocation_staging_path

    assert not relocation_staging_path(target).exists()

    # The original remains an independent copy at its original path, with nothing added to it.
    assert (source / "memory" / "records.jsonl").exists()
    assert sorted(path.name for path in source.iterdir()) == ['daemon.pid', 'memory']


@only_windows_refuses
def test_a_program_that_reads_the_copied_home_only_delays_the_move(tmp_path, monkeypatch, scanner):
    from daecore.daemon.relocation import mover

    source, target = tmp_path / 'source-home', tmp_path / 'target-home'
    source.mkdir()
    (source / 'records.jsonl').write_bytes(b'{"id":"m1"}')
    publish = mover.publish_relocation_marker

    def scanned(staging, **record):
        publish(staging, **record)
        if record['state'] == 'verified':
            scanner.open(staging / 'records.jsonl')

    monkeypatch.setattr(mover, 'publish_relocation_marker', scanned)
    result = mover.move_home_payload(plan_relocate_home(source, target))
    assert result.moved and scanner.waited > 0, result.detail
    assert (target / 'records.jsonl').read_bytes() == b'{"id":"m1"}'


def test_relocation_keeps_both_physical_copies_independent(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.relocation import mover, planning

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    target = tmp_path / "target-home"
    original_identity = (source / 'records.jsonl').stat().st_ino
    original_body = (source / 'records.jsonl').read_bytes()

    result = mover.move_home_payload(
        planning.plan_relocate_home(source, target),
    )

    assert result.moved is True
    assert source.is_dir()
    assert (target / "records.jsonl").read_text(encoding="utf-8") == '{"id":"m1"}\n'
    assert (source / "records.jsonl").is_file()
    assert (source / 'records.jsonl').stat().st_ino == original_identity
    assert (target / 'records.jsonl').stat().st_ino != original_identity
    (target / 'records.jsonl').write_bytes(b'new data')
    assert (source / 'records.jsonl').read_bytes() == original_body


def test_a_move_reads_the_source_once_and_the_copy_once(monkeypatch, tmp_path):
    """One read of the source, one write, one read of the copy.

    The source is hashed only by the pass that copies it, so the file hasher never opens it, and
    the hasher opens each copied file exactly once, for the read-back.
    """
    from daecore.daemon.relocation import mover, planning
    from daecore.operations import tree_snapshot

    source = tmp_path / "source-home"
    (source / "memory").mkdir(parents=True)
    (source / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    (source / "memory" / "a.bin").write_bytes(b'a' * 100_000)
    target = tmp_path / "target-home"
    staging = relocation_state.relocation_staging_path(target)
    copied: list[tuple[Path, Path]] = []
    reads: dict[str, list[str]] = {'source': [], 'copy': [], 'elsewhere': []}
    real_copy = relocation_state.copy_relocation_payload
    real_hash = tree_snapshot.sha256_file

    def observe_copy(copy_source: Path, copy_staging: Path, **kwargs):
        copied.append((copy_source, copy_staging))
        return real_copy(copy_source, copy_staging, **kwargs)

    def side(path: Path) -> tuple[str, str]:
        for name, root in (('source', source), ('copy', staging)):
            if Path(path).is_relative_to(root):
                return name, Path(path).relative_to(root).as_posix()
        return 'elsewhere', str(path)

    def hash_file(path):
        name, relative = side(path)
        reads[name].append(relative)
        return real_hash(path)

    monkeypatch.setattr(relocation_state, "copy_relocation_payload", observe_copy)
    monkeypatch.setattr(tree_snapshot, 'sha256_file', hash_file)

    result = mover.move_home_payload(
        planning.plan_relocate_home(source, target),
    )

    assert result.moved is True
    assert copied == [(source, staging)]
    assert (target / "records.jsonl").is_file()
    assert reads['source'] == [], 'the source was hashed outside its one copy pass'
    assert sorted(set(reads['copy'])) == sorted(reads['copy']), 'a copied file was read twice'
    assert {'memory/a.bin', 'records.jsonl'} <= set(reads['copy'])
    assert reads['elsewhere'] == []


def test_a_copy_that_does_not_read_back_as_copied_is_never_published(monkeypatch, tmp_path):
    """The read-back is the only proof the bytes reached the disk, so a mismatch stops before the rename."""
    from daecore.daemon.relocation import mover, planning
    from daecore.daemon.relocation.state import RelocationStateError

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    target = tmp_path / "target-home"
    real_copy = relocation_state.copy_relocation_payload

    def damaged_on_disk(copy_source: Path, staging: Path, **kwargs):
        result = real_copy(copy_source, staging, **kwargs)
        info = (staging / "records.jsonl").stat()
        (staging / "records.jsonl").write_text('{"id":"mX"}\n', encoding="utf-8")
        os.utime(staging / "records.jsonl", ns=(info.st_atime_ns, info.st_mtime_ns))
        return result

    monkeypatch.setattr(relocation_state, "copy_relocation_payload", damaged_on_disk)

    with pytest.raises((RelocationStateError, RuntimeError)):
        mover.move_home_payload(planning.plan_relocate_home(source, target))

    assert not target.exists()
    assert (source / "records.jsonl").read_text(encoding="utf-8") == '{"id":"m1"}\n'
    assert not (source / 'daecore.retired.json').exists()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX runtime executable permissions')
def test_move_keeps_original_modes_and_creates_private_executable_copies(tmp_path, monkeypatch):
    import stat

    from daecore.daemon.relocation import mover, planning

    source, target = tmp_path / 'source', tmp_path / 'target'
    runtime = source / 'runtime/bin'
    runtime.mkdir(parents=True)
    for name, mode in [('python', 0o755), ('settings', 0o644)]:
        (runtime / name).write_bytes(b'runtime payload')
        (runtime / name).chmod(mode)
    result = mover.move_home_payload(planning.plan_relocate_home(source, target))
    assert result.moved and source.is_dir()
    for root, modes in ((target, (0o700, 0o600)), (source, (0o755, 0o644))):
        for name, mode in zip(('python', 'settings'), modes, strict=True):
            path = root / 'runtime/bin' / name
            assert stat.S_IMODE(path.stat().st_mode) == mode
            assert path.read_bytes() == b'runtime payload'


def test_new_maintenance_cannot_delete_a_forged_copying_marker(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.relocation import mover, planning
    from daecore.daemon.relocation.state import publish_relocation_marker
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "target"
    target.mkdir()
    publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
    )
    (target / "partial.bin").write_bytes(b"partial")
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    events: list[str] = []
    real_remove = relocation_state.remove_relocation_residual

    def remove_after_cutover(*args, **kwargs):
        assert events == ["cutover"]
        events.append("cleanup")
        return real_remove(*args, **kwargs)

    monkeypatch.setattr(
        relocation_state,
        "remove_relocation_residual",
        remove_after_cutover,
    )

    result = mover.move_home_payload(
        planning.plan_relocate_home(source, target),
        before_move=lambda: events.append("cutover"),
        journal_id="b" * 32,
    )

    assert result.moved is False
    assert events == []
    assert (source / "records.jsonl").read_text(encoding='utf-8') == '{}\n'
    assert (target / "partial.bin").read_bytes() == b'partial'
    assert not (source / 'daecore.retired.json').exists()


def test_relative_target_rerun_uses_the_normalized_plan_path(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.relocation import mover, planning
    from daecore.daemon.relocation.state import (
        relocation_staging_path,
    )
    from daecore.storage.database import FsSafetyVerdict

    monkeypatch.chdir(tmp_path)
    source = Path("source")
    target = Path("target")
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    staging = relocation_staging_path(target)
    staging.mkdir()
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    result = mover.move_home_payload(
        planning.plan_relocate_home(source, target),
        before_move=lambda: None,
        journal_id="b" * 32,
    )

    assert result.moved is True
    assert result.source == tmp_path / "source"
    assert result.target == tmp_path / "target"
    assert (result.target / "records.jsonl").is_file()


def test_staging_residual_rerun_removes_an_allowed_empty_target_shell(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.relocation import mover, planning
    from daecore.daemon.relocation.state import (
        relocation_staging_path,
    )
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    target = tmp_path / "target"
    staging = relocation_staging_path(target)
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target.mkdir()
    staging.mkdir()
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    result = mover.move_home_payload(
        planning.plan_relocate_home(source, target),
        before_move=lambda: None,
        journal_id="b" * 32,
    )

    assert result.moved is True
    assert (target / "records.jsonl").is_file()


def test_empty_markerless_staging_rerun_completes(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.relocation import mover, planning
    from daecore.daemon.relocation.state import relocation_staging_path
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    relocation_staging_path(target).mkdir()
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    result = mover.move_home_payload(
        planning.plan_relocate_home(source, target),
        before_move=lambda: None,
        journal_id="b" * 32,
    )

    assert result.moved is True
    assert (target / "records.jsonl").is_file()


def test_recovery_residual_changed_after_classification_is_preserved(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.relocation.state import (
        RelocationStateError,
        publish_relocation_marker,
    )
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "target"
    target.mkdir()
    publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
    )
    partial = target / "partial.bin"
    partial.write_bytes(b"partial")
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    def change_marker() -> None:
        publish_relocation_marker(
            target,
            source=source,
            target=target,
            journal_id="c" * 32,
            state="copying",
            payload_sha256=None,
        )

    residual = relocation_state.classify_relocation_residual(source, target, journal_id='a' * 32)
    change_marker()
    with pytest.raises(RelocationStateError, match='journal|changed'):
        relocation_state.remove_relocation_residual(residual, source=source, target=target, journal_id='a' * 32)

    assert source.is_dir()
    assert partial.is_file()


def test_fenced_relocation_moves_active_home_and_clears_barrier(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.daemon.relocation import coordinator, planning
    from daecore.relay_support import identity
    from daecore.storage.database import FsSafetyVerdict

    real_probe = database.probe_path_safety
    source = tmp_path / "source-home"
    source.mkdir()
    (source / "operator-note.txt").write_text("preserve\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"
    home_pointer.record_home(source)
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    monkeypatch.setattr(
        coordinator,
        "restart_daemon",
        lambda _target: pytest.fail("an inactive daemon must not be started"),
    )
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
    reports = []
    decoder_releases = []
    if os.name == 'nt':
        from daecore.reader_sandbox.installation import Installation

        remove = Installation.uninstall
        def release(installation, **kwargs):
            assert not target.exists() and (source / 'operator-note.txt').is_file()
            decoder_releases.append((installation.home, kwargs))
            return remove(installation, **kwargs)
        monkeypatch.setattr(Installation, 'uninstall', release)

    result = coordinator.relocate_home(
        planning.plan_relocate_home(source, target),
        copied_bytes=lambda done, total: reports.append((done, total)),
    )

    assert result.moved is True and result.activated is True
    if os.name == 'nt':
        assert decoder_releases == [(source, {'relocating': True})]
    # The command's progress line is fed by the copy itself, which ends at the whole home's size.
    assert reports and reports[-1][0] == reports[-1][1] >= len(b"preserve\n")
    # Every program finds the moved home through the record, and nothing inherits an override.
    assert home_location.daecore_home() == target
    assert "DAECORE_HOME" not in os.environ
    # It was not running, so an agent app starts it at the new folder when it needs it.
    assert result.service == SERVICE_ON_DEMAND and result.successful
    assert not source.exists()
    assert real_probe(target).status == 'safe'
    assert (target / "operator-note.txt").read_text(encoding="utf-8") == "preserve\n"
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_a_location_that_cannot_be_recorded_keeps_the_physical_move_truth_and_arms_recovery(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.daemon.relocation import coordinator, planning
    from daecore.relay_support import identity
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / 'source-home'
    source.mkdir()
    (source / 'operator-note.txt').write_text('preserve\n', encoding='utf-8')
    target = tmp_path / 'target-home'
    home_pointer.record_home(source)
    monkeypatch.setattr(
        database,
        'probe_path_safety',
        lambda path: FsSafetyVerdict('safe', 'ok', 'local', path, False),
    )
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(
        home_pointer,
        'record_home',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError('the control folder refused the write')),
    )
    original_body = (source / 'operator-note.txt').read_bytes()

    result = coordinator.relocate_home(planning.plan_relocate_home(source, target))

    assert result.moved is True
    assert result.activated is False
    assert result.recovery_required is True
    assert result.successful is False
    assert home_location.daecore_home() == source
    assert (source / 'operator-note.txt').read_bytes() == original_body
    # Nothing committed: the source was never marked, and it is still the recorded home.
    assert not (source / 'daecore.retired.json').exists()
    assert (target / 'operator-note.txt').is_file()
    assert read_maintenance_intent() is not None
    assert read_maintenance_manifest() is not None


def test_fenced_relocation_records_nothing_before_the_moved_home_verifies(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import fence as fence_module
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.relocation import coordinator, planning
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "target-home"
    home_pointer.record_home(source)
    before = home_location.home_pointer_path().read_bytes()
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    class FakeFence:
        def __init__(self, config, operation_context):
            from daecore.operations.lease import acquire_operation_admission_lease

            self.config = config
            self.operation_context = operation_context
            admission_lease = acquire_operation_admission_lease(exclusive=True)
            assert admission_lease is not None
            operation_context.bind_admission_lease(admission_lease)
            operation_context._set_offline_phase("fenced")
            self.manifest = SimpleNamespace(phase=MaintenancePhase.FENCED)
            self.daemon_was_running = False

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def mark_cutover(self):
            self.manifest.phase = MaintenancePhase.CUTOVER
            self.operation_context._set_offline_phase("cutover")

        def release_home_local_daemon_lock(self):
            return None

        def begin_verification(self, **_kwargs):
            raise RuntimeError("injected verification failure")

    monkeypatch.setattr(
        fence_module,
        "enter_offline_maintenance",
        lambda config, *, operation_context, **_kwargs: FakeFence(
            config,
            operation_context,
        ),
    )

    with pytest.raises(RuntimeError, match="verification failure"):
        coordinator.relocate_home(planning.plan_relocate_home(source, target))

    assert home_location.home_pointer_path().read_bytes() == before
    assert "DAECORE_HOME" not in os.environ


@pytest.mark.parametrize('to_default_folder', [False, True])
def test_a_reopen_failure_after_the_location_is_recorded_is_finished_forward(
    tmp_path, monkeypatch, to_default_folder,
):
    """Recording the location commits the move: a failure after it never sends anyone back.

    A move back to the default folder commits the same way, although that folder needs no record
    to be found: the record is what tells recovery the move finished.
    """
    from daecore.daemon.fence import OfflineMaintenanceFence
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.relocation import coordinator, planning
    from daecore.relay_support import identity

    source = tmp_path / 'source-home'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserve')
    target = tmp_path / 'target-home'
    if to_default_folder:
        for name in ('HOME', 'USERPROFILE'):
            monkeypatch.setenv(name, str(tmp_path / 'profile'))
        target = home_location.default_home()
        assert target == tmp_path / 'profile' / '.daecore'
    home_pointer.record_home(source, journal='0' * 32)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    real_reopen = OfflineMaintenanceFence.reopen

    def refuse_reopen(fence):
        assert fence.manifest.phase is MaintenancePhase.VERIFYING
        assert home_location.read_home_pointer() == target
        raise RuntimeError('reopen failed after the location was recorded')

    monkeypatch.setattr(OfflineMaintenanceFence, 'reopen', refuse_reopen)
    with pytest.raises(RuntimeError, match='reopen failed after the location was recorded'):
        coordinator.relocate_home(planning.plan_relocate_home(source, target))

    # Committed: every program already resolves the moved home, and the old copy is marked.
    assert home_location.read_home_pointer() == target
    assert database.probe_path_safety(source).rule == 'retired-marker'
    from daecore.daemon.relocation.state import read_relocation_marker

    moved = read_relocation_marker(source)
    assert (moved.state, moved.reason, moved.payload_sha256) == ('decaying', 'relocate-moved', None)
    assert (Path(moved.source), Path(moved.target)) == (source, target)
    assert moved.journal_id == json.loads(home_location.home_pointer_path().read_bytes())['journal']
    assert (target / 'operator-note').read_bytes() == b'preserve'
    assert read_maintenance_manifest().phase is MaintenancePhase.RECOVERY_REQUIRED

    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery

    monkeypatch.setattr(OfflineMaintenanceFence, 'reopen', real_reopen)
    recovered = attempt_automatic_maintenance_recovery(restart_daemon=False)
    assert recovered.recovered, recovered.reason
    assert home_location.daecore_home() == target
    assert database.probe_path_safety(target).status == 'safe'
    assert (target / 'operator-note').read_bytes() == b'preserve'
    assert read_maintenance_manifest() is None


def test_a_move_stopped_before_the_location_is_recorded_is_undone(tmp_path, monkeypatch):
    """Before the commit the source was never marked or changed, so undoing only sets the copy aside."""
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.daemon.relocation import coordinator, planning
    from daecore.relay_support import identity

    source = tmp_path / 'source-home'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserve')
    target = tmp_path / 'target-home'
    home_pointer.record_home(source, journal='0' * 32)
    before = home_location.home_pointer_path().read_bytes()
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    real_record = home_pointer.record_home
    monkeypatch.setattr(home_pointer, 'record_home',
                        lambda *_a, **_k: (_ for _ in ()).throw(OSError('the control folder refused the write')))

    result = coordinator.relocate_home(planning.plan_relocate_home(source, target))
    assert result.recovery_required and not result.activated

    monkeypatch.setattr(home_pointer, 'record_home', real_record)
    recovered = attempt_automatic_maintenance_recovery(restart_daemon=False)

    assert recovered.recovered, recovered.reason
    assert home_location.home_pointer_path().read_bytes() == before
    assert home_location.daecore_home() == source
    assert (source / 'operator-note').read_bytes() == b'preserve'
    assert not (source / 'daecore.retired.json').exists()
    assert database.probe_path_safety(source).status == 'safe'
    # Whatever is left where the copy was made can never be opened as a home.
    assert not target.exists() or database.probe_path_safety(target).rule == 'retired-marker'
    assert read_maintenance_manifest() is None


def test_fenced_relocation_rebinds_runtime_to_the_normalized_target(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import fence as fence_module
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.relocation import coordinator, planning
    from daecore.operations.lease import acquire_operation_admission_lease
    from daecore.storage.database import FsSafetyVerdict

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = Path("target-home")
    normalized_target = tmp_path / target
    home_pointer.record_home(source)
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    observed: dict[str, Path | str] = {}

    class FakeFence:
        def __init__(self, config, operation_context):
            self.config = config
            self.operation_context = operation_context
            admission_lease = acquire_operation_admission_lease(exclusive=True)
            assert admission_lease is not None
            operation_context.bind_admission_lease(admission_lease)
            operation_context._set_offline_phase("fenced")
            self.manifest = SimpleNamespace(phase=MaintenancePhase.FENCED)
            self.daemon_was_running = False

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def mark_cutover(self):
            self.manifest.phase = MaintenancePhase.CUTOVER
            self.operation_context._set_offline_phase("cutover")

        def release_home_local_daemon_lock(self):
            return None

        def begin_verification(self, **kwargs):
            observed["env"] = os.environ["DAECORE_HOME"]
            observed["config"] = self.config.repo_root
            # The moved home is selected as captured, read once.
            observed["verify"] = (kwargs.get("select_captured"), "expected_identity_sha256" in kwargs)

        def reopen(self):
            return None

    monkeypatch.setattr(
        fence_module,
        "enter_offline_maintenance",
        lambda config, *, operation_context, **_kwargs: FakeFence(
            config,
            operation_context,
        ),
    )

    result = coordinator.relocate_home(
        planning.plan_relocate_home(source, target),
    )

    assert result.target == normalized_target
    # While the moved home verifies, only this process resolves it; afterwards the record does.
    assert observed == {
        "env": str(normalized_target),
        "config": normalized_target,
        "verify": (True, False),
    }
    assert "DAECORE_HOME" not in os.environ
    assert home_location.daecore_home() == normalized_target


def test_relocate_moves_source_from_unsafe_named_path(monkeypatch, tmp_path):
    from daecore.daemon.relocation import mover, planning
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "OneDrive" / "source-home"
    source.mkdir(parents=True)
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"
    probed: list[Path] = []

    def safe_target(path):
        probed.append(path)
        return FsSafetyVerdict("safe", "ok", "local", path, False)

    monkeypatch.setattr(database, "probe_path_safety", safe_target)

    result = mover.move_home_payload(
        planning.plan_relocate_home(source, target),
    )

    assert result.moved is True
    # Resolve the displayed plan, then revalidate its destination before moving.
    assert probed == [target, target]
    assert (target / "records.jsonl").exists()


def test_relocate_home_moves_data_without_recording_the_location(tmp_path):
    """The data move never records the new location itself.

    The fenced coordinator records it once, after the moved home verifies. A
    mover that also recorded it would send every program to a home that had
    not yet proved itself readable.
    """
    from daecore.daemon.relocation.mover import move_home_payload

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"

    result = move_home_payload(
        plan_relocate_home(source, target),
    )

    assert result.moved is True
    assert result.activated is False
    assert home_location.read_home_pointer() is None










# --- An unpublished copy must be inert from its first byte ---


def test_a_crash_mid_copy_leaves_the_copy_inert_and_the_source_untouched(monkeypatch, tmp_path):
    """The staging directory carries its marker before the first byte is copied, so a half-made
    copy can never be opened as a home. The source is still the home and carries nothing new.
    """
    from daecore.daemon.relocation import mover, planning
    from daecore.storage import database

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"

    def crashing_copytree(_src, _dst, **_kwargs):
        raise OSError("simulated crash mid-copy")

    monkeypatch.setattr(relocation_state, "copy_relocation_payload", crashing_copytree)
    original_body = (source / 'records.jsonl').read_bytes()

    with pytest.raises(OSError, match="simulated crash"):
        mover.move_home_payload(
            planning.plan_relocate_home(source, target),
        )

    staging = relocation_state.relocation_staging_path(target)
    marker = json.loads((staging / 'daecore.retired.json').read_text(encoding="utf-8"))
    assert marker["state"] == "copying"
    assert not (staging / 'records.jsonl').exists()
    verdict = database.probe_path_safety(staging)
    assert verdict.status == "unsafe"
    assert verdict.rule == "retired-marker"

    assert [path.name for path in source.iterdir()] == ['records.jsonl']
    assert (source / "records.jsonl").read_bytes() == original_body
    assert not target.exists()


def test_relocate_backup_with_corrupted_marker_refused_for_active_use(tmp_path):
    """A backup whose marker is present but corrupted (e.g. an
    interrupted write under the OLD non-atomic code) must still be
    refused for active use, not silently re-admitted.
    """
    from daecore.storage import database

    backup = tmp_path / "source-home.backup-20260101T000000Z"
    backup.mkdir()
    (backup / "records.jsonl").write_text("{}\n", encoding="utf-8")
    (backup / "daecore.retired.json").write_text(
        '{"retired": tr',
        encoding="utf-8",
    )

    verdict = database.probe_path_safety(backup)

    assert verdict.status == "unsafe"
    assert verdict.rule == "retired-marker"
    with pytest.raises(database.StoreFsUnsafeError, match="retired-marker"):
        database.ensure_active_store_fs(backup)


@pytest.mark.parametrize('ready', [False, True])
def test_relocation_restart_uses_shared_spawn_and_readiness(monkeypatch, tmp_path, ready):
    from daecore.daemon import spawning, trust
    from daecore.daemon.relocation import coordinator
    from daecore.relay_support import identity

    target = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(target))
    monkeypatch.setattr("daecore.daemon.spawn_guard.daemon_spawn_refusal", lambda: None)
    monkeypatch.setattr(trust, 'daemon_trusted', lambda *_a, **_kw: False)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a: False)
    launched = []
    monkeypatch.setattr(spawning, 'spawn_and_wait', lambda *args: launched.append(args) or ready)
    assert coordinator.restart_daemon(target) is ready
    assert len(launched) == 1
    assert coordinator.restart_daemon(tmp_path / 'another-home') is False
    assert len(launched) == 1


# --- A variable that outranks the recorded location stops the move ---


def _movable(tmp_path, monkeypatch):
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / 'source-home'
    source.mkdir()
    monkeypatch.setattr(database, 'probe_path_safety', lambda path: FsSafetyVerdict('safe', 'ok', 'local', path, False))
    return source, tmp_path / 'target-home'


def test_relocation_refuses_while_the_home_variable_is_set_and_says_how_to_clear_it(tmp_path, monkeypatch):
    """A program holding DAECORE_HOME would keep using the old folder after the move."""
    source, target = _movable(tmp_path, monkeypatch)
    assert plan_relocate_home(source, target).allowed

    monkeypatch.setenv('DAECORE_HOME', str(source))
    plan = plan_relocate_home(source, target)

    assert not plan.allowed and not plan.can_attempt()
    assert 'DAECORE_HOME is set in this terminal' in plan.reason
    assert 'Remove-Item Env:DAECORE_HOME' in plan.action_hint and 'unset DAECORE_HOME' in plan.action_hint
    assert 'daecore setup' in plan.action_hint


def test_relocation_refuses_while_the_home_variable_is_saved_for_the_account(tmp_path, monkeypatch):
    source, target = _movable(tmp_path, monkeypatch)
    monkeypatch.setattr(home_pointer, 'saved_variable',
                        lambda name: str(tmp_path / 'saved') if name == 'DAECORE_HOME' else None)

    plan = plan_relocate_home(source, target)

    assert not plan.allowed
    assert 'DAECORE_HOME is saved for your account' in plan.reason
    assert "SetEnvironmentVariable('DAECORE_HOME'" in plan.action_hint


def test_relocation_refuses_while_the_installed_command_is_older_than_this_version(tmp_path, monkeypatch):
    """A command that cannot read the recorded location would look in the default folder afterwards."""
    from daecore.daemon import runtime
    from daecore.daemon.runtime import SeedLauncherStatus

    source, target = _movable(tmp_path, monkeypatch)
    seed = tmp_path / 'seed'

    def installed(protocol, expected=10):
        return SeedLauncherStatus(seed / 'Scripts' / 'daecore.exe', seed, seed / '_daecore_entry.py', protocol,
                                  expected, True, protocol >= expected, f'launcher protocol {protocol}')

    monkeypatch.setattr(runtime, 'inspect_seed_launcher', lambda: installed(10))
    assert plan_relocate_home(source, target).allowed

    monkeypatch.setattr(runtime, 'inspect_seed_launcher', lambda: installed(9))
    plan = plan_relocate_home(source, target)

    assert not plan.allowed and not plan.can_attempt()
    assert 'would not find the moved home (launcher protocol 9)' in plan.reason
    assert 'daecore update' in plan.action_hint


@pytest.mark.parametrize('saved', [False, True])
def test_relocation_refuses_a_model_folder_named_inside_the_moving_home(tmp_path, monkeypatch, saved):
    """The variable would still name the old folder once the home had moved."""
    source, target = _movable(tmp_path, monkeypatch)
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(tmp_path / 'models-elsewhere'))
    assert plan_relocate_home(source, target).allowed

    if saved:
        monkeypatch.setattr(home_pointer, 'saved_variable',
                            lambda name: str(source / 'models') if name == 'DAECORE_MODELS_HOME' else None)
    else:
        monkeypatch.setenv('DAECORE_MODELS_HOME', str(source / 'models'))
    plan = plan_relocate_home(source, target)

    assert not plan.allowed
    assert 'DAECORE_MODELS_HOME names a folder inside the home being moved' in plan.reason
