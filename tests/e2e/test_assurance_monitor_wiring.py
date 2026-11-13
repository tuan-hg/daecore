from __future__ import annotations

import threading
import time

import pytest

pytestmark = pytest.mark.e2e


def test_daemon_monitor_persists_provider_truth_to_encrypted_authority(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.daemon_process.services import (
        start_assurance_monitor as _start_assurance_monitor_loop,
    )
    from daecore.storage.meta_store import open_meta_store

    master_key = b"d" * 32
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    stop = threading.Event()
    monitor = _start_assurance_monitor_loop(
        home=tmp_path,
        master_key=master_key,
        stop_event=stop,
        poll_seconds=0.01,
    )
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snapshot = monitor.snapshot("monitoring.repair.health")
            if snapshot.reason_code == "routine_integrity_verified":
                break
            time.sleep(0.01)
        else:
            raise AssertionError(
                "assurance monitor did not persist its first provider result"
            )

        reader = open_meta_store(tmp_path, master_key, allow_provision=False)
        try:
            row = reader.assurance_ledger().monitor_state(
                "monitoring.repair.health"
            )
        finally:
            reader.close()

        assert snapshot.verdict.value == "pass"
        assert row is not None
        assert row["verdict"] == "pass"
        assert row["evidence_digest"] == snapshot.evidence_digest
        json_paths = {
            path.relative_to(tmp_path).as_posix()
            for path in tmp_path.rglob("*.json")
        }
        assert json_paths == {".keystore/home-id.json"}
        assert (tmp_path / "meta.enc").is_file()
    finally:
        stop.set()
