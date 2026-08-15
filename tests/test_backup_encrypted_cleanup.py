from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("offline_store_replacement_authority")


def test_published_backup_survives_sidecar_cleanup_failure(
    monkeypatch,
    tmp_path,
    caplog,
) -> None:
    from daecore.backup import backup_encrypted_store
    from daecore.storage.encrypted import open_encrypted_db

    key = b"s" * 32
    source = tmp_path / "source.enc"
    destination = tmp_path / "backup.enc"
    conn = open_encrypted_db(source, key)
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,)])
        conn.commit()
    finally:
        conn.close()

    destination_wal = Path(str(destination) + "-wal")
    real_unlink = Path.unlink

    def _unlink(path, *args, **kwargs):
        if path == destination_wal:
            raise PermissionError("held by scanner")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _unlink)

    assert backup_encrypted_store(source, destination, key) == destination
    assert destination.is_file()
    assert "sidecar cleanup failed" in caplog.text
