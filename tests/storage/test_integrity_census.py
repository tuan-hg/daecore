from __future__ import annotations


def test_store_presence_errors_do_not_masquerade_as_absence(monkeypatch) -> None:
    from daecore import paths

    def _boom(_root):
        raise PermissionError("ACL denied")

    monkeypatch.setattr(paths, "memory_store_present", _boom)
    state, detail = paths.store_presence()
    assert state == "error"
    assert detail == "ACL denied"
    assert paths.store_on_disk() is False


def test_a_plaintext_served_index_is_exposed(tmp_path) -> None:
    import sqlite3
    from types import SimpleNamespace

    from daecore.storage.integrity import serving_index_encryption_probe

    index = tmp_path / "index.db"
    connection = sqlite3.connect(index)
    connection.execute("CREATE TABLE chunks (text TEXT)")
    connection.execute("INSERT INTO chunks VALUES ('private body')")
    connection.commit()
    connection.close()

    state, detail = serving_index_encryption_probe(SimpleNamespace(index_path=index))

    assert (state, detail) == ("exposed", str(index))
