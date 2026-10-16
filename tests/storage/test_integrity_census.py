from __future__ import annotations


def test_store_presence_errors_do_not_masquerade_as_absence(monkeypatch) -> None:
    from daecore import paths

    def _boom(_root):
        raise PermissionError("ACL denied")

    monkeypatch.setattr(paths, "memory_store_present", _boom)
    state, detail = paths.store_presence(None)
    assert state == "error"
    assert detail == "ACL denied"
    assert paths.store_on_disk(None) is False


def test_plaintext_census_reports_paths_without_reading_content(tmp_path) -> None:
    from daecore.storage.integrity import inspect_plaintext_residue

    exposed = tmp_path / "retired.jsonl"
    exposed.write_text("private body", encoding="utf-8")
    report = inspect_plaintext_residue(
        None,
        serving_probe=lambda _config: ("clean", None),
        candidates_supplier=lambda _config: (exposed,),
    )

    assert report.exposed_paths == (exposed,)
    assert report.exposure_count == 1
    assert report.unverified_count == 0


def test_plaintext_census_finds_a_superseded_plaintext_index_generation(tmp_path) -> None:
    import sqlite3
    from types import SimpleNamespace

    from daecore.storage.integrity import inspect_plaintext_residue

    superseded = tmp_path / "index.db.gen-0001"
    connection = sqlite3.connect(superseded)
    connection.execute("CREATE TABLE chunks (text TEXT)")
    connection.commit()
    connection.close()
    report = inspect_plaintext_residue(
        SimpleNamespace(index_path=tmp_path / "index.db"),
        serving_probe=lambda _config: ("clean", None),
    )

    assert report.exposed_paths == (superseded,)
    assert report.unverified_count == 0


def test_plaintext_census_never_treats_unknown_as_clean(tmp_path) -> None:
    from daecore.storage.integrity import inspect_plaintext_residue

    report = inspect_plaintext_residue(
        None,
        serving_probe=lambda _config: ("unknown", "index locked"),
        candidates_supplier=lambda _config: (),
    )

    assert report.exposure_count == 0
    assert report.unverified_reasons == ("index locked",)

