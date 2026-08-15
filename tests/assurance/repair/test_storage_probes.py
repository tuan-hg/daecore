"""Plaintext-residue repair-probe coverage."""
from __future__ import annotations


def test_probe_reports_store_presence_errors(monkeypatch) -> None:
    from daecore.assurance.repair.probes import storage as encryption

    monkeypatch.setattr(
        encryption,
        "_encrypted_store_presence",
        lambda _config: ("error", "PermissionError: denied"),
    )

    finding = encryption._check_plaintext_at_rest(None)

    assert finding.status == "WARN"
    assert "presence is unknown" in finding.message


def test_probe_maps_clean_unknown_and_exposed_census(monkeypatch, tmp_path) -> None:
    from daecore.assurance.repair.probes import storage as encryption

    monkeypatch.setattr(
        encryption,
        "_encrypted_store_presence",
        lambda _config: ("absent", None),
    )
    monkeypatch.setattr(encryption, "_plaintext_wal_residues", lambda _config: [])
    monkeypatch.setattr(
        encryption,
        "_plaintext_auxiliary_residues",
        lambda _config: [],
    )
    monkeypatch.setattr(encryption, "_plaintext_index_residues", lambda _config: [])

    monkeypatch.setattr(
        encryption,
        "_serving_index_memory_probe",
        lambda _config: ("clean", None),
    )
    assert encryption._check_plaintext_at_rest(None).status == "OK"

    monkeypatch.setattr(
        encryption,
        "_serving_index_memory_probe",
        lambda _config: ("unknown", "index locked"),
    )
    unknown = encryption._check_plaintext_at_rest(None)
    assert unknown.status == "WARN"
    assert "index locked" in unknown.message

    exposed = tmp_path / "index.db"
    monkeypatch.setattr(
        encryption,
        "_serving_index_memory_probe",
        lambda _config: ("exposed", str(exposed)),
    )
    finding = encryption._check_plaintext_at_rest(None)
    assert finding.status == "ACTIVATION"
    assert str(exposed) in finding.message


def test_probe_finds_real_write_queue_deadletter_without_rendering_content(
    monkeypatch,
    tmp_path,
) -> None:
    from daecore.assurance.repair.probes import storage as encryption

    deadletter = tmp_path / "write_queue.wal.wal.deadletter"
    secret = "private-memory-body"
    deadletter.write_text(secret, encoding="utf-8")
    monkeypatch.setattr(encryption, "home", lambda: tmp_path)
    monkeypatch.setattr(
        encryption,
        "_encrypted_store_presence",
        lambda _config: ("present", None),
    )
    monkeypatch.setattr(
        encryption,
        "_serving_index_memory_probe",
        lambda _config: ("clean", None),
    )

    finding = encryption._check_plaintext_at_rest(None)

    assert deadletter in encryption._plaintext_wal_residues(None)
    assert finding.status == "ACTIVATION"
    assert str(deadletter) in finding.message
    assert secret not in finding.message


def test_zero_byte_residue_is_clean(monkeypatch, tmp_path) -> None:
    from daecore.assurance.repair.probes import storage as encryption

    empty = tmp_path / "write_queue.wal.jsonl"
    empty.touch()
    monkeypatch.setattr(
        encryption,
        "_encrypted_store_presence",
        lambda _config: ("present", None),
    )
    monkeypatch.setattr(
        encryption,
        "_serving_index_memory_probe",
        lambda _config: ("clean", None),
    )
    monkeypatch.setattr(
        encryption,
        "_plaintext_wal_residues",
        lambda _config: [empty],
    )
    monkeypatch.setattr(
        encryption,
        "_plaintext_auxiliary_residues",
        lambda _config: [],
    )
    monkeypatch.setattr(encryption, "_plaintext_index_residues", lambda _config: [])

    assert encryption._check_plaintext_at_rest(None).status == "OK"
