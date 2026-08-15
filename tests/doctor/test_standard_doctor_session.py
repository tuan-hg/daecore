from __future__ import annotations

from types import SimpleNamespace


def test_absent_authority_is_unpersisted_and_creates_nothing(tmp_path) -> None:
    from daecore.doctor.standard.session import run_standard_doctor

    missing_home = tmp_path / "never-created"
    result = run_standard_doctor(
        home_dir=missing_home,
        key_resolver=lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("absent authority must not resolve a key")
        ),
    )

    assert result.completed is True
    assert result.evidence_persisted is False
    assert result.verdict.value == "failed"
    assert len(result.areas) == 9
    assert not missing_home.exists()


def test_locked_authority_keeps_all_nine_rows_and_does_not_modify_home(tmp_path) -> None:
    from daecore.doctor.standard.session import run_standard_doctor

    meta = tmp_path / "meta.enc"
    meta.write_bytes(b"opaque encrypted authority")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}

    result = run_standard_doctor(
        home_dir=tmp_path,
        key_resolver=lambda **_kwargs: SimpleNamespace(key=None, backend=None),
    )

    after = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    assert result.completed is True
    assert result.evidence_persisted is False
    assert result.verdict.value == "failed"
    assert len(result.areas) == 9
    assert before == after
    storage = next(area for area in result.areas if area.name == "Storage & encryption")
    assert any(check.reason_code == "store_locked" for check in storage.checks)
