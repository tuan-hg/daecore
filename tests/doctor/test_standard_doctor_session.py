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


def test_default_doctor_resolver_opens_current_custody(
    tmp_path, monkeypatch,
) -> None:
    from daecore.config import load_config
    from daecore.doctor.standard.session import run_standard_doctor
    from daecore.security.key_material import bootstrap_master
    from daecore.storage.meta_store import open_meta_store

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    config = load_config(repo_root=tmp_path)
    master = bootstrap_master(config=config, home=tmp_path)
    meta = open_meta_store(tmp_path, master.key)
    meta.assurance_ledger().head()
    meta.close()

    result = run_standard_doctor(
        home_dir=tmp_path,
        config_override=config,
    )

    checks = [check for area in result.areas for check in area.checks]
    assert checks
    assert all(
        check.reason_code != "store_locked"
        for check in checks
    )


def _fresh_authority(tmp_path, monkeypatch):
    from daecore.config import load_config
    from daecore.security.key_material import bootstrap_master
    from daecore.storage.meta_store import open_meta_store

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    config = load_config(repo_root=tmp_path)
    master = bootstrap_master(config=config, home=tmp_path)
    meta = open_meta_store(tmp_path, master.key)
    meta.assurance_ledger().head()
    meta.close()
    return config


def test_a_disabled_installation_explains_missing_proof_instead_of_failing(
    tmp_path, monkeypatch,
) -> None:
    from daecore.doctor.standard.session import run_standard_doctor
    from daecore.relay import user_sentinel_path

    config = _fresh_authority(tmp_path, monkeypatch)
    before = run_standard_doctor(home_dir=tmp_path, config_override=config)
    unproven = [
        check
        for area in before.areas
        for check in area.checks
        if check.reason_code in {"evidence_missing", "evidence_stale", "evidence_stale_grace"}
    ]
    assert unproven, "a fresh authority has no proof to show yet"
    assert before.verdict.value == "failed"

    user_sentinel_path(tmp_path).write_text("disabled", encoding="utf-8")
    after = run_standard_doctor(home_dir=tmp_path, config_override=config)

    checks = {check.check_id: check for area in after.areas for check in area.checks}
    for check in unproven:
        explained = checks[check.check_id]
        assert explained.verdict.value == "not_applicable"
        assert explained.reason_code == "installation_disabled"
        assert "daecore enable" in (explained.action or "")
    # A fresh home still has real faults (no models, no index); the sentinel
    # explains missing proof only and never hides those.
    assert not any(
        check.reason_code in {"evidence_missing", "evidence_stale", "evidence_stale_grace"}
        for check in checks.values()
    )
    untouched = {
        check.check_id: check.reason_code
        for area in before.areas
        for check in area.checks
        if check not in unproven and check.verdict.value == "failed"
    }
    assert {check_id: checks[check_id].reason_code for check_id in untouched} == untouched
    assert after.completed is True
    assert len(after.areas) == 9


def test_a_disabled_installation_keeps_real_faults(tmp_path) -> None:
    from types import SimpleNamespace

    from daecore.doctor.standard.session import run_standard_doctor
    from daecore.relay import user_sentinel_path

    meta = tmp_path / "meta.enc"
    meta.write_bytes(b"opaque encrypted authority")
    user_sentinel_path(tmp_path).write_text("disabled", encoding="utf-8")

    result = run_standard_doctor(
        home_dir=tmp_path,
        key_resolver=lambda **_kwargs: SimpleNamespace(key=None, backend=None),
    )

    assert result.verdict.value == "failed"
    storage = next(area for area in result.areas if area.name == "Storage & encryption")
    assert any(check.reason_code == "store_locked" for check in storage.checks)
