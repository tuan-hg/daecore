from __future__ import annotations


def test_subject_identity_changes_with_configuration_and_store_state(tmp_path) -> None:
    from daecore.doctor.deep.identity import DeepSubjectIdentity

    home = tmp_path / "home"
    home.mkdir()
    config = home / "daecore.toml"
    config.write_text("schema_version = 2\n", encoding="utf-8")
    key = b"k" * 32
    identity = DeepSubjectIdentity(
        home,
        catalog_digest="a" * 64,
        master_key=key,
        key_backend="os_keychain",
        index_base=home / "index.db",
    )

    first = identity.capture()
    assert len(first) == 64

    config.write_text("schema_version = 2\n[retrieval]\n", encoding="utf-8")
    second = identity.capture()
    assert second != first

    (home / "meta.enc").write_bytes(b"store")
    assert identity.capture() != second


def test_subject_identity_is_stable_for_an_unchanged_absent_home(tmp_path) -> None:
    from daecore.doctor.deep.identity import DeepSubjectIdentity

    identity = DeepSubjectIdentity(
        tmp_path / "absent",
        catalog_digest="b" * 64,
        master_key=b"m" * 32,
        key_backend="machine_derived",
        index_base=tmp_path / "absent" / "index.db",
    )

    assert identity.capture() == identity.capture()


def test_empty_sqlite_wal_creation_does_not_change_subject_identity(tmp_path) -> None:
    """A read-only SQLite open may create an empty sidecar without changing data."""
    from daecore.doctor.deep.identity import DeepSubjectIdentity

    home = tmp_path / "home"
    store = home / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"encrypted-store")
    identity = DeepSubjectIdentity(
        home,
        catalog_digest="c" * 64,
        master_key=b"s" * 32,
        key_backend="machine_derived",
        index_base=home / "index.db",
    )

    before = identity.capture()
    store.with_name("store.enc-wal").touch()

    assert identity.capture() == before

    store.with_name("store.enc-wal").write_bytes(b"committed-frame")
    assert identity.capture() != before
