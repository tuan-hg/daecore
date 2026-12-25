from __future__ import annotations


def test_subject_identity_observes_the_workspace_registry(tmp_path):
    from daecore.doctor.identity import SubjectIdentity

    identity = SubjectIdentity(tmp_path, catalog_digest='a' * 64, master_key=b'k' * 32,
                               key_backend='os_keychain', index_base=tmp_path / 'index.db')
    before = identity.capture()
    (tmp_path / 'workspaces.toml').write_bytes(b'registry_version = 3\n')
    assert identity.capture() != before


def test_subject_identity_changes_with_configuration_and_store_state(tmp_path) -> None:
    from daecore.doctor.identity import SubjectIdentity

    home = tmp_path / "home"
    home.mkdir()
    config = home / "daecore.toml"
    config.write_text("schema_version = 2\n", encoding="utf-8")
    key = b"k" * 32
    identity = SubjectIdentity(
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
    third = identity.capture()
    assert third != second
    # A voided scan can say what moved: the parts are named, never their contents.
    assert identity.changes(first, second) == ("configuration",)
    assert identity.changes(first, third) == ("configuration", "meta_store")
    assert identity.changes(third, third) == ()


def test_subject_identity_is_stable_for_an_unchanged_absent_home(tmp_path) -> None:
    from daecore.doctor.identity import SubjectIdentity

    identity = SubjectIdentity(
        tmp_path / "absent",
        catalog_digest="b" * 64,
        master_key=b"m" * 32,
        key_backend="machine_derived",
        index_base=tmp_path / "absent" / "index.db",
    )

    assert identity.capture() == identity.capture()


def test_empty_sqlite_wal_creation_does_not_change_subject_identity(tmp_path) -> None:
    """A read-only SQLite open may create an empty sidecar without changing data."""
    from daecore.doctor.identity import SubjectIdentity

    home = tmp_path / "home"
    store = home / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"encrypted-store")
    identity = SubjectIdentity(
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
