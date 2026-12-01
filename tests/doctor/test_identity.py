from __future__ import annotations


def test_subject_identity_observes_the_new_registry_and_a_leftover_name(tmp_path):
    from daecore.doctor.identity import SubjectIdentity

    identity = SubjectIdentity(tmp_path, catalog_digest='a' * 64, master_key=b'k' * 32,
                               key_backend='os_keychain', index_base=tmp_path / 'index.db')
    before = identity.capture()
    (tmp_path / 'workspaces.toml').write_bytes(b'registry_version = 3\n')
    current = identity.capture()
    assert current != before
    (tmp_path / 'config.toml').write_bytes(b'')
    assert identity.capture() != current


def test_subject_identity_observes_a_retired_entry_even_when_its_target_is_missing(tmp_path, monkeypatch):
    from pathlib import Path

    from daecore.doctor.identity import SubjectIdentity
    from daecore.workspace.registry import (
        RegistryRenameRequiredError,
        require_current_registry_name,
    )

    identity = SubjectIdentity(tmp_path, catalog_digest='a' * 64, master_key=b'k' * 32,
                               key_backend='os_keychain', index_base=tmp_path / 'index.db')
    before = identity.capture()
    old = tmp_path / 'config.toml'
    old.write_bytes(b'')
    stat = Path.stat

    def missing_target(path, *, follow_symlinks=True):
        # Model a dangling link without requiring Windows symlink privileges.
        if path == old and follow_symlinks:
            raise FileNotFoundError(path)
        return stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, 'stat', missing_target)
    try:
        require_current_registry_name(tmp_path)
    except RegistryRenameRequiredError:
        pass
    else:
        raise AssertionError('the directory entry must still refuse registry access')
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
