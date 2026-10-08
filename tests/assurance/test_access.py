from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_absent_authority_does_not_resolve_a_key_or_create_home(tmp_path) -> None:
    from daecore.assurance.access import AssuranceAuthorityError, AuthorityState
    from daecore.assurance_runtime.authority import open_assurance_authority

    home = tmp_path / "absent"
    with pytest.raises(AssuranceAuthorityError) as raised:
        with open_assurance_authority(
            home_dir=home,
            key_resolver=lambda **_kwargs: (_ for _ in ()).throw(
                AssertionError("key resolution must not run")
            ),
        ):
            pass

    assert raised.value.state is AuthorityState.ABSENT
    assert not home.exists()


def test_locked_authority_never_calls_the_store_opener(tmp_path) -> None:
    from daecore.assurance.access import AssuranceAuthorityError, AuthorityState
    from daecore.assurance_runtime.authority import open_assurance_authority

    (tmp_path / "meta.enc").write_bytes(b"encrypted")
    with pytest.raises(AssuranceAuthorityError) as raised:
        with open_assurance_authority(
            home_dir=tmp_path,
            key_resolver=lambda **_kwargs: SimpleNamespace(key=None),
            store_opener=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("locked authority must not be opened")
            ),
        ):
            pass

    assert raised.value.state is AuthorityState.LOCKED


def test_open_authority_is_strict_and_always_closes(tmp_path) -> None:
    from daecore.assurance_runtime.authority import open_assurance_authority

    (tmp_path / "meta.enc").write_bytes(b"encrypted")
    calls: list[object] = []

    class Ledger:
        @staticmethod
        def head():
            calls.append("head")

    class Store:
        @staticmethod
        def assurance_ledger():
            return Ledger()

        @staticmethod
        def close():
            calls.append("close")

    def opener(home, key, **kwargs):
        calls.append((home, key, kwargs))
        return Store()

    with open_assurance_authority(
        home_dir=tmp_path,
        key_resolver=lambda **_kwargs: SimpleNamespace(key=b"k" * 32),
        store_opener=opener,
    ) as authority:
        assert authority.ledger is not None

    assert calls == [
        (
            tmp_path,
            b"k" * 32,
            {"allow_provision": False, "read_only": True},
        ),
        "head",
        "close",
    ]
