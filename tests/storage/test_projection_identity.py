from __future__ import annotations

from daecore.storage.index.schema import (
    stable_atom_identity,
    stable_source_uid,
)


def test_source_and_atom_identities_bind_workspace_path_and_ordinal() -> None:
    source_uid = stable_source_uid("ws-test", "docs/guide.md")
    assert source_uid == stable_source_uid("ws-test", "docs\\guide.md")
    assert source_uid != stable_source_uid("ws-other", "docs/guide.md")

    first = stable_atom_identity(source_uid, "Setup", 0)
    assert first != stable_atom_identity(source_uid, "Setup", 1)
