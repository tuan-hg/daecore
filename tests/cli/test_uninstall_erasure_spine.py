"""The orphaned-bundle spine includes the erasure authority.

Split from test_uninstall_bundle.py: that file inherited a size ceiling and
ratchets only tighten.
"""
from __future__ import annotations

from daecore.setup import uninstall_home
from tests.cli.test_uninstall_bundle import _make_home, _runtime_remover


def test_reduce_preserves_the_encrypted_erasure_authority(tmp_path):
    """The encrypted erasure authority is a memory-spine member.

    The preserved store can carry a positive erasure-generation floor; deleting
    the ledger beside it would hand re-adoption a store that proves erasures
    happened next to an installation that cannot, and every owned-memory
    publication path would then fail closed forever. Pending requests reside
    in the same encrypted file and survive the orphan interval with it.
    """
    home = _make_home(tmp_path)
    (home / 'erasure.enc').write_bytes(b'sealed-markers')
    (home / 'erasure.enc-wal').write_bytes(b'wal')

    uninstall_home.reduce_home_to_bundle(
        home, dry_run=False, remove_runtime=_runtime_remover(),
    )

    assert (home / 'erasure.enc').exists()
    assert (home / 'erasure.enc-wal').exists()
    assert (home / 'projects' / 'default' / 'store.enc').exists()

    # --purge is the opposite promise: nothing of this home survives.
    reports = uninstall_home.remove_bundle_payload(home, dry_run=False)
    assert not (home / 'erasure.enc').exists()
    assert not (home / 'erasure.enc-wal').exists()
    assert any(r.item.target_path == home / 'erasure.enc' for r in reports)
