"""Install finalization must retain recovery state until erasure converges."""
from __future__ import annotations

from types import SimpleNamespace


def test_orphan_manifest_stays_until_erasure_generation_is_applied(
    monkeypatch,
) -> None:
    from daecore.setup import install

    deleted: list[object] = []

    class _Store:
        backend = SimpleNamespace(erasure_generation_floor=lambda: 0)

        @staticmethod
        def close() -> None:
            pass

    monkeypatch.setattr('daecore.config.load_config', lambda: SimpleNamespace())
    monkeypatch.setattr('daecore.memory.store.MemoryStore', lambda _cfg: _Store())
    monkeypatch.setattr(
        'daecore.memory.erasure_ledger.daecore_home_for',
        lambda _cfg: SimpleNamespace(),
    )
    monkeypatch.setattr(
        'daecore.memory.erasure_ledger.erasure_admission',
        lambda *_args, **_kwargs: SimpleNamespace(generation=1),
    )
    monkeypatch.setattr(
        'daecore.setup.uninstall.delete_orphaned_manifest',
        lambda: deleted.append(object()),
    )

    outcome = install._finalize_orphaned_bundle(
        {'record_count': 3},
        install.InstallReadiness('ready', True, 0, 'verified'),
    )

    assert outcome is not None
    assert outcome.ok is False
    assert deleted == []
    assert 'has not applied' in outcome.detail
