"""Install retains the recovery marker until current erasure is applied."""
from types import SimpleNamespace


def test_orphan_manifest_stays_until_erasure_generation_is_applied(
    apply_install_plan, install_project, install_commands, monkeypatch,
):
    from daecore.paths import home
    from daecore.setup.uninstall_manifest import write_orphaned_manifest

    assert write_orphaned_manifest(version='test', record_count=0)[0]
    marker = home() / 'orphaned.json'
    before = marker.read_bytes()

    # The database's real generation is zero. A newly visible sealed erasure
    # generation must prevent this older store from being declared adopted.
    monkeypatch.setattr(
        'daecore.memory.canonical.erasure_ledger.erasure_admission',
        lambda *_args, **_kwargs: SimpleNamespace(generation=1),
    )
    _, result = apply_install_plan()
    assert result.exit_code == 1
    assert result.readiness.verified
    assert 'has not applied' in result.readiness.detail
    assert marker.read_bytes() == before
