from __future__ import annotations

from types import SimpleNamespace

import pytest


def _health(health_id: str):
    from daecore.assurance.builtin import build_builtin_catalog

    return build_builtin_catalog().health_contracts[health_id]


def test_runtime_provider_is_bounded_and_fails_a_missing_authority(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.config.assurance_provider import RuntimeConfigurationProvider

    result = RuntimeConfigurationProvider(tmp_path).observe(
        _health("runtime.configuration.health")
    )

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "configuration_authority_missing"


def test_runtime_provider_validates_one_capped_authority_file(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.config.assurance_provider import RuntimeConfigurationProvider

    config = tmp_path / "daecore.toml"
    config.write_text("schema_version = 2\n", encoding="utf-8")
    loaded = []
    provider = RuntimeConfigurationProvider(
        tmp_path,
        document_loader=lambda path: loaded.append(path),
    )

    result = provider.observe(_health("runtime.configuration.health"))

    assert result.verdict is ObservationVerdict.PASS
    assert loaded == [config]


def test_runtime_provider_reports_a_stale_runtime_artifact_for_attention(
    tmp_path, monkeypatch,
) -> None:
    """A pointer to a present runtime whose relay copy fell behind warns and
    names the fix; once the copy matches again the finding clears."""
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.config.assurance_provider import RuntimeConfigurationProvider
    from daecore.paths import relay_script_path

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    root = tmp_path / "runtime" / "daecore-1"
    relay = root / "Lib" / "site-packages" / "daecore" / "relay.py"
    relay.parent.mkdir(parents=True)
    relay.write_bytes(b"# relay v2\n")
    (tmp_path / "runtime" / "current").write_text(str(root), encoding="utf-8")
    stable = relay_script_path(tmp_path)
    stable.parent.mkdir(parents=True)
    stable.write_bytes(b"# relay v1\n")
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: None)

    stale = provider.observe(_health("runtime.configuration.health"))
    stable.write_bytes(b"# relay v2\n")
    current = provider.observe(_health("runtime.configuration.health"))

    assert stale.verdict is ObservationVerdict.WARN
    assert stale.reason_code == "runtime_artifacts_stale"
    assert dict(stale.counts) == {
        "configuration_files": 1,
        "runtime_pointer": 1,
        "stale_artifacts": 1,
        "checked_artifacts": 1,
    }
    assert current.verdict is ObservationVerdict.PASS
    assert current.reason_code == "runtime_configuration_verified"


def test_storage_provider_does_not_resolve_or_mint_a_key_without_authority(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.storage.assurance_provider import StorageEncryptionProvider

    provider = StorageEncryptionProvider(
        tmp_path,
        master_supplier=lambda: (_ for _ in ()).throw(
            AssertionError("key resolution must not run")
        ),
    )

    result = provider.observe(_health("storage.encryption.health"))

    assert result.verdict is ObservationVerdict.NOT_APPLICABLE
    assert result.reason_code == "storage_not_initialized"


def test_storage_provider_reports_locked_and_weak_key_states(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.storage.assurance_provider import StorageEncryptionProvider

    (tmp_path / "meta.enc").write_bytes(b"encrypted")
    locked = StorageEncryptionProvider(
        tmp_path,
        master_supplier=lambda: SimpleNamespace(backend=None, key=None),
    ).observe(_health("storage.encryption.health"))
    weak = StorageEncryptionProvider(
        tmp_path,
        master_supplier=lambda: SimpleNamespace(
            backend=SimpleNamespace(value="machine_derived"),
            key=b"k" * 32,
        ),
    ).observe(_health("storage.encryption.health"))

    assert (locked.verdict, locked.reason_code) == (
        ObservationVerdict.FAIL,
        "store_locked",
    )
    assert (weak.verdict, weak.reason_code) == (
        ObservationVerdict.WARN,
        "weak_key_tier",
    )


def test_background_provider_treats_cold_on_demand_service_as_passing(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        ServiceProbe,
    )

    result = BackgroundServicesProvider(
        tmp_path,
        probe=lambda: ServiceProbe(listening=False),
    ).observe(_health("background.services.health"))

    assert result.verdict is ObservationVerdict.PASS
    assert result.reason_code == "service_on_demand"


def test_background_failures_survive_restart_and_clear_after_a_successful_retry(
    tmp_path, daemon_scheduler_authority,
) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import BackgroundServicesProvider, ServiceProbe
    from daecore.daemon.scheduler import Scheduler

    path = tmp_path / 'scheduler_state.json'
    scheduler = Scheduler(path)

    def fail():
        raise OSError('private source text must not enter task status')

    scheduler.register('artifact_prune', 86400, fail)
    scheduler.replay_overdue(now=100000)
    provider = BackgroundServicesProvider(tmp_path, probe=lambda: ServiceProbe(listening=False))
    health = _health('background.services.health')
    observed = provider.observe(health)
    assert observed.verdict is ObservationVerdict.WARN
    assert observed.reason_code == 'background_tasks_failed'
    assert observed.counts['failed_tasks'] == 1
    assert 'private source text' not in path.read_text()

    restarted = Scheduler(path)
    restarted.register('artifact_prune', 86400, lambda: None)
    assert restarted.replay_overdue(now=100299) == []
    assert provider.observe(health).counts['failed_tasks'] == 1
    assert restarted.replay_overdue(now=100300) == ['artifact_prune']
    recovered = provider.observe(health)
    assert recovered.verdict is ObservationVerdict.PASS
    assert recovered.counts['failed_tasks'] == 0


def test_background_provider_fails_a_stale_live_runtime(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        ServiceProbe,
    )

    result = BackgroundServicesProvider(
        tmp_path,
        probe=lambda: ServiceProbe(
            listening=True,
            health_valid=True,
            pidfile_valid=True,
            version_current=False,
        ),
    ).observe(_health("background.services.health"))

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "service_runtime_stale"


def test_background_provider_warns_when_a_legacy_relay_is_being_refused(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        ServiceProbe,
    )

    result = BackgroundServicesProvider(
        tmp_path,
        probe=lambda: ServiceProbe(
            listening=True,
            health_valid=True,
            pidfile_valid=True,
            legacy_relay_refusals=3,
        ),
    ).observe(_health("background.services.health"))

    assert result.verdict is ObservationVerdict.WARN
    assert result.reason_code == "transport_legacy_relay_refused"
    assert result.counts["legacy_relay_refusals"] == 3


def test_background_provider_warns_when_the_home_posture_is_exposed(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        ServiceProbe,
    )

    result = BackgroundServicesProvider(
        tmp_path,
        probe=lambda: ServiceProbe(
            listening=True,
            health_valid=True,
            pidfile_valid=True,
            posture_exposed=1,
        ),
    ).observe(_health("background.services.health"))

    assert result.verdict is ObservationVerdict.WARN
    assert result.reason_code == "home_posture_exposed"


def test_background_provider_warns_when_the_home_posture_is_unverified(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        ServiceProbe,
    )

    result = BackgroundServicesProvider(
        tmp_path,
        probe=lambda: ServiceProbe(
            listening=True,
            health_valid=True,
            pidfile_valid=True,
            posture_unverified=2,
        ),
    ).observe(_health("background.services.health"))

    assert result.verdict is ObservationVerdict.WARN
    assert result.reason_code == "home_posture_unverified"
    assert result.counts["posture_unverified"] == 2


def test_background_provider_warns_when_the_daemon_did_not_prove_its_secret(tmp_path) -> None:
    """Only the public tier could be read: the authenticated blocks are unknown, not clean."""
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        ServiceProbe,
    )

    result = BackgroundServicesProvider(
        tmp_path,
        probe=lambda: ServiceProbe(
            listening=True,
            health_valid=True,
            pidfile_valid=True,
            credential_unproven=True,
        ),
    ).observe(_health("background.services.health"))

    assert result.verdict is ObservationVerdict.WARN
    assert result.reason_code == "transport_credential_unproven"


def test_probe_counts_are_read_from_the_authenticated_health_blocks() -> None:
    from daecore.daemon.assurance_provider import _legacy_relay_refusals, _posture_items_in

    assert _legacy_relay_refusals({"mcp_unauthenticated": 2}) == 2
    assert _legacy_relay_refusals({"mcp_unauthenticated": True}) == 0
    assert _legacy_relay_refusals(None) == 0
    assert _posture_items_in({
        "items": [{"state": "exposed"}, {"state": "private"}, "junk"],
    }, "exposed") == 1
    assert _posture_items_in({"items": "junk"}, "exposed") == 0


def test_background_deep_provider_validates_durable_work_state(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        BackgroundStateInspection,
        ServiceProbe,
    )

    provider = BackgroundServicesProvider(
        tmp_path,
        probe=lambda: ServiceProbe(listening=False),
        state_inspector=lambda: BackgroundStateInspection(state_faults=1),
    )

    result = provider.observe_deep(_health("background.services.health"), None)

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "background_state_invalid"


def test_runtime_provider_fails_a_pointer_that_selects_an_incomplete_runtime(
    tmp_path, monkeypatch,
) -> None:
    """A present directory with no relay cannot serve hosts: that is a broken
    selection, not a stale artifact, so the row fails and names the repair."""
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.config.assurance_provider import RuntimeConfigurationProvider

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    root = tmp_path / "runtime" / "daecore-1"
    root.mkdir(parents=True)
    (tmp_path / "runtime" / "current").write_text(str(root), encoding="utf-8")
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: None)

    result = provider.observe(_health("runtime.configuration.health"))

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "runtime_pointer_broken"


def test_missing_runtime_artifacts_cannot_trigger_the_pointer_only_repair(tmp_path, monkeypatch):
    """That recipe verifies interpreter/distribution layout, not host artifacts."""
    import os
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.assurance.repair.builtin import build_builtin_repair_registry
    from daecore.config.assurance_provider import RuntimeConfigurationProvider

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    root = tmp_path / "runtime" / "daecore-1"
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.write_bytes(b"interpreter placeholder")
    site = root / ("Lib/site-packages" if os.name == "nt" else "lib/python3.12/site-packages")
    (site / "daecore").mkdir(parents=True)
    (site / "daecore/__init__.py").write_text("", encoding="utf-8")
    dist = site / "daecore-1.0.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: daecore\nVersion: 1.0.0\n", encoding="utf-8")
    (dist / "RECORD").write_text("daecore/__init__.py,,\n", encoding="utf-8")
    (tmp_path / "runtime/current").write_text(str(root), encoding="utf-8")

    result = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: None).observe(
        _health("runtime.configuration.health"),
    )

    assert result.verdict is ObservationVerdict.FAIL
    assert build_builtin_repair_registry().matching(
        issue_key="runtime.configuration:global", health_id="runtime.configuration.health",
        reason_code=result.reason_code, scope_ref="global",
    ) == (), "pointer-only verification cannot close an artifact failure"


def test_runtime_provider_reuses_its_artifact_verdict_until_an_input_changes(
    tmp_path, monkeypatch,
) -> None:
    """The bounded provider runs every minute for the daemon's life; the
    relay comparison is repeated only when one of the files it read changed."""
    import sys
    from unittest import mock

    from daecore.assurance.providers import ObservationVerdict
    from daecore.config.assurance_provider import RuntimeConfigurationProvider
    from daecore.daemon import runtime
    from daecore.paths import relay_script_path

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    root = tmp_path / "runtime" / "daecore-1"
    relay = root / "Lib" / "site-packages" / "daecore" / "relay.py"
    relay.parent.mkdir(parents=True)
    relay.write_bytes(b"# relay v2\n")
    (tmp_path / "runtime" / "current").write_text(str(root), encoding="utf-8")
    stable = relay_script_path(tmp_path)
    stable.parent.mkdir(parents=True)
    stable.write_bytes(b"# relay v1\n")
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: None)
    counting = mock.Mock(wraps=runtime.artifact_currency)

    with mock.patch("daecore.daemon.runtime.artifact_currency", counting):
        first = provider.observe(_health("runtime.configuration.health"))
        second = provider.observe(_health("runtime.configuration.health"))
        stable.write_bytes(b"# relay v2 with more bytes\n")
        third = provider.observe(_health("runtime.configuration.health"))
        repeat = provider.observe(_health("runtime.configuration.health"))

    assert (first.verdict, second.verdict) == (ObservationVerdict.WARN, ObservationVerdict.WARN)
    assert (third.verdict, repeat.verdict) == (ObservationVerdict.WARN, ObservationVerdict.WARN)
    # Never more than one read per observation: first sight learns which files
    # to watch, the next read is vouched for by a signature taken before it,
    # the unchanged repeat reads nothing, and the changed copy is read once.
    assert counting.call_count == 3


def test_runtime_provider_notices_an_install_completed_under_an_existing_lib(
    tmp_path, monkeypatch,
) -> None:
    """Creating a new Python layout changes lib, not the cached runtime root."""
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.config.assurance_provider import RuntimeConfigurationProvider
    from daecore.paths import relay_script_path

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    root = tmp_path / "runtime" / "daecore-1"
    (root / "lib").mkdir(parents=True)
    (tmp_path / "runtime" / "current").write_text(str(root), encoding="utf-8")
    stable = relay_script_path(tmp_path)
    stable.parent.mkdir(parents=True)
    stable.write_bytes(b"# completed relay\n")
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: None)
    for _ in range(3):
        assert provider.observe(_health("runtime.configuration.health")).verdict is ObservationVerdict.FAIL

    source = root / "lib/python3.12/site-packages/daecore/relay.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(stable.read_bytes())

    assert provider.observe(_health("runtime.configuration.health")).verdict is ObservationVerdict.PASS


@pytest.mark.parametrize(
    ("published_first", "published_during", "expected_after"),
    [
        (b"# relay v2\n", b"# relay v1\n", "WARN"),  # corrupted during the read
        (b"# relay v1\n", b"# relay v2\n", "PASS"),  # repaired during the read
    ],
)
def test_runtime_provider_never_vouches_for_a_relay_replaced_during_its_read(
    tmp_path, monkeypatch, published_first, published_during, expected_after,
) -> None:
    """A stable copy replaced while custody reads it must not be cached under
    the replacement's identity: the next observation reads again and reports
    the copy that is actually there, in both directions."""
    import sys
    from unittest import mock

    from daecore.assurance.providers import ObservationVerdict
    from daecore.config.assurance_provider import RuntimeConfigurationProvider
    from daecore.daemon import runtime
    from daecore.paths import relay_script_path

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    root = tmp_path / "runtime" / "daecore-1"
    relay = root / "Lib" / "site-packages" / "daecore" / "relay.py"
    relay.parent.mkdir(parents=True)
    relay.write_bytes(b"# relay v2\n")
    (tmp_path / "runtime" / "current").write_text(str(root), encoding="utf-8")
    stable = relay_script_path(tmp_path)
    stable.parent.mkdir(parents=True)
    stable.write_bytes(published_first)
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: None)
    real = runtime.artifact_currency

    def replaced_during_read(target, *, home):
        verdict = real(target, home=home)
        stable.write_bytes(published_during)  # lands after custody read the copy
        return verdict

    provider.observe(_health("runtime.configuration.health"))  # learns the inputs
    with mock.patch("daecore.daemon.runtime.artifact_currency", replaced_during_read):
        provider.observe(_health("runtime.configuration.health"))  # the vouched read
    settled = provider.observe(_health("runtime.configuration.health"))

    assert settled.verdict is getattr(ObservationVerdict, expected_after)
