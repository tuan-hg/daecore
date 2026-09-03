from __future__ import annotations

from types import SimpleNamespace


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
