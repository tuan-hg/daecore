from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

# A parsed settings file that carries no ignored keys.
_VALID_DOCUMENT = SimpleNamespace(unknown_keys=())


@pytest.mark.parametrize('both', [False, True])
def test_runtime_provider_reports_the_registry_rename_with_a_manual_fix(tmp_path, monkeypatch, both):
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    monkeypatch.setattr('daecore.private_files.control_refusal', lambda _path: None)
    (tmp_path / 'config.toml').write_bytes(b'registry_version = 3\n')
    if both:
        (tmp_path / 'workspaces.toml').write_bytes(b'registry_version = 3\n')
    provider = RuntimeConfigurationProvider(
        tmp_path, document_loader=lambda _path: pytest.fail('rename must precede settings reads'),
    )

    result = provider.observe(_health('runtime.configuration.health'))

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == 'workspace_registry_rename_required'
    assert result.details == ()
    assert message_for_reason(result.reason_code) == 'The workspace registry still uses the retired filename.'
    assert action_for_reason(result.reason_code) == (
        'rename <home>/config.toml to workspaces.toml with the daemon stopped'
    )


def _health(health_id: str):
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    return build_builtin_catalog().health_contracts[health_id]


def _intact_runtime(home, relay_bytes=None):
    """A launchable managed runtime selected by ``current``, with an optional relay module."""
    from tests._helpers.runtime_targets import make_runtime_target

    root = make_runtime_target(home, "daecore-1")
    relay = next(root.rglob("daecore/__init__.py")).with_name("relay.py")
    if relay_bytes is not None:
        relay.write_bytes(relay_bytes)
    (home / "runtime" / "current").write_text(str(root), encoding="utf-8")
    return root, relay


def test_runtime_provider_is_bounded_and_fails_a_missing_authority(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider

    result = RuntimeConfigurationProvider(tmp_path).observe(
        _health("runtime.configuration.health")
    )

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "configuration_authority_missing"


def test_runtime_provider_validates_one_capped_authority_file(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider

    config = tmp_path / "daecore.toml"
    config.write_text("schema_version = 2\n", encoding="utf-8")
    loaded = []
    provider = RuntimeConfigurationProvider(
        tmp_path,
        document_loader=lambda path: loaded.append(path) or _VALID_DOCUMENT,
    )

    result = provider.observe(_health("runtime.configuration.health"))

    assert result.verdict is ObservationVerdict.PASS
    assert loaded == [config]


def test_runtime_provider_names_the_keys_the_settings_file_carries_in_vain(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider

    (tmp_path / "daecore.toml").write_text(
        'schema_version = 2\n[old_table]\nvalue = 1\n[setup.daemon]\nbind_host = "x"\n',
        encoding="utf-8",
    )

    result = RuntimeConfigurationProvider(tmp_path).observe(
        _health("runtime.configuration.health")
    )

    assert (result.verdict, result.reason_code) == (
        ObservationVerdict.WARN, "configuration_keys_ignored",
    )
    assert result.counts["ignored_keys"] == 2
    assert result.details == ("old_table", "setup.daemon.bind_host")


def test_runtime_provider_bounds_any_number_and_length_of_ignored_keys(tmp_path) -> None:
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider

    long_stanza = f'[workspace.ws-{"a" * 600}]\n' + ''.join(f'old_{n} = 1\n' for n in range(25))
    (tmp_path / "daecore.toml").write_text('schema_version = 2\n' + long_stanza, encoding="utf-8")

    result = RuntimeConfigurationProvider(tmp_path).observe(
        _health("runtime.configuration.health")
    )

    assert result.counts["ignored_keys"] == 25
    assert len(result.details) == 20 and result.details[-1] == "and 6 more"
    assert all(len(detail) <= 512 for detail in result.details)


@pytest.mark.parametrize(("body", "detail"), [
    ("[setup.daemon]\nport = 0\n", "daecore.toml: setup.daemon.port must be from 1 to 65535"),
    (
        '[ignore]\npatterns = ["#client-acme"]\n',
        "daecore.toml: ignore.patterns contains a non-rule; use TOML comments outside the array",
    ),
    (
        '[setup.codex]\napproval_mode = "client-acme"\n',
        "daecore.toml: setup.codex.approval_mode must be approve or auto",
    ),
    (
        '[workspace."C:/clients/acme"]\n',
        "daecore.toml: workspace stanza names must be workspace ids of the form ws-<id> (see the registry)",
    ),
    # The decoder quotes what was written, so only the position is kept.
    ('["client-acme"]\nx = 1\n["client-acme"]\n', "daecore.toml: invalid TOML (at line 4, column 15)"),
])
def test_runtime_provider_names_an_invalid_setting_without_its_value(tmp_path, body, detail) -> None:
    # Doctor records persist, so the detail carries the key and the rule but
    # neither the value nor the full path.
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider

    (tmp_path / "daecore.toml").write_text("schema_version = 2\n" + body, encoding="utf-8")

    result = RuntimeConfigurationProvider(tmp_path).observe(
        _health("runtime.configuration.health")
    )

    assert (result.verdict, result.reason_code) == (
        ObservationVerdict.FAIL, "configuration_authority_invalid",
    )
    assert result.details == (detail,)


def test_runtime_provider_reports_a_stale_runtime_artifact_for_attention(
    tmp_path, monkeypatch,
) -> None:
    """A pointer to a present runtime whose relay copy fell behind warns and
    names the fix; once the copy matches again the finding clears."""
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider
    from daecore.paths import relay_script_path

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    _intact_runtime(tmp_path, b"# relay v2\n")
    stable = relay_script_path()
    stable.parent.mkdir(parents=True)
    stable.write_bytes(b"# relay v1\n")
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: _VALID_DOCUMENT)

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


def test_storage_provider_reports_a_missing_driver_as_a_damaged_runtime(tmp_path, monkeypatch) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason
    from daecore.storage import database
    from daecore.storage.assurance_provider import StorageEncryptionProvider

    def driver_missing():
        raise database.EncryptedDbUnavailable("this runtime is missing its storage driver")

    (tmp_path / "meta.enc").write_bytes(b"encrypted")
    monkeypatch.setattr(database, "require_storage_driver", driver_missing)
    result = StorageEncryptionProvider(
        tmp_path,
        master_supplier=lambda: pytest.fail("no key is resolved without a storage driver"),
    ).observe(_health("storage.encryption.health"))

    # Not `store_locked`, whose action sends the operator after their key.
    assert (result.verdict, result.reason_code) == (
        ObservationVerdict.FAIL,
        "storage_driver_missing",
    )
    assert "missing its storage driver" in message_for_reason(result.reason_code)
    assert action_for_reason(result.reason_code) == "Run `daecore update`."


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


def test_background_provider_tells_a_busy_service_from_an_unresponsive_one(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        ServiceProbe,
    )

    health = _health("background.services.health")
    busy = BackgroundServicesProvider(
        tmp_path, probe=lambda: ServiceProbe(listening=True, busy=True),
    ).observe(health)
    silent = BackgroundServicesProvider(
        tmp_path, probe=lambda: ServiceProbe(listening=True),
    ).observe(health)

    assert (busy.verdict, busy.reason_code) == (ObservationVerdict.WARN, "service_busy")
    assert (silent.verdict, silent.reason_code) == (
        ObservationVerdict.WARN,
        "service_unresponsive",
    )


def test_background_provider_warns_when_native_memory_items_are_too_large_to_mirror(tmp_path) -> None:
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
            native_items_skipped=2,
        ),
    ).observe(_health("background.services.health"))

    assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, "native_memory_items_skipped")
    assert result.counts["native_items_skipped"] == 2


def _running_models(tmp_path, probe):
    from daecore.daemon.assurance_provider import RunningModelsProvider

    return RunningModelsProvider(tmp_path, probe=probe).observe(_health("background.models.health"))


def test_running_models_names_each_model_the_service_reports_not_serving(tmp_path) -> None:
    """Its own check under Models & hardware, so no other service warning can hide it."""
    from daecore.assurance.contracts import AssuranceArea
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import ServiceProbe
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    assert _health("background.models.health").area is AssuranceArea.MODELS_ACCELERATION
    rows = ('reranker degraded (gpu_provider_failed)', 'classifier recovering (gpu_worker_suspect)')
    # Another warning the background service check would show first changes nothing here.
    result = _running_models(tmp_path, lambda: ServiceProbe(
        listening=True, health_valid=True, pidfile_valid=True, posture_exposed=1, models_not_serving=rows))
    assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, "service_models_not_serving")
    assert result.counts == {"models_not_serving": 2} and result.details == rows
    assert message_for_reason(result.reason_code) != "Service models not serving."
    assert action_for_reason(result.reason_code) is not None
    serving = _running_models(tmp_path, lambda: ServiceProbe(
        listening=True, health_valid=True, pidfile_valid=True, models_not_serving=()))
    assert (serving.verdict, serving.counts, serving.details) == (
        ObservationVerdict.PASS, {"models_not_serving": 0}, ())


def test_running_models_with_no_service_reports_nothing_and_an_unread_one_is_unknown(tmp_path) -> None:
    """Unknown is attention, as for a busy background service: never a pass, never a failed diagnosis."""
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import ServiceProbe
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    offline = _running_models(tmp_path, lambda: ServiceProbe(listening=False))
    assert (offline.verdict, offline.reason_code) == (ObservationVerdict.PASS, "service_on_demand")

    def broken():
        raise OSError("connection reset")

    # Busy, another process, no model report, or a probe that failed.
    for probe in (lambda: ServiceProbe(listening=True, busy=True),
                  lambda: ServiceProbe(listening=True, health_valid=True, pidfile_valid=True),
                  broken):
        unknown = _running_models(tmp_path, probe)
        assert (unknown.verdict, unknown.reason_code) == (ObservationVerdict.WARN, "service_models_unverified")
    assert message_for_reason("service_models_unverified") != "Service models unverified."
    assert action_for_reason("service_models_unverified") is not None


def test_running_models_drops_a_row_that_is_not_one_printable_line(tmp_path) -> None:
    from daecore.daemon.assurance_provider import ServiceProbe

    result = _running_models(tmp_path, lambda: ServiceProbe(
        listening=True, health_valid=True, pidfile_valid=True,
        models_not_serving=('embedder degraded', 'reranker\ndegraded')))
    assert result.counts == {"models_not_serving": 2} and result.details == ('embedder degraded',)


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


@pytest.mark.parametrize("posture,live_updates,expected", [
    (
        {"items": [{"state": "exposed"}, {"state": "private"}, "junk"]},
        {"native_memory": {"skipped": ["a: too large"], "skipped_count": 3}},
        (1, 3),
    ),
    ({"items": "junk"}, {"native_memory": {"skipped_count": True}}, (0, 0)),
    (None, None, (0, 0)),
])
def test_probe_counts_are_read_from_the_authenticated_health_blocks(
    tmp_path, monkeypatch, posture, live_updates, expected,
):
    result, requests = _observe_health(
        tmp_path, monkeypatch, posture=posture, live_updates=live_updates,
    )
    assert (
        result.counts['posture_exposed'],
        result.counts['native_items_skipped'],
    ) == expected
    assert requests == [('GET', '/health', {'X-test': 'ticket'})]


@pytest.mark.parametrize(('given_up_count', 'record_unreadable', 'faults'), [
    (0, False, 0), (2, False, 1), (0, True, 1),
])
def test_corpus_files_the_watcher_gave_up_on_are_a_live_update_fault(
    tmp_path, monkeypatch, given_up_count, record_unreadable, faults,
):
    section = {
        'state': 'active', 'watch_count': 1, 'requested_watch_count': 1, 'blocked_scopes': 0,
        'queue_depth': 0, 'inflight': 0, 'worker_running': True,
    }
    result, _requests = _observe_health(tmp_path, monkeypatch, live_updates={
        'corpus': {**section, 'given_up_count': given_up_count, 'given_up_record_unreadable': record_unreadable},
        'native_memory': section,
        'configuration': {'valid': True},
    })
    assert result.counts['live_update_faults'] == faults


def _observe_health(tmp_path, monkeypatch, **payload_fields):
    """Observe background services through the authenticated health read, with ``payload_fields`` served."""
    import io
    import json
    from contextlib import nullcontext

    from daecore import __version__
    from daecore.daemon.assurance_provider import BackgroundServicesProvider
    from daecore.daemon.pidfile import write_pidfile
    from daecore.relay_support import identity
    from tests._helpers.daemon_tls import fixture_certificate

    write_pidfile(tmp_path / 'daemon.pid', dict(
        schema=identity.protocol.PIDFILE_SCHEMA, state='running', pid=123, host='127.0.0.1', port=12346,
        version=__version__, runtime_fingerprint='test-runtime', started_at=1.0,
        attach_token='test-token', tls_certificate=fixture_certificate(),
    ))
    payload = dict(pid=123, version=__version__, drain={}, **payload_fields)
    requests = []

    def open_health(request, *, timeout, certificate):
        assert request.full_url == 'https://127.0.0.1:12346/health'
        assert certificate == fixture_certificate()
        requests.append((request.get_method(), '/health', dict(request.header_items())))
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr('socket.create_connection', lambda *a, **kw: nullcontext())
    monkeypatch.setattr(identity, 'urlopen', open_health)
    monkeypatch.setattr(identity, 'credential_header_detail', lambda *a, **kw: ({'X-Test': 'ticket'}, ''))
    return BackgroundServicesProvider(tmp_path).observe(_health('background.services.health')), requests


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

    result = provider.observe_campaign(_health("background.services.health"), None)

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "background_state_invalid"


def test_runtime_provider_fails_a_pointer_that_selects_an_incomplete_runtime(
    tmp_path, monkeypatch,
) -> None:
    """A present directory with no relay cannot serve hosts: that is a broken
    selection, not a stale artifact, so the row fails and names the repair."""
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    root = tmp_path / "runtime" / "daecore-1"
    root.mkdir(parents=True)
    (tmp_path / "runtime" / "current").write_text(str(root), encoding="utf-8")
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: _VALID_DOCUMENT)

    result = provider.observe(_health("runtime.configuration.health"))

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "runtime_pointer_broken"


def test_missing_runtime_artifacts_cannot_trigger_the_pointer_only_repair(tmp_path, monkeypatch):
    """That recipe verifies interpreter/distribution layout, not host artifacts."""
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.assurance_runtime.repair import build_builtin_repair_registry
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    _intact_runtime(tmp_path)  # launchable, but its package carries no relay module

    result = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: _VALID_DOCUMENT).observe(
        _health("runtime.configuration.health"),
    )

    assert (result.verdict, result.reason_code) == (
        ObservationVerdict.FAIL, "runtime_artifacts_unavailable",
    )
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
    from daecore.daemon import runtime
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider
    from daecore.paths import relay_script_path

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    _intact_runtime(tmp_path, b"# relay v2\n")
    stable = relay_script_path()
    stable.parent.mkdir(parents=True)
    stable.write_bytes(b"# relay v1\n")
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: _VALID_DOCUMENT)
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
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider
    from daecore.paths import relay_script_path

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    root, _relay = _intact_runtime(tmp_path)  # launchable; no relay module in any layout yet
    stable = relay_script_path()
    stable.parent.mkdir(parents=True)
    stable.write_bytes(b"# completed relay\n")
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: _VALID_DOCUMENT)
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
    from daecore.daemon import runtime
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider
    from daecore.paths import relay_script_path

    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    (tmp_path / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
    _intact_runtime(tmp_path, b"# relay v2\n")
    stable = relay_script_path()
    stable.parent.mkdir(parents=True)
    stable.write_bytes(published_first)
    provider = RuntimeConfigurationProvider(tmp_path, document_loader=lambda path: _VALID_DOCUMENT)
    real = runtime.artifact_currency

    def replaced_during_read(target):
        verdict = real(target)
        stable.write_bytes(published_during)  # lands after custody read the copy
        return verdict

    provider.observe(_health("runtime.configuration.health"))  # learns the inputs
    with mock.patch("daecore.daemon.runtime.artifact_currency", replaced_during_read):
        provider.observe(_health("runtime.configuration.health"))  # the vouched read
    settled = provider.observe(_health("runtime.configuration.health"))

    assert settled.verdict is getattr(ObservationVerdict, expected_after)


@pytest.mark.parametrize('labeling,warn,counts', [
    (None, False, {}),
    ({'state': 'labeling', 'owed': {'inputs': 12, 'retrying': 0}}, False,
     {'labeling_inputs': 12, 'labeling_retrying': 0}),
    ({'state': 'idle', 'owed': {'inputs': 2, 'retrying': 2}}, True,
     {'labeling_inputs': 2, 'labeling_retrying': 2}),
    ({'state': 'failed', 'owed': None}, True, {}),
])
def test_background_provider_distinguishes_optional_labeling_from_failed_work(tmp_path, labeling, warn, counts):
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import BackgroundServicesProvider, ServiceProbe

    result = BackgroundServicesProvider(tmp_path, probe=lambda: ServiceProbe(
        listening=True, health_valid=True, pidfile_valid=True, labeling=labeling,
    )).observe(_health('background.services.health'))
    assert result.verdict is (ObservationVerdict.WARN if warn else ObservationVerdict.PASS)
    assert result.reason_code == ('labeling_incomplete' if warn else 'service_continuity_verified')
    assert {key: value for key, value in result.counts.items() if key.startswith('labeling_')} == counts


def _location(*, damaged=None, disagreeing=()):
    from daecore.home_pointer import HomeLocation

    return lambda: HomeLocation(pointer=Path('control/home.json'), recorded=None if damaged else Path('recorded'),
                                damaged=damaged, disagreeing=disagreeing)


def test_runtime_provider_fails_a_damaged_location_record_and_names_setup(tmp_path, monkeypatch):
    """This Doctor run reached the home through DAECORE_HOME; every program without it cannot."""
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider
    from daecore.doctor.guidance import action_for_reason

    monkeypatch.setattr('daecore.private_files.control_refusal', lambda _path: None)
    provider = RuntimeConfigurationProvider(
        tmp_path, document_loader=lambda _path: pytest.fail('a damaged record precedes settings reads'),
        location=_location(damaged='control/home.json is damaged'),
    )

    result = provider.observe(_health('runtime.configuration.health'))

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == 'home_location_record_damaged'
    assert result.details == ('control/home.json is damaged',)
    assert 'daecore setup' in action_for_reason(result.reason_code)


def test_runtime_provider_warns_when_the_variable_names_another_folder_than_the_record(tmp_path, monkeypatch):
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider

    monkeypatch.setattr('daecore.private_files.control_refusal', lambda _path: None)
    (tmp_path / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
    provider = RuntimeConfigurationProvider(
        tmp_path, document_loader=lambda _path: _VALID_DOCUMENT,
        location=_location(disagreeing=(('saved', Path('elsewhere')),)),
    )

    result = provider.observe(_health('runtime.configuration.health'))

    assert result.verdict is ObservationVerdict.WARN
    assert result.reason_code == 'home_location_override_disagrees'
    assert result.counts['disagreeing_overrides'] == 1
    [detail] = result.details
    assert 'elsewhere' in detail and 'recorded' in detail
