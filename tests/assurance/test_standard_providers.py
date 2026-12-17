from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

# A parsed settings file that carries no ignored keys.
_VALID_DOCUMENT = SimpleNamespace(unknown_keys=())


def test_doctor_reports_one_selected_installation_finding(tmp_path, monkeypatch):
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider
    from daecore.document_extraction import level
    from daecore.paths import relay_script_path
    from daecore.security.key_material import home_identity

    monkeypatch.delenv('DAECORE_SEED_VENV', raising=False)
    monkeypatch.setattr(sys, 'executable', str(tmp_path / 'plain' / 'python'))
    root, relay = _intact_runtime(tmp_path, b'# relay', held=False)
    stable = relay_script_path()
    stable.parent.mkdir(parents=True, exist_ok=True)
    stable.write_bytes(relay.read_bytes())
    home_identity(home=tmp_path, create=True)
    store = level.RuntimeLevel(tmp_path, root)
    doctor = RuntimeConfigurationProvider(tmp_path)
    health = _health('runtime.configuration.health')
    evidence = dict.fromkeys(level.protections(sys.platform), 'denied')
    evidence['network'] = 'allowed'
    assert doctor.observe(health).reason_code == 'decoder_level_unverified'
    store.check(lambda _: {})
    assert doctor.observe(health).reason_code == 'decoder_level_unverified'
    store.check(lambda _: evidence)
    assert doctor.observe(health).reason_code == 'decoder_level_unverified'
    store.check(lambda _: evidence)
    finding = doctor.observe(health)
    assert finding.verdict is ObservationVerdict.WARN and finding.reason_code == 'decoder_level_below'
    assert finding.details == ('The document reader can connect to the network.',)
    evidence['network'] = 'denied'
    store.check(lambda _: evidence)
    assert doctor.observe(health).reason_code == 'runtime_verified'
    evidence['process'] = 'unsupported'
    store.check(lambda _: evidence, force=True)
    store.check(lambda _: evidence)
    finding = doctor.observe(health)
    assert finding.reason_code == 'decoder_level_below'
    assert finding.details == ("This system could not apply the document reader's sandbox.",)


@pytest.mark.parametrize('both', [False, True])
def test_settings_check_reports_the_registry_rename_with_a_manual_fix(tmp_path, monkeypatch, both):
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import SettingsFileProvider
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    monkeypatch.setattr('daecore.private_files.control_refusal', lambda _path: None)
    (tmp_path / 'config.toml').write_bytes(b'registry_version = 3\n')
    if both:
        (tmp_path / 'workspaces.toml').write_bytes(b'registry_version = 3\n')
    provider = SettingsFileProvider(
        tmp_path, document_loader=lambda _path: pytest.fail('rename must precede settings reads'),
    )

    result = provider.observe(_health('runtime.settings.health'))

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == 'workspace_registry_rename_required'
    assert result.details == ()
    assert message_for_reason(result.reason_code) == 'The workspace list still uses its old file name.'
    assert action_for_reason(result.reason_code) == (
        'With Daecore stopped, rename <home>/config.toml to workspaces.toml.'
    )


def _health(health_id: str):
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    return build_builtin_catalog().health_contracts[health_id]


def _intact_runtime(home, relay_bytes=None, *, held=True):
    """A launchable managed runtime selected by ``current``, with an optional relay module."""
    from tests._helpers.runtime_targets import make_runtime_target

    root = make_runtime_target(home, "daecore-1")
    relay = next(root.rglob("daecore/__init__.py")).with_name("relay.py")
    if relay_bytes is not None:
        relay.write_bytes(relay_bytes)
    (home / "runtime" / "current").write_text(str(root), encoding="utf-8")
    if held:
        import sys

        from daecore.document_extraction import level
        from daecore.security.key_material import home_identity

        home_identity(home=home, create=True)
        level.RuntimeLevel(home, root).check(lambda _: dict.fromkeys(level.protections(sys.platform), 'denied'))
    return root, relay


def test_settings_check_fails_a_missing_settings_file(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import SettingsFileProvider

    result = SettingsFileProvider(tmp_path).observe(
        _health("runtime.settings.health")
    )

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "configuration_authority_missing"


def test_settings_check_validates_one_capped_settings_file(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import SettingsFileProvider

    config = tmp_path / "daecore.toml"
    config.write_text("schema_version = 2\n", encoding="utf-8")
    loaded = []
    provider = SettingsFileProvider(
        tmp_path,
        document_loader=lambda path: loaded.append(path) or _VALID_DOCUMENT,
    )

    result = provider.observe(_health("runtime.settings.health"))

    assert result.verdict is ObservationVerdict.PASS
    assert loaded == [config]


def test_settings_check_names_the_keys_the_settings_file_carries_in_vain(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import SettingsFileProvider

    (tmp_path / "daecore.toml").write_text(
        'schema_version = 2\n[old_table]\nvalue = 1\n[setup.daemon]\nbind_host = "x"\n',
        encoding="utf-8",
    )

    result = SettingsFileProvider(tmp_path).observe(
        _health("runtime.settings.health")
    )

    assert (result.verdict, result.reason_code) == (
        ObservationVerdict.WARN, "configuration_keys_ignored",
    )
    assert result.counts["ignored_keys"] == 2
    assert result.details == ("old_table", "setup.daemon.bind_host")


def test_settings_check_bounds_any_number_and_length_of_ignored_keys(tmp_path) -> None:
    from daecore.daemon.assurance_provider import SettingsFileProvider

    long_stanza = f'[workspace.ws-{"a" * 600}]\n' + ''.join(f'old_{n} = 1\n' for n in range(25))
    (tmp_path / "daecore.toml").write_text('schema_version = 2\n' + long_stanza, encoding="utf-8")

    result = SettingsFileProvider(tmp_path).observe(
        _health("runtime.settings.health")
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
def test_settings_check_names_an_invalid_setting_without_its_value(tmp_path, body, detail) -> None:
    # Doctor records persist, so the detail carries the key and the rule but
    # neither the value nor the full path.
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import SettingsFileProvider

    (tmp_path / "daecore.toml").write_text("schema_version = 2\n" + body, encoding="utf-8")

    result = SettingsFileProvider(tmp_path).observe(
        _health("runtime.settings.health")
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
    _intact_runtime(tmp_path, b"# relay v2\n")
    stable = relay_script_path()
    stable.parent.mkdir(parents=True)
    stable.write_bytes(b"# relay v1\n")
    provider = RuntimeConfigurationProvider(tmp_path)

    stale = provider.observe(_health("runtime.configuration.health"))
    stable.write_bytes(b"# relay v2\n")
    current = provider.observe(_health("runtime.configuration.health"))

    assert stale.verdict is ObservationVerdict.WARN
    assert stale.reason_code == "runtime_artifacts_stale"
    assert dict(stale.counts) == {
        "runtime_pointer": 1,
        "stale_artifacts": 1,
        "checked_artifacts": 1,
    }
    assert current.verdict is ObservationVerdict.PASS
    assert current.reason_code == "runtime_verified"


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


def _probe(**fields):
    """A reading of a service that answered as this installation, with ``fields`` overriding it."""
    from daecore.daemon.assurance_provider import ServiceProbe

    return ServiceProbe(**{'listening': True, 'health_valid': True, 'pidfile_valid': True, **fields})


@pytest.mark.parametrize("uninstalled", [False, True])
def test_background_provider_reads_the_uninstall_block_itself(tmp_path, uninstalled) -> None:
    from daecore.daemon.assurance_provider import BackgroundServicesProvider, ServiceProbe
    from daecore.daemon.uninstall_transaction import (
        commit_uninstall_transaction,
        complete_uninstall_transaction,
    )
    from tests.setup.test_install_liveness import staged_uninstall

    if uninstalled:
        record = staged_uninstall()
        commit_uninstall_transaction(record)
        complete_uninstall_transaction(record.transaction_id, disposition="uninstalled")

    result = BackgroundServicesProvider(tmp_path, reading=lambda: ServiceProbe(listening=False)).observe(
        _health("background.services.health"))

    assert result.reason_code == ("service_start_blocked" if uninstalled else "service_on_demand")


def test_background_provider_reports_a_stopped_service_that_an_uninstall_keeps_from_starting(tmp_path) -> None:
    """A stopped service starts on demand only when nothing blocks its start; an uninstall's block does."""
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import BackgroundServicesProvider, ServiceProbe
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    result = BackgroundServicesProvider(
        tmp_path, reading=lambda: ServiceProbe(listening=False), startup_blocked=lambda: True,
    ).observe(_health("background.services.health"))

    # Attention, never a failure: a reinstall runs Doctor while the block still stands.
    assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, "service_start_blocked")
    assert "uninstall" in message_for_reason(result.reason_code)
    assert action_for_reason(result.reason_code) == "Run `daecore setup`."


def test_background_provider_treats_cold_on_demand_service_as_passing(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import BackgroundServicesProvider, ServiceProbe

    result = BackgroundServicesProvider(
        tmp_path, reading=lambda: ServiceProbe(listening=False),
    ).observe(_health("background.services.health"))

    assert result.verdict is ObservationVerdict.PASS
    assert result.reason_code == "service_on_demand"


def test_background_failures_survive_restart_and_clear_after_a_successful_retry(
    tmp_path, daemon_scheduler_authority,
) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import BackgroundTasksProvider
    from daecore.daemon.scheduler import Scheduler

    path = tmp_path / 'scheduler_state.json'
    scheduler = Scheduler(path)

    def fail():
        raise OSError('private source text must not enter task status')

    scheduler.register('artifact_prune', 86400, fail)
    scheduler.replay_overdue(now=100000)
    # Scheduled tasks are read from the saved state alone: no running service is needed.
    provider = BackgroundTasksProvider(tmp_path)
    health = _health('background.tasks.health')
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
    from daecore.daemon.assurance_provider import BackgroundServicesProvider

    result = BackgroundServicesProvider(
        tmp_path, reading=lambda: _probe(version_current=False),
    ).observe(_health("background.services.health"))

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "service_runtime_stale"


def test_background_provider_tells_a_busy_service_from_an_unresponsive_one(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import BackgroundServicesProvider, ServiceProbe

    health = _health("background.services.health")
    busy = BackgroundServicesProvider(
        tmp_path, reading=lambda: ServiceProbe(listening=True, busy=True),
    ).observe(health)
    silent = BackgroundServicesProvider(
        tmp_path, reading=lambda: ServiceProbe(listening=True),
    ).observe(health)

    assert (busy.verdict, busy.reason_code) == (ObservationVerdict.WARN, "service_busy")
    assert (silent.verdict, silent.reason_code) == (
        ObservationVerdict.WARN,
        "service_unresponsive",
    )


def test_background_provider_warns_when_the_daemon_did_not_prove_its_secret(tmp_path) -> None:
    """Only the public tier could be read: the service warns, and each check of its private blocks is not
    checked, never clean."""
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import BackgroundServicesProvider, LiveUpdatesProvider

    unproven = _probe(credential_unproven=True, report={'live_updates': {}})
    result = BackgroundServicesProvider(tmp_path, reading=lambda: unproven).observe(
        _health("background.services.health"))
    live = LiveUpdatesProvider(tmp_path, reading=lambda: unproven).observe(_health("background.live-updates.health"))

    assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, "transport_credential_unproven")
    assert (live.verdict, live.reason_code) == (ObservationVerdict.WARN, "service_not_checked")


def _running_models(tmp_path, reading):
    from daecore.daemon.assurance_provider import RunningModelsProvider

    return RunningModelsProvider(tmp_path, reading=reading).observe(_health("background.models.health"))


def test_running_models_names_each_model_the_service_reports_not_serving(tmp_path) -> None:
    """Its own check under Models & hardware, so no other service warning can hide it."""
    from daecore.assurance.contracts import AssuranceArea
    from daecore.assurance.providers import ObservationVerdict
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    assert _health("background.models.health").area is AssuranceArea.MODELS_ACCELERATION
    models = {'reranker': {'state': 'degraded', 'failure': {'code': 'gpu_provider_failed'}},
              'classifier': {'state': 'recovering', 'recovery': {'failure_code': 'gpu_worker_suspect'}},
              'embedder': {'state': 'ready'}}
    result = _running_models(tmp_path, lambda: _probe(report={'models': models, 'posture': {'items': []}}))
    assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, "service_models_not_serving")
    assert result.counts == {"models_not_serving": 2}
    assert result.details == ('reranker degraded (gpu_provider_failed)', 'classifier recovering (gpu_worker_suspect)')
    assert message_for_reason(result.reason_code) != "Service models not serving."
    assert action_for_reason(result.reason_code) is not None
    serving = _running_models(tmp_path, lambda: _probe(report={'models': {'embedder': {'state': 'ready'}}}))
    assert (serving.verdict, serving.counts, serving.details) == (
        ObservationVerdict.PASS, {"models_not_serving": 0}, ())


def test_a_check_of_the_service_passes_offline_and_is_not_checked_while_unread(tmp_path) -> None:
    """Unknown is attention, as for a busy background service: never a pass, never a failed diagnosis."""
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import ServiceProbe
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    offline = _running_models(tmp_path, lambda: ServiceProbe(listening=False))
    assert (offline.verdict, offline.reason_code) == (ObservationVerdict.PASS, "service_on_demand")

    def broken():
        raise OSError("connection reset")

    # Busy, another process, an older service without the block, a block it could not build, a failed probe.
    for reading in (lambda: ServiceProbe(listening=True, busy=True),
                    lambda: _probe(report={'pid': 1}),
                    lambda: _probe(report={'models': None}),
                    broken):
        unknown = _running_models(tmp_path, reading)
        assert (unknown.verdict, unknown.reason_code) == (ObservationVerdict.WARN, "service_not_checked")
    assert message_for_reason("service_not_checked") != "Service not checked."
    assert action_for_reason("service_not_checked") is not None


def test_running_models_drops_a_row_that_is_not_one_printable_line(tmp_path) -> None:
    models = {'embedder': {'state': 'degraded'}, 'reranker\nx': {'state': 'degraded'}}
    result = _running_models(tmp_path, lambda: _probe(report={'models': models}))
    assert result.counts == {"models_not_serving": 2} and result.details == ('embedder degraded',)


def test_one_service_reading_serves_the_checks_that_run_moments_apart() -> None:
    from daecore.daemon.assurance_provider import ServiceReading

    now, reads = [0.0], []

    def probe():
        reads.append(now[0])
        now[0] += 7.0  # a busy service takes seconds to answer
        if len(reads) == 2:
            raise OSError("reset")
        return _probe()

    reading = ServiceReading(Path('.'), probe=probe, clock=lambda: now[0])
    first = reading()
    # The window starts when the slow read finished, so a check just inside it shares the read.
    now[0] += ServiceReading.REUSE_SECONDS - 1
    assert reading() is first
    now[0] += 1
    # A failed reading is shared the same way, so every check judges the same instant.
    for _ in range(2):
        with pytest.raises(OSError):
            reading()
    assert reads == [0.0, 7.0 + ServiceReading.REUSE_SECONDS]


def _privacy(tmp_path, reading, inspect=None):
    from daecore.daemon.assurance_provider import FolderPrivacyProvider

    def unexpected():
        raise AssertionError('Doctor inspects the files itself only while the service is stopped')

    return FolderPrivacyProvider(tmp_path, reading=reading, inspect=inspect or unexpected).observe(
        _health("background.privacy.health"))


def test_folder_privacy_names_each_private_file_others_can_open(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict

    items = [{'label': 'relay', 'state': 'exposed', 'detail': 'Everyone (read)'},
             {'label': 'pidfile', 'state': 'unverified', 'detail': None},
             {'label': 'home', 'state': 'private'}, 'junk']
    exposed = _privacy(tmp_path, lambda: _probe(report={'posture': {'items': items}}))
    assert (exposed.verdict, exposed.reason_code) == (ObservationVerdict.WARN, "home_posture_exposed")
    assert exposed.counts == {"posture_exposed": 1, "posture_unverified": 1}
    assert exposed.details == ('relay folder: Everyone (read)', 'daemon.pid: unverified')
    unverified = _privacy(tmp_path, lambda: _probe(report={'posture': {'items': items[1:]}}))
    assert (unverified.reason_code, unverified.counts["posture_unverified"]) == ("home_posture_unverified", 1)
    private = _privacy(tmp_path, lambda: _probe(report={'posture': {'items': items[2:3]}}))
    assert (private.verdict, private.reason_code) == (ObservationVerdict.PASS, "home_posture_private")


def test_a_posture_the_service_could_not_inspect_is_not_proven_private(tmp_path) -> None:
    for posture in ({'error': 'access denied'}, {'items': 'junk'}):
        result = _privacy(tmp_path, lambda posture=posture: _probe(report={'posture': posture}))
        assert result.reason_code == "home_posture_unverified"


def test_with_no_service_running_doctor_judges_folder_privacy_itself(tmp_path) -> None:
    from daecore.daemon.assurance_provider import ServiceProbe
    from daecore.security.posture import PostureItem, PostureReport

    def inspect():
        return PostureReport('nt', (PostureItem('home', 'dir', 'exposed', 'BUILTIN\\Users (modify)'),))

    exposed = _privacy(tmp_path, lambda: ServiceProbe(listening=False), inspect)
    assert exposed.reason_code == "home_posture_exposed"
    assert exposed.details == ('Daecore folder: BUILTIN\\Users (modify)',)

    def broken():
        raise OSError('access denied')

    assert _privacy(tmp_path, lambda: ServiceProbe(listening=False), broken).reason_code == "home_posture_unverified"


def test_agent_memory_imports_warns_when_files_are_skipped(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import MemoryImportsProvider
    from daecore.doctor.render import detail_for_counts

    def observe(live_updates):
        return MemoryImportsProvider(tmp_path, reading=lambda: _probe(report={'live_updates': live_updates})).observe(
            _health("background.memory-imports.health"))

    none_failed = {'failures': [], 'failure_count': 0}
    result = observe({'native_memory': {'skipped': ['a: too large'], 'skipped_count': 2, **none_failed}})
    assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, "native_memory_items_skipped")
    # Each skipped file the service shows is named with why, and the count covers those past it.
    assert result.details == ('a: too large',)
    assert detail_for_counts(result.reason_code, result.counts) == "2 files skipped"
    assert observe({'native_memory': {'skipped_count': True, **none_failed}}).verdict is ObservationVerdict.PASS
    assert observe({}).verdict is ObservationVerdict.PASS
    # What a sync could not import is named, whatever was also skipped, and counted past the few shown.
    failed = observe({'native_memory': {'skipped_count': 2, 'failure_count': 6, 'failures': [
        'agent memory sync: stored native records belong to a different source identity']}})
    assert (failed.verdict, failed.reason_code) == (ObservationVerdict.WARN, "native_memory_sync_failed")
    assert failed.details == ('agent memory sync: stored native records belong to a different source identity',)
    assert detail_for_counts(failed.reason_code, failed.counts) == "6 sync failures \u00b7 2 files skipped"
    # A sync the service reports without a readable list of what failed has not been checked, never passed.
    for unreadable in ({}, {'failures': 'unavailable', 'failure_count': 0}, {'failures': ['a'], 'failure_count': 0}):
        result = observe({'native_memory': {'skipped_count': 0, **unreadable}})
        assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, "service_not_checked")


def test_searches_that_keep_running_out_of_time_are_a_warning_with_the_step_they_spend_it_on(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import SearchTimeoutsProvider
    from daecore.doctor.render import detail_for_counts

    def observe(report):
        return SearchTimeoutsProvider(tmp_path, reading=lambda: _probe(report=report)).observe(
            _health("background.search-timeouts.health"))

    result = observe({'search_timeouts': {'count': 3, 'repeating': True, 'last_at': 1.0, 'stage': 'reranking'}})
    assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, "search_timeouts_repeating")
    assert detail_for_counts(result.reason_code, result.counts) == "3 searches timed out in a row"
    assert result.details == ('3 searches in a row ran out of time in the last 30 minutes, the last spending most of '
                              'its time reranking',)
    assert observe({'search_timeouts': {'count': 1, 'repeating': False}}).verdict is ObservationVerdict.PASS
    # A service that cannot say, or says it in a shape this cannot read, is not a pass.
    for unreadable in (None, {}, {'count': 2, 'repeating': True, 'stage': ['reranking']}, {'repeating': True}):
        assert observe({'search_timeouts': unreadable}).reason_code == "service_not_checked"
    assert observe({}).reason_code == "service_not_checked"


@pytest.mark.parametrize(('blocked', 'faults'), [(0, 0), (2, 1)])
def test_blocked_workspace_work_is_a_live_update_fault(tmp_path, monkeypatch, blocked, faults):
    from daecore.daemon.assurance_provider import LiveUpdatesProvider

    section = {
        'state': 'active', 'watch_count': 1, 'requested_watch_count': 1, 'blocked_scopes': 0,
        'queue_depth': 0, 'inflight': 0, 'worker_running': True,
    }
    result, _requests = _observe_health(tmp_path, monkeypatch, LiveUpdatesProvider, 'background.live-updates.health',
                                        live_updates={
        'corpus': {**section, 'blocked_scopes': blocked},
        'native_memory': section,
        'configuration': {'valid': True},
    })
    assert result.counts['live_update_faults'] == faults
    assert result.reason_code == ('live_updates_degraded' if faults else 'live_updates_current')


def test_checks_read_their_blocks_through_one_authenticated_health_read(tmp_path, monkeypatch) -> None:
    from daecore.daemon.assurance_provider import FolderPrivacyProvider

    result, requests = _observe_health(
        tmp_path, monkeypatch, FolderPrivacyProvider, 'background.privacy.health',
        posture={'items': [{'label': 'relay', 'state': 'exposed', 'detail': 'Everyone'}]},
        inspect=lambda: pytest.fail('a running service judges its own files'))
    assert (result.reason_code, result.counts['posture_exposed']) == ('home_posture_exposed', 1)
    assert requests == [('GET', '/health', {'X-test': 'ticket'})]


def _observe_health(tmp_path, monkeypatch, provider_class, health_id, *, inspect=None, **payload_fields):
    """Observe one check of the service through the authenticated health read, with ``payload_fields`` served."""
    import io
    import json
    from contextlib import nullcontext

    from daecore import __version__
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
    options = {'inspect': inspect} if inspect is not None else {}
    return provider_class(tmp_path, **options).observe(_health(health_id)), requests


def test_doctor_validates_the_saved_task_and_pause_state(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        BackgroundStateInspection,
        BackgroundTasksProvider,
        LiveUpdatesProvider,
        ServiceProbe,
    )

    tasks = BackgroundTasksProvider(tmp_path, inspect=lambda: BackgroundStateInspection(task_faults=1))
    result = tasks.observe_campaign(_health("background.tasks.health"), None)
    assert (result.verdict, result.reason_code) == (ObservationVerdict.FAIL, "background_state_invalid")

    def live(state):
        return LiveUpdatesProvider(tmp_path, pauses=lambda: state, reading=lambda: ServiceProbe(listening=False))

    health = _health("background.live-updates.health")
    damaged = live(BackgroundStateInspection(pause_faults=1)).observe_campaign(health, None)
    assert (damaged.verdict, damaged.reason_code) == (ObservationVerdict.FAIL, "live_updates_state_invalid")
    # A pause outlives the service: Doctor names it even while Daecore is stopped.
    paused = live(BackgroundStateInspection(paused_scopes=1)).observe_campaign(health, None)
    assert (paused.verdict, paused.reason_code) == (ObservationVerdict.WARN, "live_updates_degraded")
    # The monitor stays bounded: it reads no saved pauses.
    assert live(BackgroundStateInspection(pause_faults=1)).observe(health).verdict is ObservationVerdict.PASS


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
    root = tmp_path / "runtime" / "daecore-1"
    root.mkdir(parents=True)
    (tmp_path / "runtime" / "current").write_text(str(root), encoding="utf-8")
    provider = RuntimeConfigurationProvider(tmp_path)

    result = provider.observe(_health("runtime.configuration.health"))

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == "runtime_pointer_broken"


def test_a_direct_package_reports_that_its_document_reader_is_paused(tmp_path) -> None:
    """Without a managed runtime the command runs its installed package directly, so no restart can set up the
    sandbox; this is told apart from a sandbox that is not confirmed yet."""
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider
    from daecore.doctor.guidance import action_for_reason

    result = RuntimeConfigurationProvider(tmp_path).observe(_health("runtime.configuration.health"))

    assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, "decoder_level_unmanaged")
    assert action_for_reason(result.reason_code) is None


def test_each_installation_check_reports_its_own_problem(tmp_path, monkeypatch) -> None:
    """A damaged location record, a missing settings file and a broken runtime
    pointer each show on their own row; none hides another."""
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import (
        HomeFolderProvider,
        RuntimeConfigurationProvider,
        SettingsFileProvider,
    )

    monkeypatch.setattr('daecore.private_files.control_refusal', lambda _path: None)
    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    root = tmp_path / "runtime" / "daecore-1"
    root.mkdir(parents=True)
    (tmp_path / "runtime" / "current").write_text(str(root), encoding="utf-8")
    checks = {
        "runtime.folder.health": HomeFolderProvider(tmp_path, location=_location(damaged="record damaged")),
        "runtime.settings.health": SettingsFileProvider(tmp_path),
        "runtime.configuration.health": RuntimeConfigurationProvider(tmp_path),
    }

    seen = {}
    for health_id, provider in checks.items():
        result = provider.observe(_health(health_id))
        seen[health_id] = (result.verdict, result.reason_code)

    assert seen == {
        "runtime.folder.health": (ObservationVerdict.FAIL, "home_location_record_damaged"),
        "runtime.settings.health": (ObservationVerdict.FAIL, "configuration_authority_missing"),
        "runtime.configuration.health": (ObservationVerdict.FAIL, "runtime_pointer_broken"),
    }


def test_missing_runtime_artifacts_cannot_trigger_the_pointer_only_repair(tmp_path, monkeypatch):
    """That recipe verifies interpreter/distribution layout, not host artifacts."""
    import sys

    from daecore.assurance.providers import ObservationVerdict
    from daecore.assurance_runtime.repair import build_builtin_repair_registry
    from daecore.daemon.assurance_provider import RuntimeConfigurationProvider

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.delenv("DAECORE_SEED_VENV", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "plain" / "python"))
    _intact_runtime(tmp_path)  # launchable, but its package carries no relay module

    result = RuntimeConfigurationProvider(tmp_path).observe(_health("runtime.configuration.health"))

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
    _intact_runtime(tmp_path, b"# relay v2\n")
    stable = relay_script_path()
    stable.parent.mkdir(parents=True)
    stable.write_bytes(b"# relay v1\n")
    provider = RuntimeConfigurationProvider(tmp_path)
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
    root, _relay = _intact_runtime(tmp_path)  # launchable; no relay module in any layout yet
    stable = relay_script_path()
    stable.parent.mkdir(parents=True)
    stable.write_bytes(b"# completed relay\n")
    provider = RuntimeConfigurationProvider(tmp_path)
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
    _intact_runtime(tmp_path, b"# relay v2\n")
    stable = relay_script_path()
    stable.parent.mkdir(parents=True)
    stable.write_bytes(published_first)
    provider = RuntimeConfigurationProvider(tmp_path)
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


@pytest.mark.parametrize('report,reason,counts', [
    # A service that has not prepared its memory store yet has no labeler: nothing is owed or failing.
    ({}, 'labeling_not_started', {}),
    ({'labeling': {'state': 'labeling', 'owed': {'inputs': 12, 'retrying': 0}}}, 'labeling_current',
     {'labeling_inputs': 12, 'labeling_retrying': 0}),
    ({'labeling': {'state': 'idle', 'owed': {'inputs': 2, 'retrying': 2}}}, 'labeling_incomplete',
     {'labeling_inputs': 2, 'labeling_retrying': 2}),
    ({'labeling': {'state': 'failed', 'owed': None}}, 'labeling_incomplete', {}),
])
def test_labeling_distinguishes_optional_labeling_from_failed_work(
    isolated_daecore_home, configuration_authority, report, reason, counts,
):
    from daecore.classifier.installation import publish_installation
    from daecore.daemon.assurance_provider import LabelingProvider

    isolated_daecore_home.mkdir(exist_ok=True)
    publish_installation(True)
    result = LabelingProvider(isolated_daecore_home, reading=lambda: _probe(report=report)).observe(
        _health('background.labeling.health'))
    assert result.reason_code == reason
    assert {key: value for key, value in result.counts.items() if key.startswith('labeling_')} == counts


def test_labeling_does_not_apply_without_the_classifier(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import LabelingProvider

    def unread():
        raise AssertionError('without the classifier there is nothing to read')

    result = LabelingProvider(tmp_path, reading=unread).observe(_health('background.labeling.health'))
    assert (result.verdict, result.reason_code) == (ObservationVerdict.NOT_APPLICABLE, 'labeling_not_installed')


def _location(*, damaged=None, disagreeing=()):
    from daecore.home_pointer import HomeLocation

    return lambda: HomeLocation(pointer=Path('control/home.json'), recorded=None if damaged else Path('recorded'),
                                damaged=damaged, disagreeing=disagreeing)


def test_folder_check_fails_a_damaged_location_record_and_names_setup(tmp_path, monkeypatch):
    """This Doctor run reached the home through DAECORE_HOME; every program without it cannot."""
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import HomeFolderProvider
    from daecore.doctor.guidance import action_for_reason

    monkeypatch.setattr('daecore.private_files.control_refusal', lambda _path: None)
    provider = HomeFolderProvider(
        tmp_path,
        location=_location(damaged='control/home.json is damaged'),
    )

    result = provider.observe(_health('runtime.folder.health'))

    assert result.verdict is ObservationVerdict.FAIL
    assert result.reason_code == 'home_location_record_damaged'
    assert result.details == ('control/home.json is damaged',)
    assert 'daecore setup' in action_for_reason(result.reason_code)


def test_folder_check_warns_when_the_variable_names_another_folder_than_the_record(tmp_path, monkeypatch):
    from daecore.assurance.providers import ObservationVerdict
    from daecore.daemon.assurance_provider import HomeFolderProvider

    monkeypatch.setattr('daecore.private_files.control_refusal', lambda _path: None)
    provider = HomeFolderProvider(
        tmp_path,
        location=_location(disagreeing=(('saved', Path('elsewhere')),)),
    )

    result = provider.observe(_health('runtime.folder.health'))

    assert result.verdict is ObservationVerdict.WARN
    assert result.reason_code == 'home_location_override_disagrees'
    assert result.counts['disagreeing_overrides'] == 1
    [detail] = result.details
    assert 'elsewhere' in detail and 'recorded' in detail


@pytest.mark.parametrize("check", ["labeling", "agent app setup"])
def test_each_watching_check_notices_its_file_changing_after_it_ran(tmp_path, check) -> None:
    """The background service re-runs a check when a file it judged changes. A check that
    never noted its file while running would report no change forever."""
    from daecore.daemon.assurance_provider import LabelingProvider
    from daecore.setup.assurance_provider import HostInspection, HostIntegrationsProvider

    if check == "labeling":
        watched = tmp_path / "classifier-installation.json"
        provider = LabelingProvider(tmp_path, reading=_probe)
        health = _health("background.labeling.health")
    else:
        watched = tmp_path / "agent-app-settings.json"
        provider = HostIntegrationsProvider(inspector=lambda: HostInspection(
            managed_hosts=1, targets=1, drifted_targets=0, customized_targets=0, planning_failures=0,
            identity_digest="b" * 64, target_paths=(watched,)))
        health = _health("host.integrations.health")
    assert provider.evidence_changed_at() is None

    provider.observe(health)
    assert provider.evidence_changed_at() is None
    watched.write_text("changed", encoding="utf-8")

    assert provider.evidence_changed_at() is not None
