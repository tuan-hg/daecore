"""Normal-update data/maintenance boundary tests; model inference is isolated."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import runtime, update
from daecore.daemon import update_transaction as transaction
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.inference import profile
from daecore.inference.accelerator import runtime_install_plan
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope


@pytest.fixture
def installation(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    from tests._authority_fixtures import write_authority

    write_authority(home)
    endpoint = socket.socket()
    endpoint.bind(("127.0.0.1", 0))
    monkeypatch.setenv("DAECORE_DAEMON_PORT", str(endpoint.getsockname()[1]))
    candidate = home / "runtime" / "daecore-0.2.0-candidate"
    old = home / "runtime" / "daecore-0.2.0-old"
    candidate.mkdir(parents=True)
    old.mkdir()
    monkeypatch.setattr("daecore.daemon.identity.installed_payload_sha256", lambda _: "a" * 64)
    monkeypatch.setattr(
        "daecore.daemon.identity.runtime_fingerprint_for_install", lambda _: "b" * 32
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.ensure_runtime_provider", lambda *a, **kw: None
    )
    monkeypatch.setattr(update, "refresh_stable_relay", lambda _: None)
    selected = profile.profile_for_mode("cpu")
    with operation_scope(
        INTERNAL_OPERATION_TYPES["execution-profile-transition"], initiator=Initiator.INTERNAL
    ):
        runtime.flip_to(old)
        record = profile.write_activation(
            requested_mode="cpu",
            requested_source="explicit",
            profile=selected,
            runtime_target=str(old),
            onnx_runtime_version=runtime_install_plan("cpu").runtime_version,
            selection_reason="test predecessor",
            verification_detail="test native boundary",
        )
        receipt = update.UpdateState("published", "0.2.0", str(old), checked_at=1.0)
        update.write_update_state(receipt)
    requested = SimpleNamespace(
        candidate_version="0.2.0",
        predecessor_exe=str(old / "Scripts" / "daecore.exe"),
        requested_mode="cpu",
        requested_source="explicit",
        skip_models=True,
        restart_daemon=False,
        new_update_state=update.update_state_payload(
            update.UpdateState("published", "0.2.0", str(candidate), checked_at=2.0)
        ),
    )
    journal_id = transaction.prepare_request(requested, candidate)
    payload, directory = transaction._read_request(journal_id)
    yield SimpleNamespace(
        home=home,
        old=old,
        candidate=candidate,
        record=record,
        receipt=receipt,
        payload=payload,
        directory=directory,
    )
    endpoint.close()


def test_empty_installation_update_checkpoints_before_selecting_and_reopens(installation):
    item = installation
    transaction._execute(item.payload, item.directory)
    state = transaction._state(item.directory)
    assert state["checkpoint"]["empty"]
    assert Path(state["checkpoint"]["path"]).is_dir()
    assert state["data_verified"] and state["decided"]
    assert state["projection"]["memory_records"] == 0
    assert runtime.current_target() == item.candidate
    assert profile.load_state_strict().active_runtime["runtime_target"] == str(item.candidate)
    assert not read_maintenance_status().active
    assert not transaction.active_path().exists()
    assert json.loads((item.directory / "result.json").read_text())["status"] == "committed"


def test_save_between_preparation_and_fence_cannot_commit_a_different_index(installation, monkeypatch):
    import tomlkit

    from daecore.daemon.maintenance import fence as fence_module

    item = installation
    active = item.home / 'daecore.toml'
    enter = fence_module.enter_offline_maintenance
    authored = []

    def save_before_fence(config, **kwargs):
        document = tomlkit.parse(active.read_text(encoding='utf-8'))
        document['index'] = {'path': str(item.home / 'operator-index.db')}
        authored.append(tomlkit.dumps(document).encode())
        active.write_bytes(authored[-1])
        return enter(config, **kwargs)

    monkeypatch.setattr(fence_module, 'enter_offline_maintenance', save_before_fence)
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_text())
    assert result['status'] == 'failed-restored'
    assert 'configuration changed during update preparation' in result['detail']
    assert runtime.current_target() == item.old
    assert not transaction._state(item.directory).get('preimage_sha256')
    assert active.read_bytes() == authored[0]
    assert not read_maintenance_status().active
    assert not transaction.active_path().exists()


@pytest.mark.parametrize('retired_file,retired_bytes', [
    ('daecore.toml', b'\n[fusion]\nmode="rrf"\n'),
    ('daecore.toml.last-valid', b'\n[fusion]\nmode="rrf"\n'),
    ('daecore.toml.last-valid', b'\n[broken recovery copy'),
])
def test_current_runtime_update_routes_configuration_debt_to_native_transaction(
    installation, monkeypatch, capsys, retired_file, retired_bytes,
):
    from daecore import __version__
    from daecore.cli import drift_commands, exit_codes, update_commands

    item = installation
    active = item.home / 'daecore.toml'
    retired = item.home / retired_file
    retired.write_bytes(active.read_bytes() + retired_bytes)
    original = retired.read_bytes()
    code = drift_commands.cmd_drift_plan(None)
    output = capsys.readouterr().out
    assert code == exit_codes.DRIFT
    assert retired.read_bytes() == original
    payload = json.loads(output)
    assert payload['planned'] == [{'name': 'configuration', 'command': ['update']}]
    # Exercise the actual protocol parser; only its process transport is replaced.
    monkeypatch.setattr(update_commands.subprocess, 'run', lambda *a, **kw: SimpleNamespace(
        returncode=code, stdout=output,
    ))
    actions = update_commands._remaining_reconcile_rules(
        str(item.old / 'Scripts' / 'daecore.exe'), str(item.home), expected_version=__version__,
    )
    assert actions == [update_commands._ReconcileAction('configuration', ('update',))]
    transaction.active_path().unlink()  # discard the fixture's unstarted newer-runtime request
    monkeypatch.setattr(transaction, 'verify_protocol', lambda _: None)
    journals = []

    def dispatch(*, update_lock, journal_id):
        request, directory = transaction._read_request(journal_id)
        journals.append(journal_id)
        transaction._execute(request, directory)
        result = json.loads((directory / 'result.json').read_text())
        return SimpleNamespace(status=result['status'], detail=result['detail'])

    monkeypatch.setattr(transaction, 'dispatch', dispatch)
    ok, error = update_commands._converge_data_migrations(
        str(item.old / 'Scripts' / 'daecore.exe'), actions, expected_version=__version__,
        update_lock=None, skip_models=True, restart_daemon=False,
    )
    assert ok and error is None and len(journals) == 1
    assert runtime.current_target() == item.old
    assert b'[fusion]' not in active.read_bytes()
    assert active.read_bytes() == (item.home / 'daecore.toml.last-valid').read_bytes()
    assert drift_commands.cmd_drift_plan(None) == exit_codes.OK
    assert not read_maintenance_status().active


@pytest.mark.parametrize('rollback', [False, True])
def test_update_recovers_when_configuration_publication_loses_its_process(
    installation, monkeypatch, rollback,
):
    item = installation
    # The fixture supplies inert runtime directories; recovery still checks
    # the candidate process identity before admitting its actual transaction.
    monkeypatch.setattr(transaction.sys, 'prefix', str(item.candidate))
    active = item.home / 'daecore.toml'
    original = active.read_bytes() + b'\n[fusion]\nmode="rrf"\n'
    active.write_bytes(original)
    rename = Path.rename
    stopped = []

    def interrupt_after_claim(path, destination):
        result = rename(path, destination)
        if path == active and not stopped:
            stopped.append(True)
            raise SystemExit('process ended after config custody')
        return result

    monkeypatch.setattr(Path, 'rename', interrupt_after_claim)
    with pytest.raises(SystemExit):
        transaction._execute(item.payload, item.directory)
    assert not active.exists()
    assert read_maintenance_status().active
    if rollback:
        state = transaction._state(item.directory)
        state['decision'] = 'rollback'
        transaction._write(item.directory / 'state.json', state)
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_text())
    assert result['status'] == ('failed-restored' if rollback else 'committed')
    assert active.read_bytes() == (original if rollback else original.split(b'\n[fusion]')[0] + b'\n')
    assert runtime.current_target() == (item.old if rollback else item.candidate)
    assert not read_maintenance_status().active
    assert not transaction.active_path().exists()
    assert not (item.directory / 'configuration-claims').exists()


@pytest.mark.parametrize('rollback', [False, True])
def test_normal_update_retires_configuration_with_exact_failure_rollback(installation, monkeypatch, rollback):
    item = installation
    active = item.home / 'daecore.toml'
    recovery = item.home / 'daecore.toml.last-valid'
    original = active.read_bytes() + b'\n# Authored tuning\n[fusion]\nmode = "tm2c2"\nalpha = 0.3\n'
    old_recovery = b'# Previous valid save\nschema_version = 2\n'
    active.write_bytes(original)
    recovery.write_bytes(old_recovery)
    converge = transaction._converge_data
    calls = []

    def inspect_configuration(config, fence):
        calls.append(True)
        assert b'[fusion]' not in active.read_bytes()
        assert b'# Authored tuning' in active.read_bytes()
        assert active.read_bytes() == recovery.read_bytes()
        result = converge(config, fence)
        if rollback:
            raise RuntimeError('fault after configuration conversion')
        return result

    monkeypatch.setattr(transaction, '_converge_data', inspect_configuration)
    transaction._execute(item.payload, item.directory)
    assert calls == [True]
    assert not read_maintenance_status().active
    if rollback:
        assert runtime.current_target() == item.old
        assert active.read_bytes() == original
        assert recovery.read_bytes() == old_recovery
    else:
        assert runtime.current_target() == item.candidate
        assert b'[fusion]' not in active.read_bytes()
        assert active.read_bytes() == recovery.read_bytes()
    assert not transaction.active_path().exists()
    assert json.loads((item.directory / "result.json").read_text())["status"] == (
        'failed-restored' if rollback else 'committed'
    )


@pytest.mark.parametrize('skip_models,restart_daemon', [(False, True), (True, False)])
def test_current_package_data_convergence_preserves_options_and_probes_before_handoff(
    installation, monkeypatch, skip_models, restart_daemon,
):
    from daecore.cli import update_commands
    from daecore.daemon.activation import ActivationOutcome, _candidate_exe

    item = installation
    order, requests = [], []
    monkeypatch.setattr(transaction, 'verify_protocol', lambda candidate: order.append('protocol'))

    def prepare(request, candidate):
        order.append('request')
        requests.append(request)
        assert candidate == item.old
        return 'a' * 32

    def dispatch(**kwargs):
        order.append('dispatch')
        assert kwargs['journal_id'] == 'a' * 32
        return ActivationOutcome('committed', 'verified')

    monkeypatch.setattr(transaction, 'prepare_request', prepare)
    monkeypatch.setattr(transaction, 'dispatch', dispatch)
    result = update_commands._converge_data_migrations(
        _candidate_exe(item.old),
        [update_commands._ReconcileAction('classifier', ('memory', 'reclassify'))],
        expected_version='0.2.0', update_lock=object(),
        skip_models=skip_models, restart_daemon=restart_daemon,
    )
    assert result == (True, None)
    assert order == ['protocol', 'request', 'dispatch']
    assert requests[0].skip_models is skip_models
    assert requests[0].restart_daemon is restart_daemon


def test_clean_failure_restores_predecessor_and_never_reports_success(installation, monkeypatch):
    item = installation

    def fail(*args):
        raise RuntimeError("injected projection failure")

    monkeypatch.setattr(transaction, "_converge_data", fail)
    transaction._execute(item.payload, item.directory)
    state = transaction._state(item.directory)
    assert state["rolled_back"] and state["decided"]
    assert runtime.current_target() == item.old
    from daecore.daemon.activation import _profile_payload_matches

    assert _profile_payload_matches(profile.load_state_strict().payload(), item.record.payload())
    assert update.read_update_state() == item.receipt
    assert not read_maintenance_status().active
    result = json.loads((item.directory / "result.json").read_text())
    assert result["status"] == "failed-restored"
    assert "injected projection failure" in result["detail"]


def test_candidate_mutation_refuses_before_entering_maintenance(installation, monkeypatch):
    monkeypatch.setattr("daecore.daemon.identity.installed_payload_sha256", lambda _: "c" * 64)
    with pytest.raises(RuntimeError, match="candidate bytes changed"):
        transaction._read_request(installation.payload["id"])
    assert runtime.current_target() == installation.old
    assert not read_maintenance_status().active


@pytest.mark.parametrize("invalid", ["candidate", "skip_models", "requested_mode", "new_update_state"])
def test_invalid_request_never_publishes_a_blocking_handoff(installation, invalid):
    item = installation
    transaction.active_path().unlink()
    request = SimpleNamespace(**item.payload)
    candidate = item.candidate
    if invalid == "candidate":
        candidate = item.home / "pipx" / "venvs" / "daecore"
    elif invalid == "new_update_state":
        request.new_update_state = {**request.new_update_state, "runtime_target": str(item.old)}
    else:
        setattr(request, invalid, "invalid")
    existing = set(item.directory.parent.iterdir())
    with pytest.raises((RuntimeError, ValueError)):
        transaction.prepare_request(request, candidate)
    assert not transaction.active_path().exists()
    assert set(item.directory.parent.iterdir()) == existing
    transaction.prepare_request(SimpleNamespace(**item.payload), item.candidate)


@pytest.mark.parametrize("failure", ["checkpoint", "snapshot", "seal"])
def test_failed_preparation_reopens_unchanged_predecessor(installation, monkeypatch, failure):
    from daecore.backup import core
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    item = installation
    def fail(*a, **kw):
        raise OSError("snapshot storage unavailable")

    if failure == "checkpoint":
        monkeypatch.setattr(CanonicalCheckpointEngine, "ensure_pre_mutation", fail)
    elif failure == "snapshot":
        def partial_snapshot(config, staging, **kw):
            (staging / 'partial').write_bytes(b'incomplete snapshot')
            fail()
        monkeypatch.setattr(core, "_snapshot_restore_targets", partial_snapshot)
    else:
        write = transaction._write
        def fail_seal(path, value):
            if path.name == "state.json" and value.get("preimage_sha256"):
                fail()
            write(path, value)
        monkeypatch.setattr(transaction, "_write", fail_seal)

    transaction._execute(item.payload, item.directory)
    state = transaction._state(item.directory)
    assert state["rolled_back"] and state["decided"]
    assert not state.get("preimage_sha256")
    assert runtime.current_target() == item.old
    assert update.read_update_state() == item.receipt
    assert not read_maintenance_status().active
    assert not transaction.active_path().exists()
    assert not (item.directory / ".preimage-stage").exists()
    assert not (item.directory / "preimage").exists()
    result = json.loads((item.directory / "result.json").read_text())
    assert result["status"] == "failed-restored"
    assert "snapshot storage unavailable" in result["detail"]


def test_preparation_failure_cannot_reopen_changed_canonical_state(installation, monkeypatch):
    from dataclasses import replace

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.daemon.maintenance.identity import capture_installation_identity

    capture = capture_installation_identity
    def corrupt(*a, **kw):
        monkeypatch.setattr(
            "daecore.daemon.maintenance.verification.capture_installation_identity",
            lambda config: replace(capture(config), store_semantic_sha256="f" * 64),
        )
        raise OSError("preparation failed")

    monkeypatch.setattr(CanonicalCheckpointEngine, "ensure_pre_mutation", corrupt)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        transaction._execute(installation.payload, installation.directory)
    assert read_maintenance_status().active
    assert transaction.active_path().exists()


@pytest.mark.parametrize('failure', ['config', 'provider'])
def test_failure_before_maintenance_allows_a_fresh_update(installation, monkeypatch, failure):
    item = installation
    target = (
        'daecore.config.update.prepare_configuration' if failure == 'config'
        else 'daecore.inference.accelerator.ensure_runtime_provider'
    )
    def fail(*a, **kw):
        raise RuntimeError('preflight unavailable')
    with monkeypatch.context() as patch:
        patch.setattr(target, fail)
        transaction._execute(item.payload, item.directory)
    assert not transaction.active_path().exists()
    assert not read_maintenance_status().active
    assert runtime.current_target() == item.old
    assert json.loads((item.directory / 'result.json').read_text())['status'] == 'failed'
    transaction.prepare_request(SimpleNamespace(**item.payload), item.candidate)


def test_protocol_probe_executes_installed_bytes_even_from_a_shadow_checkout(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess
    import venv

    import packaging

    from daecore.daemon.activation import _candidate_exe

    candidate = tmp_path / "candidate"
    venv.EnvBuilder(with_pip=False).create(candidate)
    site = (
        candidate / "Lib" / "site-packages"
        if os.name == "nt"
        else next(candidate.glob("lib/python*/site-packages"))
    )
    shutil.copytree(
        Path(transaction.__file__).parents[1],
        site / "daecore",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        Path(packaging.__file__).parent,
        site / "packaging",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shadow = tmp_path / "shadow"
    (shadow / "daecore").mkdir(parents=True)
    (shadow / "daecore" / "__init__.py").write_text(
        "raise RuntimeError('shadow checkout executed')\n"
    )
    monkeypatch.chdir(shadow)
    exposed = subprocess.run(
        [_candidate_exe(candidate, "python"), "-m", transaction.__name__, "--protocol"],
        capture_output=True,
        text=True,
        timeout=30,
        env=transaction._child_environment(),
    )
    assert exposed.returncode != 0 and "shadow checkout executed" in exposed.stderr
    transaction.verify_protocol(candidate)


@pytest.mark.parametrize(
    "rollback,restart,disabled",
    [(False, False, False), (False, True, True), (False, True, False), (True, False, False)],
)
@pytest.mark.parametrize('restart_service', [False, True])
def test_daemon_completion_honors_intent_without_reversing_decided_data(
    installation,
    monkeypatch,
    rollback,
    restart,
    disabled,
    restart_service,
):
    from daecore.daemon import activation

    item = installation
    item.payload["restart_daemon"] = restart
    capture = transaction._capture_preimage

    def previous_daemon(config, request, directory, state, fence):
        capture(config, request, directory, state, fence)
        # Isolate the external service boundary while keeping the real
        # checkpoint, mutation, decision and reopen sequence.
        state["daemon_was_running"] = True
        transaction._write(directory / "state.json", state)

    monkeypatch.setattr(transaction, "_capture_preimage", previous_daemon)
    monkeypatch.setattr(
        "daecore.daemon.spawn_guard.user_disabled_spawn_refusal",
        lambda: "disabled" if disabled else None,
    )
    if rollback:
        monkeypatch.setattr(
            transaction,
            "_converge_data",
            lambda *args: (_ for _ in ()).throw(RuntimeError("migration refused")),
        )
    starts = []

    def cannot_start(exe):
        assert not read_maintenance_status().active
        assert transaction._state(item.directory)["decided"]
        starts.append(exe)
        return False

    monkeypatch.setattr(activation, "restart_runtime_daemon", cannot_start)
    transaction._execute(item.payload, item.directory, restart_service=restart_service)
    expected_target = item.old if rollback else item.candidate
    assert runtime.current_target() == expected_target
    should_start = restart_service and (restart or rollback) and not disabled
    assert starts == ([activation._candidate_exe(expected_target)] if should_start else [])
    result = json.loads((item.directory / "result.json").read_text())
    expected_status = (
        ("restoration-failed" if rollback else "committed-incomplete")
        if should_start
        else ("failed-restored" if rollback else "committed")
    )
    assert result["status"] == expected_status
    assert transaction.active_path().exists() == should_start


def test_completed_update_never_replays_a_checkpoint_after_new_writes(installation, monkeypatch):
    item = installation
    transaction._execute(item.payload, item.directory)
    # Repeated completion is permitted after a failed daemon startup. It must
    # preserve all newly accepted content and never execute data migration.
    from tests.memory.test_reclassification import _read_record, _seed_unstamped

    args = SimpleNamespace(dry_run=False, json=False)
    accepted_id = _seed_unstamped(args, label="accepted after reopening")
    before = _read_record(args, accepted_id).to_dict()
    monkeypatch.setattr(
        transaction, "_converge", lambda *args: pytest.fail("replayed committed update")
    )
    monkeypatch.setattr(
        transaction, "_rollback", lambda *args: pytest.fail("restored historical checkpoint")
    )
    # _execute consumes a validated request; restore only its dispatch marker.
    transaction._write(
        transaction.active_path(),
        {"schema": 1, "id": item.payload["id"], "request_sha256": transaction._sha(item.payload)},
    )
    transaction._execute(item.payload, item.directory)
    assert _read_record(args, accepted_id).to_dict() == before
    assert runtime.current_target() == item.candidate


@pytest.mark.parametrize(
    "role,state,expected",
    [
        ("embedder", "failed", "failed-restored"),
        ("classifier", "degraded", "failed-restored"),
        ("reranker", "degraded", "committed"),
        ("reranker", "failed", "failed-restored"),
    ],
)
def test_only_supported_optional_model_degradation_can_commit(
    installation, monkeypatch, role, state, expected
):
    from daecore.inference.model.prepare import PrepareResult, RolePrepareOutcome

    item = installation
    item.payload["skip_models"] = False
    outcomes = tuple(
        RolePrepareOutcome(name, state if name == role else "ready", name + " proof")
        for name in ("embedder", "reranker", "classifier")
    )
    monkeypatch.setattr(
        "daecore.inference.model.prepare.prepare_models", lambda config: PrepareResult(outcomes)
    )
    transaction._execute(item.payload, item.directory)
    assert json.loads((item.directory / "result.json").read_text())["status"] == expected
    assert not read_maintenance_status().active
    assert runtime.current_target() == (item.candidate if expected == "committed" else item.old)


def test_missing_model_roles_cannot_be_treated_as_a_ready_preparation(installation, monkeypatch):
    from daecore.inference.model.prepare import PrepareResult

    item = installation
    item.payload["skip_models"] = False
    monkeypatch.setattr(
        "daecore.inference.model.prepare.prepare_models", lambda config: PrepareResult(())
    )
    transaction._execute(item.payload, item.directory)
    assert json.loads((item.directory / "result.json").read_text())["status"] == "failed-restored"
    assert runtime.current_target() == item.old


def test_failed_first_adoption_restores_an_absent_profile(installation, monkeypatch):
    item = installation
    with operation_scope(
        INTERNAL_OPERATION_TYPES["execution-profile-transition"], initiator=Initiator.INTERNAL
    ):
        profile.remove_state()
    monkeypatch.setattr("daecore.inference.accelerator.detect_runtime_mode", lambda python: "cpu")
    monkeypatch.setattr(
        transaction,
        "_converge_data",
        lambda *args: (_ for _ in ()).throw(RuntimeError("migration refused")),
    )
    transaction._execute(item.payload, item.directory)
    assert profile.load_state_strict() is None
    assert runtime.current_target() == item.old
    assert json.loads((item.directory / "result.json").read_text())["status"] == "failed-restored"


@pytest.mark.parametrize("missing_stamp", [False, True])
def test_readable_base_index_is_rebuilt_under_update_without_losing_source_content(
    installation,
    monkeypatch,
    missing_stamp,
):
    import shutil

    from daecore import storage
    from daecore.config.loader import load_config
    from daecore.inference import classifier
    from daecore.reconcile import RECONCILE_RULES, package_fingerprints, plan_current
    from daecore.retrieval import indexer
    from daecore.storage import index_generations as gens
    from daecore.workspace.registry import load_registry, register_workspace
    from tests.indexing.test_global_build import (
        _entry,
        _FakeEmbedder,
        _make_workspace,
        _sync_stanzas,
    )
    from tests.memory.test_reclassification import _Classifier

    item = installation
    workspace = item.home / "fixture-workspace"
    _make_workspace(
        workspace,
        doc_name="update.md",
        body="# Update invariant\n\nAccepted source content must survive index publication.\n",
    )
    register_workspace(_entry("ws-update", workspace, "update"))
    _sync_stanzas()
    config = load_config()

    class Model(_Classifier):
        version = classifier.CLASSIFIER_BUNDLE.classifier_version

        def release(self):
            pass

    monkeypatch.setattr(classifier, "load_default", lambda *args, **kwargs: Model())
    monkeypatch.setattr(indexer, "make_embedder", lambda **kwargs: _FakeEmbedder())
    from daecore.retrieval.build import identity as build_identity
    from tests._helpers.chunk_geometry import character_geometry

    # Inference is controlled above; bind its artifact identity and geometry
    # to local fixture bytes too. This test proves update/rebuild publication.
    bundle = item.home / 'test-embedder'
    bundle.mkdir()
    (bundle / 'model.onnx').write_bytes(b'controlled update model')
    monkeypatch.setattr(build_identity, 'stage_embedder_bundle', lambda _model: bundle)
    monkeypatch.setattr(build_identity, 'passage_geometry_for_config', lambda *a, **kw: character_geometry())
    with operation_scope("daecore.cli.refresh", initiator=Initiator.INTERNAL):
        indexer.build_global_index(config, load_registry())
    conn = storage.open_db(config.index_path)
    try:
        for name, value in package_fingerprints(RECONCILE_RULES, config=config).items():
            storage.set_meta(conn, name, value)
        if missing_stamp:
            storage.delete_meta(conn, 'corpus_embed_realization')
        conn.commit()
        before = [
            tuple(row)
            for row in conn.execute(
                "SELECT source_uid, content FROM chunks WHERE memory_id IS NULL ORDER BY source_uid, content"
            )
        ]
    finally:
        conn.close()
    assert before
    # Represent the supported pre-generation base-file state using the same
    # valid encrypted payload. Activated malformed pointers remain a refusal.
    shutil.copyfile(gens.resolve_index_path(config.index_path), config.index_path)
    gens.pointer_path(config.index_path).unlink()
    gens.generation_activation_marker(config.index_path).unlink()
    assert gens.read_pointer(config.index_path) is None
    assert bool(plan_current(config)) is missing_stamp
    transaction._execute(item.payload, item.directory)
    assert runtime.current_target() == item.candidate, transaction._state(item.directory)
    assert gens.read_pointer(config.index_path) is not None
    assert plan_current(config) == ()
    conn = storage.open_db_readonly(config.index_path, allow_wal=True)
    try:
        assert [
            tuple(row)
            for row in conn.execute(
                "SELECT source_uid, content FROM chunks WHERE memory_id IS NULL ORDER BY source_uid, content"
            )
        ] == before
    finally:
        conn.close()


@pytest.mark.parametrize("failed_write", ["forward", "rollback"])
def test_lost_profile_publication_cannot_pass_readback(installation, monkeypatch, failed_write):
    item = installation
    restore = profile.restore_record

    def lost(record, *args, **kwargs):
        is_candidate = record.active_runtime["runtime_target"] == str(item.candidate)
        if (failed_write == "forward" and is_candidate) or (
            failed_write == "rollback" and not is_candidate
        ):
            return record
        return restore(record, *args, **kwargs)

    monkeypatch.setattr(profile, "restore_record", lost)
    if failed_write == "rollback":
        monkeypatch.setattr(
            transaction,
            "_converge_data",
            lambda *args: (_ for _ in ()).throw(RuntimeError("projection failed")),
        )
        with pytest.raises(RuntimeError, match="predecessor profile did not read back"):
            transaction._execute(item.payload, item.directory)
        assert read_maintenance_status().active
        assert transaction.active_path().exists()
    else:
        transaction._execute(item.payload, item.directory)
        assert (
            json.loads((item.directory / "result.json").read_text())["status"] == "failed-restored"
        )
        assert runtime.current_target() == item.old


@pytest.mark.parametrize("fail_after_restamp", [False, True])
@pytest.mark.parametrize("current_anchors", [False, True])
@pytest.mark.parametrize('predecessor_schema', [False, True])
def test_update_restamps_both_populations_preserves_vectors_and_rolls_back_together(
    installation,
    monkeypatch,
    fail_after_restamp,
    current_anchors,
    predecessor_schema,
):
    from daecore import storage
    from daecore.inference import classifier
    from daecore.inference.model.registry import embed_model_fingerprint
    from daecore.memory.index_projection import project_record
    from daecore.memory.store import MemoryStore
    from tests.memory.test_reclassification import (
        _allow_current_test_workspace_configs,
        _Classifier,
        _config,
        _read_chunk,
        _read_record,
        _seed_corpus_chunk,
        _seed_unstamped,
    )

    item = installation
    args = SimpleNamespace(dry_run=False, json=False)
    config = _config(args)
    record_id = _seed_unstamped(args, label="update memory")
    chunk_id = _seed_corpus_chunk(
        args, source_path="docs/update.md", content="Corpus update invariant."
    )
    _allow_current_test_workspace_configs(args, monkeypatch)

    class Model(_Classifier):
        version = classifier.CLASSIFIER_BUNDLE.classifier_version

    monkeypatch.setattr(classifier, "load_default", lambda: Model())
    store = MemoryStore(config, create=False)
    try:
        conn = storage.open_db(config.index_path)
        try:
            active = profile.active_profile().profile
            corpus = active.placement(profile.ModelRole.CORPUS_EMBEDDING)
            query = active.placement(profile.ModelRole.QUERY_EMBEDDING)
            for name, value in {
                "embedder_fingerprint": embed_model_fingerprint(config.embedder_model),
                "embed_compat_contract": active.embedding_compatibility.contract_id,
                "corpus_embed_provider": corpus.provider,
                "corpus_embed_realization": corpus.realization,
                "query_embed_realization": query.realization,
            }.items():
                storage.set_meta(conn, name, value)
            project_record(
                conn,
                store.get(record_id),
                [0.125] * storage.infer_embed_dim(config.embedder_model),
                consent={},
            )
            if current_anchors:
                from daecore.memory.facet_restamp import write_store_meta

                with operation_scope(
                    INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL,
                ):
                    write_store_meta(store, 'classifier_version', Model.version)
                storage.set_meta(conn, 'classifier_version', Model.version)
            conn.commit()
            vector_before = bytes(
                conn.execute(
                    "SELECT embedding FROM chunk_vectors JOIN chunks ON chunks.rowid = chunk_vectors.rowid WHERE memory_id=?",
                    (record_id,),
                ).fetchone()[0]
            )
        finally:
            conn.close()
    finally:
        store.close()
    # This restamp/vector-reuse scenario starts on an already governed index.
    # The distinct base-index test below exercises its required full rebuild.
    import shutil

    from daecore.storage import index_generations as gens

    with operation_scope("daecore.cli.refresh", initiator=Initiator.INTERNAL):
        generation = gens.begin_generation(config.index_path)
        shutil.copyfile(config.index_path, generation)
        gens.commit_generation(config.index_path, generation)
    memory_before = _read_record(args, record_id).to_dict()
    corpus_before = _read_chunk(args, chunk_id)
    if current_anchors:
        from daecore.reconcile import plan_current

        assert plan_current(config) == ()
        assert [r.name for r in plan_current(config, verify_stamps=True)] == ['classifier']
    if predecessor_schema:
        from tests._helpers.predecessor_store import make_schema_11

        store = MemoryStore(config, create=False)
        try:
            with operation_scope(
                INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL,
            ):
                make_schema_11(store.backend._connection())
            store_path, store_key = store.backend.store_path, store.backend._key
        finally:
            store.close()
    monkeypatch.setattr(
        "daecore.retrieval.indexer.make_embedder",
        lambda **kw: pytest.fail("unchanged vectors must be reused"),
    )
    if fail_after_restamp:
        original = transaction._converge_data

        def fail(*a):
            original(*a)
            raise RuntimeError("failure after both population commits")

        monkeypatch.setattr(transaction, "_converge_data", fail)
    transaction._execute(item.payload, item.directory)
    assert not read_maintenance_status().active
    if predecessor_schema and fail_after_restamp:
        from daecore.memory.schema import MemoryRecord
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import EncryptedSchemaMismatchError, validate_encrypted_schema
        from tests._helpers.predecessor_store import SCHEMA_11_CATALOG, catalog_digest

        conn = open_encrypted_db(store_path, store_key, mode='recovery-ro')
        try:
            assert catalog_digest(conn) == SCHEMA_11_CATALOG
            with pytest.raises(EncryptedSchemaMismatchError):
                validate_encrypted_schema(conn)
            memory_after = MemoryRecord.from_dict(json.loads(conn.execute(
                'SELECT payload FROM records WHERE id=?', (record_id,),
            ).fetchone()[0]))
        finally:
            conn.close()
    else:
        memory_after = _read_record(args, record_id)
    corpus_after = _read_chunk(args, chunk_id)
    if fail_after_restamp:
        assert runtime.current_target() == item.old
        assert memory_after.to_dict() == memory_before
        assert corpus_after == corpus_before
    else:
        assert runtime.current_target() == item.candidate, transaction._state(item.directory)
        assert memory_after.classifier_version == Model.version
        assert corpus_after["classifier_version"] == Model.version
        assert memory_after.declared_types == memory_before["declared_types"]
    assert corpus_after["vec_embedding"] == corpus_before["vec_embedding"]
    conn = storage.open_db_readonly(config.index_path, allow_wal=True)
    try:
        row = conn.execute(
            "SELECT chunks.*, chunk_vectors.embedding AS vector FROM chunks JOIN chunk_vectors ON chunks.rowid=chunk_vectors.rowid WHERE memory_id=?",
            (record_id,),
        ).fetchone()
        assert bytes(row["vector"]) == vector_before
        assert row["classifier_version"] == memory_after.classifier_version
    finally:
        conn.close()
