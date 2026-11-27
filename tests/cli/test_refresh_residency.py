"""Automatic offline escalation of `daecore refresh` at the CLI seam.

Covers the offline-branch fence flow, the live backstop refusal, and the
TOCTOU guarantee that the branch binds the SAME residency decision it was
admitted under. Fence internals are faked (no real daemon); the memory probe is
never touched.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import config as configuration
from daecore import exit_codes
from daecore.cli.commands.retrieval import refresh as retrieval
from daecore.cli.commands.retrieval import refresh_offline
from daecore.inference.residency import (
    BuildClass,
    ResidencyDecision,
    ResidencyEscalationRequired,
    ResidencyMode,
)
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.operations.registry import REFRESH_OFFLINE_OPERATION_TYPE
from daecore.relay_support import identity as relay_identity
from daecore.retrieval import rebuild
from daecore.storage.index.schema import SCHEMA_VERSION


def _offline_decision() -> ResidencyDecision:
    return ResidencyDecision(
        mode=ResidencyMode.OFFLINE_REQUIRED,
        rule="offline-vram-exhausted",
        reason=(
            "Free accelerator memory is too low to hold a model, so this build "
            "requires the offline maintenance path."
        ),
        build_class=BuildClass.FULL,
        vram_total_mb=4096.0,
        vram_free_mb=128.0,
        ram_total_mb=8192.0,
        ram_available_mb=2048.0,
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,


        override=None,
    )


def _config(tmp_path: Path):
    return SimpleNamespace(index_path=tmp_path / "index.db", sources=(), resources=configuration.ResourcesConfig())


def _registry_stub():
    entries = [object()]
    return SimpleNamespace(
        workspaces=entries, enabled_workspaces=lambda: entries,
    )


# --- FakeFence unit coverage of the offline branch --------------------------


class _FakeFence:
    """Records the offline-branch calls without a real maintenance fence."""

    def __init__(self):
        from daecore.daemon.maintenance.records import MaintenancePhase

        self._phase = MaintenancePhase.FENCED
        self.cutover_marked = False
        self.reopen_evidence = None
        self.frozen_evidence = None

    @property
    def manifest(self):
        return SimpleNamespace(phase=self._phase)

    def mark_cutover(self):
        from daecore.daemon.maintenance.records import MaintenancePhase

        self.cutover_marked = True
        self._phase = MaintenancePhase.CUTOVER

    def before_index_publication(self, _target):
        self.mark_cutover()

    def verify_current_and_reopen(self, *, evidence, finalize=None):
        self.reopen_evidence = evidence

    def verify_frozen_and_reopen(self, *, evidence, finalize=None):
        self.frozen_evidence = evidence

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


@pytest.fixture
def _offline_seam(tmp_path, monkeypatch):
    """Isolate home and route `enter_offline_maintenance` to a FakeFence.

    Returns the captured entry kwargs and the fence so tests can assert what the
    offline branch drove.
    """
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    captured = {"fence": None, "entry": None}

    def _fake_enter(config, *, operation_context, operation_journal_kind, operation_journal_id, timeout_sec=30.0):
        captured["entry"] = {
            "operation_journal_kind": operation_journal_kind,
            "operation_journal_id": operation_journal_id,
            "operation_type": operation_context.descriptor.operation_type,
        }
        fence = _FakeFence()
        captured["fence"] = fence
        return fence

    monkeypatch.setattr(
        "daecore.daemon.fence.enter_offline_maintenance", _fake_enter
    )
    return captured


def test_offline_branch_enters_fence_with_journal_kind_and_marks_cutover(
    _offline_seam, tmp_path, monkeypatch
):
    # Behavior: a --all offline escalation enters the fence under the minted
    # journal kind and marks cutover exactly at the pointer flip (via the build
    # precommit hook). Killing mutation: passing the wrong journal kind, or not
    # threading the cutover precommit into the build.
    order = []

    def _fake_build(config, registry, *, precommit_validator=None, **kwargs):
        order.append("build-start")
        assert precommit_validator is not None
        precommit_validator(config.index_path)  # the pointer-flip boundary
        order.append("flip")
        return {"chunk_count": 7}

    monkeypatch.setattr("daecore.retrieval.rebuild.build_global_index", _fake_build, raising=False)
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    rc = refresh_offline.run(
        _config(tmp_path), _offline_decision(),
        connected=True,
    )

    assert rc == exit_codes.OK
    entry = _offline_seam["entry"]
    assert entry["operation_journal_kind"] == "resource-escalated-refresh-v1"
    assert entry["operation_type"] == REFRESH_OFFLINE_OPERATION_TYPE
    fence = _offline_seam["fence"]
    assert fence.cutover_marked is True
    assert order == ["build-start", "flip"]


def test_offline_branch_completes_interrupted_publication_inside_fence(
    _offline_seam, tmp_path, monkeypatch,
):
    from daecore.retrieval.build.results import PublicationCompletion

    seen = []
    registry = object()
    monkeypatch.setattr(
        rebuild,
        'complete_interrupted_publication',
        lambda config, supplied_registry: (
            seen.append((config, supplied_registry)),
            PublicationCompletion(),
        )[1],
    )
    monkeypatch.setattr(
        rebuild,
        'rebuild_in_maintenance',
        lambda *_a, **_k: pytest.fail(
            'a completed interrupted publication must not start another build'
        ),
    )
    config = _config(tmp_path)

    rc = refresh_offline.run(
        config,
        _offline_decision(),
        registry_override=registry,
        attempt_publication_recovery=True,
        connected=True,
    )

    assert rc == exit_codes.OK
    assert seen == [(config, registry)]
    fence = _offline_seam['fence']
    assert fence.cutover_marked is False
    assert fence.reopen_evidence['outcome'] == 'publication-recovered'


def test_offline_residency_routes_before_live_publication_recovery(
    tmp_path, monkeypatch,
):
    config = _config(tmp_path)
    registry = _registry_stub()
    monkeypatch.setattr(configuration, 'load_config', lambda: config)
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry', lambda: registry,
    )
    monkeypatch.setattr(
        'daecore.retrieval.rebuild.complete_interrupted_publication',
        lambda *_a, **_k: pytest.fail(
            'publication recovery ran in the live lane'
        ),
    )
    captured = {}

    def _offline(*_args, **kwargs):
        captured.update(kwargs)
        return exit_codes.OK

    monkeypatch.setattr(refresh_offline, 'run', _offline)
    args = SimpleNamespace(
        rebuild_global=True,
        incremental=False,
        _daecore_residency_decision=_offline_decision(),
    )

    rc = retrieval.cmd_refresh(args, connected=True)

    assert rc == exit_codes.OK
    assert captured['attempt_publication_recovery'] is True
    assert captured['registry_override'] is registry


def test_offline_branch_threads_cold_mode_into_the_build(
    _offline_seam, tmp_path, monkeypatch
):
    observed = {}

    def _fake_build(
        config,
        registry,
        *,
        cold=False,
        precommit_validator=None,
        **kwargs,
    ):
        observed["cold"] = cold
        precommit_validator(config.index_path)
        return {"chunk_count": 7, "mode": "cold"}

    monkeypatch.setattr(
        "daecore.retrieval.rebuild.build_global_index",
        _fake_build,
        raising=False,
    )
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry",
        _registry_stub,
        raising=False,
    )

    rc = refresh_offline.run(
        _config(tmp_path),
        _offline_decision(),
        cold=True,
        connected=True,
    )

    assert rc == exit_codes.OK
    assert observed == {"cold": True}


def test_offline_branch_binds_the_admitted_decision_into_reopen_evidence(
    _offline_seam, tmp_path, monkeypatch
):
    # TOCTOU oracle: cmd_refresh binds the EXACT decision it was admitted under
    # into the reopen evidence — it never re-probes/re-decides. Killing mutation:
    # re-running the residency decision inside cmd_refresh (a probe race could
    # then reopen under evidence that never authorised the fence).
    decision = _offline_decision()
    monkeypatch.setattr(
        rebuild, "rebuild_in_maintenance",
        lambda *a, **k: (_offline_seam["fence"].mark_cutover(), {"chunk_count": 3})[1],
    )
    rc = refresh_offline.run(
        _config(tmp_path), decision, connected=True,
    )
    assert rc == exit_codes.OK
    evidence = _offline_seam["fence"].reopen_evidence
    assert evidence is not None
    assert evidence["residency"] == decision.to_payload()
    assert evidence["operation_type"] == REFRESH_OFFLINE_OPERATION_TYPE
    assert evidence["chunk_count"] == 3


@pytest.mark.parametrize('switched', [False, True])
def test_offline_branch_withholds_success_when_publication_is_incomplete(
    _offline_seam, tmp_path, monkeypatch, capsys, switched,
):
    """Both incomplete outcomes retain their cause and pointer status in maintenance."""
    monkeypatch.setattr(
        rebuild,
        "rebuild_in_maintenance",
        lambda *a, **k: (
            _offline_seam["fence"].mark_cutover(),
            {
                "chunk_count": 3,
                "publication_incomplete": "workspace changed",
                "serving_incomplete": switched,
            },
        )[1],
    )

    rc = refresh_offline.run(
        _config(tmp_path),
        _offline_decision(),
        connected=True,
    )

    assert rc == exit_codes.DRIFT
    shown = capsys.readouterr().err
    assert ("withheld before the switch" in shown) is (not switched)
    assert ("new index is serving" in shown) is switched
    assert "workspace changed" in shown


@pytest.mark.parametrize('offline', [False, True], ids=['live', 'maintenance'])
@pytest.mark.parametrize(('facts', 'code'), [
    ({'skipped': ['ws-b']}, exit_codes.OK),
    ({'unavailable_workspaces': {'ws-b': 'missing'}}, exit_codes.PARTIAL),
    ({'unavailable_workspaces': {'ws-b': 'missing'}, 'memory_projection_degraded': True}, exit_codes.DRIFT),
    ({'publication_incomplete': 'config-revision-advanced', 'unavailable_workspaces': {'ws-b': 'missing'}},
     exit_codes.DRIFT),
])
def test_refresh_reports_the_publication_under_either_execution_mode(
    _offline_seam, tmp_path, monkeypatch, capsys, offline, facts, code,
):
    from tests.cli.test_cli_refresh import _global_refresh_config

    _global_refresh_config(monkeypatch, tmp_path)
    result = {'chunk_count': 9, 'workspace_chunks': {'ws-a': 4}, 'cached': 3, 'embedded': 1, **facts}
    monkeypatch.setattr(rebuild, 'rebuild_index', lambda *args, **kwargs: result)
    args = SimpleNamespace(rebuild_global=True, incremental=False, _skip_daemon_restart=True,
                           _daecore_residency_decision=_offline_decision() if offline else None)
    assert retrieval.cmd_refresh(args, connected=True) == code
    rendered = capsys.readouterr()
    assert '9 chunks' in rendered.out
    assert ('ws-b: missing' in rendered.err) == ('unavailable_workspaces' in facts)
    assert ('Memory left out' in rendered.err) == bool(facts.get('memory_projection_degraded'))
    assert ('config-revision-advanced' in rendered.err) == ('publication_incomplete' in facts)
    if offline:
        evidence = _offline_seam['fence'].reopen_evidence
        assert evidence['chunk_count'] == 9
        assert evidence['publication_incomplete'] == facts.get('publication_incomplete')


def test_offline_branch_renders_memory_projection_failure_consistently(
    _offline_seam, tmp_path, monkeypatch, capsys,
):
    monkeypatch.setattr(
        rebuild,
        "rebuild_in_maintenance",
        lambda *a, **k: (
            _offline_seam["fence"].mark_cutover(),
            {
                "chunk_count": 3,
                "memory_projection_degraded": True,
                "memory_projection_error_type": "MemoryStoreUnavailable",
            },
        )[1],
    )

    rc = refresh_offline.run(
        _config(tmp_path),
        _offline_decision(),
        connected=True,
    )

    assert rc == exit_codes.DRIFT
    err = capsys.readouterr().err
    assert "Memory left out of the new index" in err
    assert "MemoryStoreUnavailable" not in err
    assert "fix: daecore refresh --all" in err


def test_offline_branch_failure_before_cutover_reopens_frozen_then_refuses(
    _offline_seam, tmp_path, monkeypatch, capsys
):
    # Behavior: a build failure while still FENCED reopens on the FROZEN identity
    # (the kernel never tore the pointer) and then renders a NEUTRAL refusal —
    # never a raw traceback. Killing mutation: reopening on the current (possibly
    # torn) identity via verify_current_and_reopen, or letting the build error
    # crash out of the offline surface.
    def _boom(config, registry, *, precommit_validator=None, **kwargs):
        raise RuntimeError("embedder unavailable")

    monkeypatch.setattr("daecore.retrieval.rebuild.build_global_index", _boom, raising=False)
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    rc = refresh_offline.run(
        _config(tmp_path), _offline_decision(),
        connected=True,
    )
    assert rc == exit_codes.FAILED
    fence = _offline_seam["fence"]
    assert fence.reopen_evidence is None  # never reopened on current
    assert fence.frozen_evidence is not None
    assert fence.frozen_evidence["outcome"] == "preflight-refused"
    assert "offline refresh did not complete" in capsys.readouterr().err


def test_offline_branch_refuses_neutrally_when_fence_entry_is_blocked(
    tmp_path, monkeypatch, capsys
):
    # Behavior: when the fence cannot be ENTERED (a concurrent lifecycle op holds
    # the lease), the offline surface renders a neutral refusal + nonzero exit
    # and never runs the build — mirroring the offline migration surface.
    # Killing mutation: leaking the MaintenanceFenceError as an uncaught
    # traceback on a public v1.0.0 surface.
    from daecore.daemon.fence import MaintenanceFenceError

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))

    def _blocked(config, *, operation_context, operation_journal_kind, operation_journal_id, timeout_sec=30.0):
        raise MaintenanceFenceError(
            "daecore.cli.refresh.offline is blocked by another lifecycle "
            "operation; retry after it completes"
        )

    monkeypatch.setattr(
        "daecore.daemon.fence.enter_offline_maintenance", _blocked
    )
    monkeypatch.setattr(
        "daecore.retrieval.rebuild.build_global_index",
        lambda *a, **k: pytest.fail("build must not run when the fence is unavailable"),
        raising=False,
    )

    rc = refresh_offline.run(
        _config(tmp_path), _offline_decision(),
        connected=True,
    )

    assert rc == exit_codes.FAILED
    err = capsys.readouterr().err
    assert "offline refresh did not complete" in err
    assert "blocked by another lifecycle operation" in err


def test_offline_branch_hands_a_lock_fault_to_the_command_boundary(tmp_path, monkeypatch, capsys):
    import errno

    from daecore._exclusive_lock import OperationAdmissionLockError, lock_fault
    from daecore.daemon.fence import MaintenanceFenceError

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    fault = OperationAdmissionLockError.from_fault("operation admission lock", OSError(errno.EACCES, "denied"))

    def _denied(config, *, operation_context, operation_journal_kind, operation_journal_id, timeout_sec=30.0):
        raise MaintenanceFenceError(f"offline maintenance entry failed: {fault}") from fault

    monkeypatch.setattr("daecore.daemon.fence.enter_offline_maintenance", _denied)
    monkeypatch.setattr(
        "daecore.retrieval.rebuild.build_global_index",
        lambda *a, **k: pytest.fail("build must not run when the fence is unavailable"),
        raising=False,
    )
    # Rerunning refresh cannot cure it, so the boundary, not this surface, names the operator's repair.
    with pytest.raises(MaintenanceFenceError) as raised:
        refresh_offline.run(_config(tmp_path), _offline_decision(), connected=True)
    assert lock_fault(raised.value) is fault
    assert "offline refresh did not complete" not in capsys.readouterr().err


# --- live backstop ----------------------------------------------------------


def test_live_build_residency_escalation_refuses_without_entering_a_fence(
    tmp_path, monkeypatch, capsys
):
    # Oracle: a LIVE-scope build that raises ResidencyEscalationRequired is
    # refused with a neutral message and a nonzero exit, and NO fence is entered
    # from the live scope. Killing mutation: letting the escalation propagate as
    # a crash, or (worse) entering the fence from inside the live admission.
    from daecore.daemon.maintenance.intent import read_maintenance_intent

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(configuration, "load_config", lambda: _config(tmp_path))
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry",
        lambda: _registry_stub(),
        raising=False,
    )

    def _raise(*_a, **_k):
        raise ResidencyEscalationRequired(_offline_decision())

    monkeypatch.setattr("daecore.retrieval.rebuild.build_global_index", _raise, raising=False)

    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, rebuild_global=True)
    )

    assert rc == exit_codes.FAILED
    err = capsys.readouterr().err
    assert "exclusive maintenance" in err
    assert "daecore refresh" in err
    # The neutral decision reason surfaced verbatim; no raw telemetry.
    assert "offline maintenance path" in err
    # No fence artifact was ever created from the live scope.
    assert read_maintenance_intent() is None


# --- real fence drill -------------------------------------------------------


def _identity(seed: str = "a"):
    from daecore.daemon.maintenance.records import InstallationIdentity

    return InstallationIdentity(
        runtime_fingerprint=seed * 32,
        store_semantic_sha256=seed * 64,
        store_schema_version=str(ENCRYPTED_SCHEMA_VERSION),
        store_record_count=12,
        projection_outbox_count=2,
        projection_outbox_max_seq=19,
        index_generation=7,
        index_pointer_sha256=seed * 64,
        index_semantic_sha256=seed * 64,
        index_schema_version=str(SCHEMA_VERSION),
        index_config_hash=seed * 16,
        index_chunk_count=120,
        source_indexed_at_micro="1784300000.25",
        config_sha256=seed * 64,
        config_index_signature=seed * 16,
        captured_at="2026-07-17T12:00:00Z",
    )


def _verification(seed: str = "b"):
    from daecore.daemon.maintenance.verification import (
        MaintenanceVerification,
        installation_identity_sha256,
    )

    identity = _identity(seed)
    return MaintenanceVerification(
        selected_identity=identity,
        selected_identity_sha256=installation_identity_sha256(identity),
        operation_verification_sha256="e" * 64,
        verification_sha256="f" * 64,
    )


@pytest.fixture
def _isolated_control(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "system-home"))
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))


def test_offline_branch_drives_the_real_fence_end_to_end(
    _isolated_control, tmp_path, monkeypatch
):
    # Fence drill: the offline branch enters the REAL maintenance fence under the
    # minted journal kind, marks cutover BEFORE the pointer flip, and reopens —
    # clearing the durable intent/manifest. Killing mutation: a branch that
    # reopens without ever reaching CUTOVER, or leaves the fence armed.
    from daecore.daemon import fence as fence_module
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.daemon.maintenance.records import MaintenancePhase

    monkeypatch.setattr(
        fence_module, "quiesce_and_stop_daemon",
        lambda _i, *, timeout_sec: fence_module.DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(fence_module, "capture_held_identity", lambda _c: (_identity(), None))
    monkeypatch.setattr(fence_module, "verify_reopen_state", lambda *a, **k: _verification())
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    observed = {}

    def _fake_build(config, registry, *, precommit_validator=None, **kwargs):
        # The crux interlock: the build runs under an OFFLINE-postured operation
        # context — the exact signal the real kernel gates on to proceed in
        # place (build residency's `residency_gate`) instead of re-raising the escalation
        # into an already-fenced build.
        from daecore.operations.context import current_operation_context
        from daecore.operations.contract import Posture

        ctx = current_operation_context()
        observed["build_posture"] = ctx.descriptor.minimum_posture
        assert ctx.descriptor.minimum_posture is Posture.OFFLINE
        manifest = read_maintenance_manifest()
        observed["journal_kind"] = manifest.operation_journal_kind
        observed["phase_before_flip"] = manifest.phase
        precommit_validator(config.index_path)
        observed["phase_after_flip"] = read_maintenance_manifest().phase
        return {"chunk_count": 9}

    monkeypatch.setattr("daecore.retrieval.rebuild.build_global_index", _fake_build, raising=False)

    rc = refresh_offline.run(
        SimpleNamespace(index_path=tmp_path / "index.db"),
        _offline_decision(),
        connected=True,
    )

    assert rc == exit_codes.OK
    from daecore.operations.contract import Posture

    assert observed["build_posture"] is Posture.OFFLINE
    assert observed["journal_kind"] == "resource-escalated-refresh-v1"
    assert observed["phase_before_flip"] is MaintenancePhase.FENCED
    assert observed["phase_after_flip"] is MaintenancePhase.CUTOVER
    # Reopen verified: the durable fence artifacts are cleared.
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


# --- parser dispatch seam ---------------------------------------------------


@pytest.mark.parametrize('serving', [False, True])
def test_dispatch_prices_the_full_fallback_without_a_populated_index(tmp_path, monkeypatch, serving):
    import daecore.cli.dispatch as cli_dispatch
    from daecore.operations.registry import REFRESH_OPERATION_TYPE
    from daecore.retrieval import resource_posture as rp
    from daecore.retrieval.build import global_build

    config = _config(tmp_path)
    from daecore.workspace.registry import WorkspaceEntry

    entry = WorkspaceEntry(workspace_id='ws-a', display_name='a', root_path=str(tmp_path))
    registry = SimpleNamespace(workspaces=(entry,), enabled_workspaces=lambda: (entry,))
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: registry)
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    monkeypatch.setattr('daecore.config.hard_refresh_required', lambda _c: False)
    monkeypatch.setattr(global_build, 'resolve_rebuild_source', lambda _base: (config.index_path, False))
    monkeypatch.setattr('daecore.storage.index.generations.index_exists', lambda _path: serving)
    classes = []
    decision = _offline_decision()

    config.embedder_model = "fixture-embedder"
    memory = object()
    monkeypatch.setattr(
        "daecore.retrieval.build.residency.capture_build_memory",
        lambda model, **_kwargs: memory if model == config.embedder_model else pytest.fail("wrong model"),
    )

    def decide(build_class, supplied, **_kwargs):
        assert supplied is memory
        classes.append(build_class)
        return decision

    monkeypatch.setattr(rp, 'decide', decide)
    args = SimpleNamespace(workspace_root=tmp_path)
    assert cli_dispatch._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE) == REFRESH_OFFLINE_OPERATION_TYPE
    assert classes == [BuildClass.FULL if serving else BuildClass.COLD]
    assert args._daecore_residency_decision is decision


@pytest.mark.parametrize('scope', ['scoped', 'disabled', 'unregistered'])
def test_dispatch_does_not_escalate_scoped_or_refused_workspace(tmp_path, monkeypatch, scope):
    import daecore.cli.dispatch as cli_dispatch
    from daecore.operations.registry import REFRESH_OPERATION_TYPE
    from daecore.retrieval.build import workspace_build

    config = _config(tmp_path)
    from daecore.workspace.registry import WorkspaceEntry

    entries = tuple(WorkspaceEntry(
        workspace_id=name, display_name=name, root_path=str(tmp_path / name), disabled=scope == 'disabled',
    ) for name in ('a', 'b'))
    registry = SimpleNamespace(workspaces=entries)
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: registry)
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    monkeypatch.setattr('daecore.config.hard_refresh_required', lambda _c: False)
    plans = []

    def plan(supplied, supplied_registry, workspace_id):
        assert supplied is config and supplied_registry is registry
        plans.append(workspace_id)
        return False

    monkeypatch.setattr(workspace_build, 'workspace_refresh_requires_global', plan)
    monkeypatch.setattr(
        'daecore.retrieval.build.residency.capture_build_memory',
        lambda *_a, **_k: pytest.fail('unexpected escalation'),
    )
    args = SimpleNamespace(workspace_root=tmp_path / ('outside' if scope == 'unregistered' else 'a'))
    assert cli_dispatch._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE) == REFRESH_OPERATION_TYPE
    assert args._daecore_residency_decision is None
    assert plans == (['a'] if scope == 'scoped' else [])


def test_dispatch_seam_leaves_ordinary_scoped_refresh_live_and_stashes_config(monkeypatch):
    # Every refresh resolves authority before admission because a bare command
    # may implicitly promote to global cold. An ordinary scoped refresh still
    # keeps the live operation type, and execution must reuse that exact config.
    import daecore.cli.dispatch as cli_dispatch
    from daecore.operations.registry import REFRESH_OPERATION_TYPE
    from daecore.retrieval import resource_posture as rp

    config = SimpleNamespace(resources=configuration.ResourcesConfig())
    monkeypatch.setattr(
        configuration,
        "load_config",
        lambda: config,
    )
    monkeypatch.setattr(
        rp,
        "resolve_cli_residency",
        lambda operation_type, _args, supplied, **_kw: (
            operation_type,
            None,
        ) if supplied is config else pytest.fail("dispatch changed config objects"),
    )
    args = SimpleNamespace(rebuild_global=False)
    assert cli_dispatch._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE) == REFRESH_OPERATION_TYPE
    assert args._daecore_residency_decision is None
    assert args._daecore_resolved_config is config


def test_dispatch_seam_passes_non_refresh_through_without_loading_config(monkeypatch):
    # A non-refresh operation is never escalated and never triggers a config load
    # at the seam. Killing mutation: probing/escalating unrelated commands.
    import daecore.cli.dispatch as cli_dispatch

    monkeypatch.setattr(
        configuration,
        "load_config",
        lambda: pytest.fail("non-refresh must not load config"),
    )
    args = SimpleNamespace(rebuild_global=True)
    assert cli_dispatch._resolve_dispatch_residency(args, "daecore.cli.status") == "daecore.cli.status"


def test_dispatch_seam_rewrites_build_shaped_refresh_and_stashes_decision(monkeypatch):
    # Behavior: a build-shaped refresh whose resolution is offline is rewritten
    # to the offline type and the decision is stashed for cmd_refresh to bind.
    # Killing mutation: not stashing (cmd_refresh would fall to the live path
    # under an offline admission) or not rewriting the type.
    import daecore.cli.dispatch as cli_dispatch
    from daecore.operations.registry import (
        REFRESH_OFFLINE_OPERATION_TYPE,
        REFRESH_OPERATION_TYPE,
    )
    from daecore.retrieval import resource_posture as rp

    decision = _offline_decision()
    config = SimpleNamespace(resources=configuration.ResourcesConfig())
    monkeypatch.setattr(configuration, "load_config", lambda: config)
    monkeypatch.setattr(
        rp, "resolve_cli_residency",
        lambda op, args, config, **_kw: (REFRESH_OFFLINE_OPERATION_TYPE, decision),
    )
    args = SimpleNamespace(rebuild_global=True)
    out = cli_dispatch._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE)
    assert out == REFRESH_OFFLINE_OPERATION_TYPE
    assert args._daecore_residency_decision is decision
    assert args._daecore_resolved_config is config


def test_dispatch_seam_rewrites_implicit_hard_refresh(monkeypatch):
    # Regression: a plain hard refresh must enter the offline operation on a
    # constrained host. Requiring an explicit --all here makes reruns loop,
    # because the handler discovers the implicit cold build only after live
    # admission.
    import daecore.cli.dispatch as cli_dispatch
    from daecore.operations.registry import (
        REFRESH_OFFLINE_OPERATION_TYPE,
        REFRESH_OPERATION_TYPE,
    )
    from daecore.retrieval import resource_posture as rp

    config = SimpleNamespace(resources=configuration.ResourcesConfig())
    decision = _offline_decision()
    monkeypatch.setattr(configuration, "load_config", lambda: config)
    monkeypatch.setattr(
        rp,
        "resolve_cli_residency",
        lambda op, args, supplied, **_kw: (
            REFRESH_OFFLINE_OPERATION_TYPE,
            decision,
        ) if supplied is config else pytest.fail("dispatch changed config objects"),
    )
    args = SimpleNamespace(rebuild_global=False)

    assert (
        cli_dispatch._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE)
        == REFRESH_OFFLINE_OPERATION_TYPE
    )
    assert args._daecore_residency_decision is decision
    assert args._daecore_resolved_config is config


def test_dispatch_seam_falls_back_to_live_type_on_config_error(monkeypatch):
    # Fail-safe: a config-load hiccup must neither crash dispatch nor rewrite the
    # type — it falls back to the live type so cmd_refresh can surface the real
    # error/refusal. Killing mutation: an unguarded config load in dispatch.
    import daecore.cli.dispatch as cli_dispatch
    from daecore.operations.registry import REFRESH_OPERATION_TYPE

    def _boom():
        raise RuntimeError("no config resolves here")

    monkeypatch.setattr(configuration, "load_config", _boom)
    args = SimpleNamespace(rebuild_global=True)
    assert cli_dispatch._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE) == REFRESH_OPERATION_TYPE


def test_refresh_execution_reuses_dispatch_resolved_config(monkeypatch):
    # Admission and execution are one decision. Reloading authority in the
    # handler could execute different geometry under the residency posture
    # chosen for the earlier revision.
    config = SimpleNamespace(resources=configuration.ResourcesConfig())
    monkeypatch.setattr(
        configuration,
        "load_config",
        lambda: pytest.fail("execution must reuse dispatch config"),
    )
    seen = []

    def _observe(supplied):
        seen.append(supplied)
        raise RuntimeError("observed")

    # The first thing execution asks the config, and the earliest point that
    # can prove WHICH config object reached the handler.
    monkeypatch.setattr(configuration, "hard_refresh_required", _observe)
    args = SimpleNamespace(
        cold=False,
        rebuild_global=False,
        _daecore_resolved_config=config,
    )

    with pytest.raises(RuntimeError, match="observed"):
        retrieval.cmd_refresh(args, connected=True)
    assert seen == [config]


# --- residency-skip marker cleared on a successful operator rebuild ----------
#
# The daemon records a durable residency-skip marker when it DEFERS an automatic
# rebuild it cannot fit. A successful operator global rebuild — under the offline
# fence, or live once the host recovered — proves the build now runs and must
# clear the marker, or doctor/status nag forever. Failure must leave it in place.


def test_offline_branch_success_clears_the_daemon_residency_skip(
    _offline_seam, tmp_path, monkeypatch
):
    from daecore.retrieval import resource_posture as rp

    rp.record_daemon_residency_skip(_config(tmp_path), _offline_decision())
    assert rp.read_daemon_residency_skip(_config(tmp_path)) is not None

    def _fake_build(config, registry, *, precommit_validator=None, **kwargs):
        precommit_validator(config.index_path)
        return {"chunk_count": 6}

    monkeypatch.setattr("daecore.retrieval.rebuild.build_global_index", _fake_build, raising=False)
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    rc = refresh_offline.run(
        _config(tmp_path), _offline_decision(),
        connected=True,
    )
    assert rc == exit_codes.OK
    assert rp.read_daemon_residency_skip(_config(tmp_path)) is None


def test_offline_branch_failure_leaves_the_daemon_residency_skip(
    _offline_seam, tmp_path, monkeypatch
):
    # Killing mutation: an unconditional clear (placed off the success path) —
    # a FAILED rebuild must not clear the marker.
    from daecore.retrieval import resource_posture as rp

    rp.record_daemon_residency_skip(_config(tmp_path), _offline_decision())

    def _boom(config, registry, *, precommit_validator=None, **kwargs):
        raise RuntimeError("embedder unavailable")

    monkeypatch.setattr("daecore.retrieval.rebuild.build_global_index", _boom, raising=False)
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    rc = refresh_offline.run(
        _config(tmp_path), _offline_decision(),
        connected=True,
    )
    assert rc == exit_codes.FAILED
    assert rp.read_daemon_residency_skip(_config(tmp_path)) is not None


def _live_refresh_seam(cfg, tmp_path, monkeypatch):
    """Stub the live global-rebuild path down to its build core + skip-clear."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_ARTIFACT_PRUNE_DISABLED", "1")
    monkeypatch.setattr(configuration, "load_config", lambda: cfg)
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry",
        lambda: _registry_stub(),
        raising=False,
    )
    monkeypatch.setattr(
        "daecore.daemon.status.build_snapshot", lambda: {"alive": False}, raising=False,
    )


def test_live_global_refresh_success_clears_the_daemon_residency_skip(tmp_path, monkeypatch):
    from daecore.retrieval import resource_posture as rp

    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db", sources=[], resources=configuration.ResourcesConfig())
    _live_refresh_seam(cfg, tmp_path, monkeypatch)
    rp.record_daemon_residency_skip(cfg, _offline_decision())
    assert rp.read_daemon_residency_skip(cfg) is not None

    monkeypatch.setattr(
        "daecore.retrieval.rebuild.build_global_index",
        lambda *a, **k: {"chunk_count": 6},
        raising=False,
    )
    rc = retrieval.cmd_refresh(
        SimpleNamespace(rebuild_global=True, incremental=False),
        connected=True,
    )
    assert rc == exit_codes.OK
    assert rp.read_daemon_residency_skip(cfg) is None


def test_live_global_refresh_failure_leaves_the_daemon_residency_skip(tmp_path, monkeypatch):
    # Killing mutation: an unconditional clear — a refused live build (which needs
    # the offline path) returns before the clear, so the marker must persist.
    from daecore.retrieval import resource_posture as rp

    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db", sources=[], resources=configuration.ResourcesConfig())
    _live_refresh_seam(cfg, tmp_path, monkeypatch)
    rp.record_daemon_residency_skip(cfg, _offline_decision())
    assert rp.read_daemon_residency_skip(cfg) is not None

    def _raise(*_a, **_k):
        raise ResidencyEscalationRequired(_offline_decision())

    monkeypatch.setattr("daecore.retrieval.rebuild.build_global_index", _raise, raising=False)
    rc = retrieval.cmd_refresh(
        SimpleNamespace(rebuild_global=True, incremental=False),
        connected=True,
    )
    assert rc == exit_codes.FAILED
    assert rp.read_daemon_residency_skip(cfg) is not None
