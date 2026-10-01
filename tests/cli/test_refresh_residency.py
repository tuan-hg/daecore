"""Automatic offline escalation of `daecore refresh` at the CLI seam.

Covers the offline-branch fence flow, the live backstop refusal, and the
TOCTOU guarantee that the branch binds the SAME residency decision it was
admitted under. Fence internals are faked (no real daemon); the memory probe is
never touched.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes
from daecore.cli import retrieval_commands as retrieval
from daecore.inference.residency import (
    BuildClass,
    ResidencyDecision,
    ResidencyEscalationRequired,
    ResidencyMode,
)
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.operations.registry import REFRESH_OFFLINE_OPERATION_TYPE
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
        quantized_free_mb=0.0,
        profile_used=False,
        override=None,
    )


def _config(tmp_path: Path):
    return SimpleNamespace(index_path=tmp_path / "index.db", sources=())


def _registry_stub():
    entries = [object()]
    return SimpleNamespace(
        workspaces=entries, enabled_workspaces=lambda: entries,
    )


# --- FakeFence unit coverage of the offline branch --------------------------


class _FakeFence:
    """Records the offline-branch calls without a real maintenance fence."""

    def __init__(self):
        from daecore.daemon.maintenance.manifest import MaintenancePhase

        self._phase = MaintenancePhase.FENCED
        self.cutover_marked = False
        self.reopen_evidence = None
        self.frozen_evidence = None

    @property
    def manifest(self):
        return SimpleNamespace(phase=self._phase)

    def mark_cutover(self):
        from daecore.daemon.maintenance.manifest import MaintenancePhase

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
        "daecore.daemon.maintenance.fence.enter_offline_maintenance", _fake_enter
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

    monkeypatch.setattr("daecore.retrieval.build.global_build.build_global_index", _fake_build, raising=False)
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(), _config(tmp_path), _offline_decision(),
        reembed_only=False, connected=True,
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
    seen = []
    registry = object()
    monkeypatch.setattr(
        retrieval,
        '_complete_interrupted_publication',
        lambda config, supplied_registry: (
            seen.append((config, supplied_registry)),
            (exit_codes.OK, 'reconciled in 1 round'),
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

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(),
        config,
        _offline_decision(),
        reembed_only=False,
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
    refresh_module = importlib.import_module(
        'daecore.cli.retrieval_commands.refresh'
    )
    registry = _registry_stub()
    monkeypatch.setattr(retrieval, '_load_config', lambda _args: config)
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry', lambda: registry,
    )
    monkeypatch.setattr(
        refresh_module, '_complete_interrupted_publication',
        lambda *_a, **_k: pytest.fail(
            'publication recovery ran in the live lane'
        ),
    )
    captured = {}

    def _offline(*_args, **kwargs):
        captured.update(kwargs)
        return exit_codes.OK

    monkeypatch.setattr(refresh_module, '_cmd_refresh_offline', _offline)
    args = SimpleNamespace(
        rebuild_global=True,
        reembed_only=False,
        incremental=False,
        _daecore_residency_decision=_offline_decision(),
    )

    rc = retrieval._cmd_refresh(args, connected=True)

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
        "daecore.retrieval.build.global_build.build_global_index",
        _fake_build,
        raising=False,
    )
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry",
        _registry_stub,
        raising=False,
    )

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(),
        _config(tmp_path),
        _offline_decision(),
        reembed_only=False,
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
    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(), _config(tmp_path), decision, reembed_only=False, connected=True,
    )
    assert rc == exit_codes.OK
    evidence = _offline_seam["fence"].reopen_evidence
    assert evidence is not None
    assert evidence["residency"] == decision.to_payload()
    assert evidence["operation_type"] == REFRESH_OFFLINE_OPERATION_TYPE
    assert evidence["chunk_count"] == 3


def test_offline_branch_withholds_success_when_publication_is_incomplete(
    _offline_seam, tmp_path, monkeypatch, capsys,
):
    """A served-but-unsettled generation is partial on the offline path too."""
    monkeypatch.setattr(
        rebuild,
        "rebuild_in_maintenance",
        lambda *a, **k: (
            _offline_seam["fence"].mark_cutover(),
            {
                "chunk_count": 3,
                "publication_incomplete": "sources changed after the pointer flip",
            },
        )[1],
    )

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(),
        _config(tmp_path),
        _offline_decision(),
        reembed_only=False,
        connected=True,
    )

    assert rc == exit_codes.DRIFT
    assert "publication did not complete" in capsys.readouterr().err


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

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(),
        _config(tmp_path),
        _offline_decision(),
        reembed_only=False,
        connected=True,
    )

    assert rc == exit_codes.DRIFT
    err = capsys.readouterr().err
    assert "memory projection incomplete" in err
    assert "MemoryStoreUnavailable" in err
    assert "fix: daecore refresh --all" in err


def test_offline_branch_reembed_skips_cutover_but_still_reopens(
    _offline_seam, tmp_path, monkeypatch
):
    # Behavior: a reembed offline path re-vectors via reembed_index (no precommit
    # hook) and reopens without a cutover mark (FENCED->VERIFYING is legal).
    # Killing mutation: forcing the global build core, or failing to reopen.
    called = []
    monkeypatch.setattr(
        "daecore.retrieval.build.reembed.reembed_index",
        lambda config, **_kwargs: called.append("reembed")
        or {"chunk_count": 4, "mode": "reembed"},
        raising=False,
    )
    monkeypatch.setattr(
        "daecore.retrieval.build.global_build.build_global_index",
        lambda *a, **k: pytest.fail("reembed offline must not call the global build core"),
        raising=False,
    )

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(), _config(tmp_path), _offline_decision(),
        reembed_only=True, connected=True,
    )

    assert rc == exit_codes.OK
    assert called == ["reembed"]
    fence = _offline_seam["fence"]
    assert fence.cutover_marked is False
    assert fence.reopen_evidence is not None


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

    monkeypatch.setattr("daecore.retrieval.build.global_build.build_global_index", _boom, raising=False)
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(), _config(tmp_path), _offline_decision(),
        reembed_only=False, connected=True,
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
    from daecore.daemon.maintenance.fence import MaintenanceFenceError

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))

    def _blocked(config, *, operation_context, operation_journal_kind, operation_journal_id, timeout_sec=30.0):
        raise MaintenanceFenceError(
            "daecore.cli.refresh.offline is blocked by another lifecycle "
            "operation; retry after it completes"
        )

    monkeypatch.setattr(
        "daecore.daemon.maintenance.fence.enter_offline_maintenance", _blocked
    )
    monkeypatch.setattr(
        "daecore.retrieval.build.global_build.build_global_index",
        lambda *a, **k: pytest.fail("build must not run when the fence is unavailable"),
        raising=False,
    )

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(), _config(tmp_path), _offline_decision(),
        reembed_only=False, connected=True,
    )

    assert rc == exit_codes.FAILED
    err = capsys.readouterr().err
    assert "offline refresh did not complete" in err
    assert "blocked by another lifecycle operation" in err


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
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: _config(tmp_path))
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry",
        lambda: _registry_stub(),
        raising=False,
    )

    def _raise(*_a, **_k):
        raise ResidencyEscalationRequired(_offline_decision())

    monkeypatch.setattr("daecore.retrieval.build.global_build.build_global_index", _raise, raising=False)

    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=False, rebuild_global=True)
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
    from daecore.daemon.maintenance.manifest import InstallationIdentity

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
    monkeypatch.setenv("DAECORE_MEMORY_HOME", str(tmp_path / "memory-home" / "projects"))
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
    from daecore.daemon.maintenance import fence as fence_module
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.daemon.maintenance.manifest import (
        MaintenancePhase,
        read_maintenance_manifest,
    )

    monkeypatch.setattr(
        fence_module, "_quiesce_and_stop_daemon",
        lambda _i, *, timeout_sec: fence_module.DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: False)
    monkeypatch.setattr(fence_module, "capture_installation_identity", lambda _c: _identity())
    monkeypatch.setattr(fence_module, "verify_reopen_state", lambda *a, **k: _verification())
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    observed = {}

    def _fake_build(config, registry, *, precommit_validator=None, **kwargs):
        # The crux interlock: the build runs under an OFFLINE-postured operation
        # context — the exact signal the real kernel gates on to proceed in
        # place (build residency's `_residency_gate`) instead of re-raising the escalation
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

    monkeypatch.setattr("daecore.retrieval.build.global_build.build_global_index", _fake_build, raising=False)

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(),
        SimpleNamespace(index_path=tmp_path / "index.db"),
        _offline_decision(),
        reembed_only=False,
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


def test_offline_fence_admits_the_profile_transition_authority(
    _isolated_control, tmp_path, monkeypatch
):
    # A staged execution-profile completion activates its runtime/index pair
    # at the build's publication boundary, inside this fence. The activation
    # enters `_transition_authority`, which must reuse the offline refresh's
    # own operation context: a fresh operation scope is refused by the durable
    # fence artifacts this branch itself wrote (`operation.maintenance_active`),
    # so the transition could never complete on a host whose refresh escalates
    # offline. Killing mutation: an offline refresh grant narrower than the
    # authority the transition requires.
    from daecore.daemon import activation
    from daecore.daemon.maintenance import fence as fence_module
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.operations.context import current_operation_context

    monkeypatch.setattr(
        fence_module, "_quiesce_and_stop_daemon",
        lambda _i, *, timeout_sec: fence_module.DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: False)
    monkeypatch.setattr(fence_module, "capture_installation_identity", lambda _c: _identity())
    monkeypatch.setattr(fence_module, "verify_reopen_state", lambda *a, **k: _verification())
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    observed = {}

    def _fake_build(config, registry, *, precommit_validator=None, **kwargs):
        assert read_maintenance_intent() is not None, "the fence must be armed here"
        outer = current_operation_context()
        with activation._transition_authority() as ctx:
            observed["reused_context"] = ctx is outer
        precommit_validator(config.index_path)
        return {"chunk_count": 9}

    monkeypatch.setattr("daecore.retrieval.build.global_build.build_global_index", _fake_build, raising=False)

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(),
        SimpleNamespace(index_path=tmp_path / "index.db"),
        _offline_decision(),
        reembed_only=False,
        connected=True,
    )

    assert rc == exit_codes.OK
    assert observed["reused_context"] is True


# --- parser dispatch seam ---------------------------------------------------


@pytest.mark.parametrize('serving', [False, True])
def test_dispatch_prices_single_workspace_full_fallback(tmp_path, monkeypatch, serving):
    from daecore.cli import parser
    from daecore.operations.registry import REFRESH_OPERATION_TYPE
    from daecore.retrieval import resource_posture as rp
    from daecore.retrieval.build import global_build

    config = _config(tmp_path)
    from daecore.workspace.registry import WorkspaceEntry

    entry = WorkspaceEntry(workspace_id='ws-a', display_name='a', root_path=str(tmp_path))
    registry = SimpleNamespace(workspaces=(entry,), enabled_workspaces=lambda: (entry,))
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: registry)
    monkeypatch.setattr('daecore.cli.common._load_config', lambda _args: config)
    monkeypatch.setattr('daecore.config.hard_refresh_required', lambda _c: False)
    monkeypatch.setattr(global_build, '_resolve_rebuild_source', lambda _base: (config.index_path, False))
    monkeypatch.setattr(rp, '_serving_index_resolves', lambda _c: serving)
    classes = []
    decision = _offline_decision()

    def decide(build_class, supplied):
        assert supplied is config
        classes.append(build_class)
        return decision

    monkeypatch.setattr(rp, '_decide_for_build_class', decide)
    args = SimpleNamespace(workspace_root=tmp_path)
    assert parser._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE) == REFRESH_OFFLINE_OPERATION_TYPE
    assert classes == [BuildClass.FULL if serving else BuildClass.COLD]
    assert args._daecore_residency_decision is decision


@pytest.mark.parametrize('scope', ['scoped', 'disabled', 'unregistered'])
def test_dispatch_does_not_escalate_scoped_or_refused_workspace(tmp_path, monkeypatch, scope):
    from daecore.cli import parser
    from daecore.operations.registry import REFRESH_OPERATION_TYPE
    from daecore.retrieval import resource_posture as rp
    from daecore.retrieval.build import workspace_build

    config = _config(tmp_path)
    from daecore.workspace.registry import WorkspaceEntry

    entries = tuple(WorkspaceEntry(
        workspace_id=name, display_name=name, root_path=str(tmp_path / name), disabled=scope == 'disabled',
    ) for name in ('a', 'b'))
    registry = SimpleNamespace(workspaces=entries)
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: registry)
    monkeypatch.setattr('daecore.cli.common._load_config', lambda _args: config)
    monkeypatch.setattr('daecore.config.hard_refresh_required', lambda _c: False)
    plans = []

    def plan(supplied, supplied_registry, workspace_id):
        assert supplied is config and supplied_registry is registry
        plans.append(workspace_id)
        return False

    monkeypatch.setattr(workspace_build, 'workspace_refresh_requires_global', plan)
    monkeypatch.setattr(rp, '_decide_for_build_class', lambda *_: pytest.fail('unexpected escalation'))
    args = SimpleNamespace(workspace_root=tmp_path / ('outside' if scope == 'unregistered' else 'a'))
    assert parser._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE) == REFRESH_OPERATION_TYPE
    assert args._daecore_residency_decision is None
    assert plans == (['a'] if scope == 'scoped' else [])


def test_dispatch_seam_leaves_ordinary_scoped_refresh_live_and_stashes_config(monkeypatch):
    # Every refresh resolves authority before admission because a bare command
    # may implicitly promote to global cold. An ordinary scoped refresh still
    # keeps the live operation type, and execution must reuse that exact config.
    import daecore.cli.common as cli_common
    from daecore.cli import parser
    from daecore.operations.registry import REFRESH_OPERATION_TYPE
    from daecore.retrieval import resource_posture as rp

    config = object()
    monkeypatch.setattr(
        cli_common,
        "_load_config",
        lambda _a: config,
    )
    monkeypatch.setattr(
        rp,
        "resolve_cli_residency",
        lambda operation_type, _args, supplied, **_kw: (
            operation_type,
            None,
        ) if supplied is config else pytest.fail("dispatch changed config objects"),
    )
    args = SimpleNamespace(rebuild_global=False, reembed_only=False)
    assert parser._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE) == REFRESH_OPERATION_TYPE
    assert args._daecore_residency_decision is None
    assert args._daecore_resolved_config is config


def test_dispatch_seam_passes_non_refresh_through_without_loading_config(monkeypatch):
    # A non-refresh operation is never escalated and never triggers a config load
    # at the seam. Killing mutation: probing/escalating unrelated commands.
    import daecore.cli.common as cli_common
    from daecore.cli import parser

    monkeypatch.setattr(
        cli_common,
        "_load_config",
        lambda _a: pytest.fail("non-refresh must not load config"),
    )
    args = SimpleNamespace(rebuild_global=True, reembed_only=False)
    assert parser._resolve_dispatch_residency(args, "daecore.cli.status") == "daecore.cli.status"


def test_dispatch_seam_rewrites_build_shaped_refresh_and_stashes_decision(monkeypatch):
    # Behavior: a build-shaped refresh whose resolution is offline is rewritten
    # to the offline type and the decision is stashed for cmd_refresh to bind.
    # Killing mutation: not stashing (cmd_refresh would fall to the live path
    # under an offline admission) or not rewriting the type.
    import daecore.cli.common as cli_common
    from daecore.cli import parser
    from daecore.operations.registry import (
        REFRESH_OFFLINE_OPERATION_TYPE,
        REFRESH_OPERATION_TYPE,
    )
    from daecore.retrieval import resource_posture as rp

    decision = _offline_decision()
    config = object()
    monkeypatch.setattr(cli_common, "_load_config", lambda _a: config)
    monkeypatch.setattr(
        rp, "resolve_cli_residency",
        lambda op, args, config, **_kw: (REFRESH_OFFLINE_OPERATION_TYPE, decision),
    )
    args = SimpleNamespace(rebuild_global=True, reembed_only=False)
    out = parser._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE)
    assert out == REFRESH_OFFLINE_OPERATION_TYPE
    assert args._daecore_residency_decision is decision
    assert args._daecore_resolved_config is config


def test_dispatch_seam_rewrites_implicit_hard_refresh(monkeypatch):
    # Regression: a plain hard refresh must enter the offline operation on a
    # constrained host. Requiring an explicit --all here makes reruns loop,
    # because the handler discovers the implicit cold build only after live
    # admission.
    import daecore.cli.common as cli_common
    from daecore.cli import parser
    from daecore.operations.registry import (
        REFRESH_OFFLINE_OPERATION_TYPE,
        REFRESH_OPERATION_TYPE,
    )
    from daecore.retrieval import resource_posture as rp

    config = object()
    decision = _offline_decision()
    monkeypatch.setattr(cli_common, "_load_config", lambda _a: config)
    monkeypatch.setattr(
        rp,
        "resolve_cli_residency",
        lambda op, args, supplied, **_kw: (
            REFRESH_OFFLINE_OPERATION_TYPE,
            decision,
        ) if supplied is config else pytest.fail("dispatch changed config objects"),
    )
    args = SimpleNamespace(rebuild_global=False, reembed_only=False)

    assert (
        parser._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE)
        == REFRESH_OFFLINE_OPERATION_TYPE
    )
    assert args._daecore_residency_decision is decision
    assert args._daecore_resolved_config is config


def test_dispatch_seam_falls_back_to_live_type_on_config_error(monkeypatch):
    # Fail-safe: a config-load hiccup must neither crash dispatch nor rewrite the
    # type — it falls back to the live type so cmd_refresh can surface the real
    # error/refusal. Killing mutation: an unguarded config load in dispatch.
    import daecore.cli.common as cli_common
    from daecore.cli import parser
    from daecore.operations.registry import REFRESH_OPERATION_TYPE

    def _boom(_a):
        raise RuntimeError("no config resolves here")

    monkeypatch.setattr(cli_common, "_load_config", _boom)
    args = SimpleNamespace(rebuild_global=True, reembed_only=False)
    assert parser._resolve_dispatch_residency(args, REFRESH_OPERATION_TYPE) == REFRESH_OPERATION_TYPE


def test_refresh_execution_reuses_dispatch_resolved_config(monkeypatch):
    # Admission and execution are one decision. Reloading authority in the
    # handler could execute different geometry under the residency posture
    # chosen for the earlier revision.
    config = object()
    monkeypatch.setattr(
        retrieval,
        "_load_config",
        lambda _args: pytest.fail("execution must reuse dispatch config"),
    )
    seen = []

    def _observe(supplied):
        seen.append(supplied)
        raise RuntimeError("observed")

    # The first thing execution asks the config, and the earliest point that
    # can prove WHICH config object reached the handler.
    monkeypatch.setattr(retrieval, "_hard_refresh_required", _observe)
    args = SimpleNamespace(
        cold=False,
        rebuild_global=False,
        reembed_only=False,
        _daecore_resolved_config=config,
    )

    with pytest.raises(RuntimeError, match="observed"):
        retrieval._cmd_refresh(args, connected=True)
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

    monkeypatch.setattr("daecore.retrieval.build.global_build.build_global_index", _fake_build, raising=False)
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(), _config(tmp_path), _offline_decision(),
        reembed_only=False, connected=True,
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

    monkeypatch.setattr("daecore.retrieval.build.global_build.build_global_index", _boom, raising=False)
    monkeypatch.setattr("daecore.workspace.registry.load_registry", _registry_stub, raising=False)

    rc = retrieval._cmd_refresh_offline(
        SimpleNamespace(), _config(tmp_path), _offline_decision(),
        reembed_only=False, connected=True,
    )
    assert rc == exit_codes.FAILED
    assert rp.read_daemon_residency_skip(_config(tmp_path)) is not None


def _live_refresh_seam(cfg, tmp_path, monkeypatch):
    """Stub the live global-rebuild path down to its build core + skip-clear."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_ARTIFACT_PRUNE_DISABLED", "1")
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: cfg)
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

    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db", sources=[])
    _live_refresh_seam(cfg, tmp_path, monkeypatch)
    rp.record_daemon_residency_skip(cfg, _offline_decision())
    assert rp.read_daemon_residency_skip(cfg) is not None

    monkeypatch.setattr(
        "daecore.retrieval.build.global_build.build_global_index",
        lambda *a, **k: {"chunk_count": 6},
        raising=False,
    )
    rc = retrieval._cmd_refresh(
        SimpleNamespace(rebuild_global=True, reembed_only=False, incremental=False),
        connected=True,
    )
    assert rc == exit_codes.OK
    assert rp.read_daemon_residency_skip(cfg) is None


def test_live_global_refresh_failure_leaves_the_daemon_residency_skip(tmp_path, monkeypatch):
    # Killing mutation: an unconditional clear — a refused live build (which needs
    # the offline path) returns before the clear, so the marker must persist.
    from daecore.retrieval import resource_posture as rp

    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db", sources=[])
    _live_refresh_seam(cfg, tmp_path, monkeypatch)
    rp.record_daemon_residency_skip(cfg, _offline_decision())
    assert rp.read_daemon_residency_skip(cfg) is not None

    def _raise(*_a, **_k):
        raise ResidencyEscalationRequired(_offline_decision())

    monkeypatch.setattr("daecore.retrieval.build.global_build.build_global_index", _raise, raising=False)
    rc = retrieval._cmd_refresh(
        SimpleNamespace(rebuild_global=True, reembed_only=False, incremental=False),
        connected=True,
    )
    assert rc == exit_codes.FAILED
    assert rp.read_daemon_residency_skip(cfg) is not None
