"""CLI tests for `daecore refresh`: the unregistered-workspace intake gate and
builder-mode selection.

`refresh` is workspace-scoped by default: it re-indexes ONLY the current
(cwd-resolved) workspace, which must have been intaken via `absorb` first (else
it refuses and points at `absorb`). `--all` rebuilds every
registered workspace. A single-workspace registry makes the scoped path
fall back to the global core (scoped == full for N=1).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.cli import retrieval_commands as retrieval
from daecore.cli.retrieval_commands.refresh import (
    _render_refresh_build_receipt,
    _render_refresh_preflight,
)
from daecore.retrieval.rebuild import RebuildPreflightState


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    """Isolate DAECORE_HOME so the registry read/write never touches real home."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "daecore-home"))
    return tmp_path


def _registry_stub(n_workspaces: int):
    """Registry fake modelling the real API: all entries enabled."""
    entries = [object() for _ in range(n_workspaces)]
    return SimpleNamespace(
        workspaces=entries, enabled_workspaces=lambda: entries,
    )


def _gate_entry(name="stub-workspace", root="C:/stub"):
    """What `_require_registered_workspace` returns for a registered root."""
    from daecore.workspace.registry import WorkspaceEntry

    return WorkspaceEntry("ws-stubaaaaaaaaaaaaaaaaaaaaaa", name, root, None, "2026-06-19T00:00:00Z")


def _register_cwd(root):
    """Register `root` the way intake does, and return its registered entry."""
    from daecore.workspace import identity as ident
    from daecore.workspace import registry as reg
    from tests._authority_fixtures import sync_authority_with_registry

    resolved = ident.normalize_root(root)
    taken = {w.workspace_id for w in reg.load_registry().workspaces}
    entry = reg.WorkspaceEntry(
        workspace_id=ident.mint_workspace_id(taken),
        display_name=ident.default_display_name(resolved),
        root_path=str(resolved),
        git_remote=ident.describe_root(resolved).git_remote,
        added_at="2026-06-19T00:00:00Z",
    )
    reg.register_workspace(entry)
    sync_authority_with_registry()
    return entry


def test_refresh_parser_exposes_cold_global_rebuild_mode():
    from daecore.cli.parser import build_parser

    args = build_parser().parse_args(["refresh", "--all", "--cold"])

    assert args.rebuild_global is True
    assert args.cold is True
    assert args.reembed_only is False


def test_refresh_preflight_explains_geometry_migration_reuse_and_resume(
    monkeypatch, capsys,
):
    from daecore.chunking import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
    from daecore.retrieval import embedders

    monkeypatch.setattr(
        embedders,
        "embedder_providers",
        lambda: ["WebGpuExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice",
        lambda: "GPU acceleration ready (Vulkan)",
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(
            gpu_hardware_detail="GPU 0: Synthetic RTX (UUID: GPU-test)",
        ),
    )
    config = SimpleNamespace(
        embedder_model="model-a",
        index_path="index.db",
    )
    state = RebuildPreflightState(
        served_chunks=1000,
        served_embedder_model="model-a",
        served_embedder_dim="1024",
        served_embedder_max_seq="512",
        served_embedding_semantic_sha256="a" * 64,
        served_geometry_version=f"{GEOMETRY_VERSION}-old",
        served_chunking_contract_version=str(CHUNKING_CONTRACT_VERSION - 1),
        candidate_name="index.g2.db",
        candidate_chunks=920,
        candidate_vectors=900,
        candidate_top_sources=(("docs/large.md", 700), ("notes.jsonl", 200)),
    )
    monkeypatch.setattr(
        "daecore.storage.index.model_policy.infer_embed_dim", lambda _model: 1024,
    )
    monkeypatch.setattr(
        "daecore.config.effective_embedder_max_seq", lambda _model: 512,
    )

    _render_refresh_preflight(
        config,
        cold=False,
        reembed_only=False,
        refresh_all=True,
        registry=_registry_stub(2),
        state=state,
    )

    out = capsys.readouterr().out
    assert "2 registered workspaces" in out
    assert "geometry migration required" in out
    assert "exact new chunk count follows parsing" in out
    assert "byte-identical text" in out
    assert "exact reuse count follows preparation" in out
    assert "900 vectors already durable" in out
    assert "semantic contract validation" in out
    # The compute row is terse: provider — device, nothing else.
    assert "Vulkan — GPU 0: Synthetic RTX" in out
    assert "80 fewer chunks than the served corpus" in out
    assert "docs/large.md (700)" in out


def test_refresh_preflight_warns_when_unserved_candidate_expanded(capsys, monkeypatch):
    from daecore.retrieval import embedders

    monkeypatch.setattr(embedders, "embedder_providers", lambda: [])
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None,
    )
    # Pin hardware detection: the compute row names the real GPU otherwise,
    # making these expectations depend on the machine running the tests.
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    config = SimpleNamespace(embedder_model="model-a", index_path="index.db")

    _render_refresh_preflight(
        config,
        cold=False,
        reembed_only=False,
        refresh_all=True,
        registry=_registry_stub(1),
        state=RebuildPreflightState(
            served_chunks=13_049,
            candidate_name="index.db.gen-0018",
            candidate_chunks=28_597,
            candidate_vectors=0,
            candidate_top_sources=(
                ("scripts/kaggle/classifier-refit/dataset/train.jsonl", 7_868),
                ("scripts/kaggle/classifier-refit/dataset/dev.jsonl", 1_889),
            ),
        ),
    )

    out = capsys.readouterr().out
    assert "15,548 more chunks than the served corpus" in out
    assert "scripts/kaggle/classifier-refit/dataset/train.jsonl (7,868)" in out
    assert "review the largest prepared sources below" in out
    assert "press Ctrl-C now if they are unexpected" in out


def test_refresh_cold_preflight_never_promises_reuse(monkeypatch, capsys):
    from daecore.retrieval import embedders

    monkeypatch.setattr(
        embedders, "embedder_providers", lambda: ["CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None,
    )
    # Pin hardware detection: the compute row names the real GPU otherwise,
    # making these expectations depend on the machine running the tests.
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    config = SimpleNamespace(embedder_model="model-a", index_path="index.db")

    _render_refresh_preflight(
        config,
        cold=True,
        reembed_only=False,
        refresh_all=True,
        registry=_registry_stub(1),
        state=RebuildPreflightState(served_chunks=1000),
    )

    out = capsys.readouterr().out
    assert "CPU" in out
    assert "disabled by --cold" in out
    assert "eligible" not in out


def test_refresh_receipt_explains_reused_and_new_vectors_without_debug_syntax(capsys):
    _render_refresh_build_receipt({
        "chunk_count": 1000,
        "cached": 900,
        "embedded": 100,
        "mode": "full",
        "metrics": {
            "vectors_reused_candidate": 50,
            "vectors_reused_serving": 850,
        },
    })

    out = capsys.readouterr().out
    assert "1000 chunks indexed" in out
    assert "full source refresh" in out
    assert "900 reused" in out
    assert "850 by byte-identical text" in out
    assert "50 resumed from the candidate" in out
    assert "100 newly generated" in out
    assert "cached=" not in out
    assert "mode=" not in out


def test_refresh_cold_requires_all_before_workspace_resolution(monkeypatch, capsys):
    from daecore.cli import exit_codes

    monkeypatch.setattr(
        retrieval,
        "_require_registered_workspace",
        lambda _args: pytest.fail("invalid cold mode reached workspace resolution"),
    )

    rc = retrieval._cmd_refresh(
        SimpleNamespace(
            cold=True,
            incremental=False,
            rebuild_global=False,
            reembed_only=False,
        ),
        connected=True,
    )

    assert rc == exit_codes.USAGE
    err = capsys.readouterr().err
    assert "--cold requires --all" in err
    assert "daecore refresh --all --cold" in err


def test_plain_refresh_promotes_a_hard_config_swap_to_global_cold(
    monkeypatch, tmp_path,
):
    repo = tmp_path / 'registered-repo'
    repo.mkdir()
    monkeypatch.chdir(repo)
    _register_cwd(repo)
    config = SimpleNamespace(
        index_path=tmp_path / 'index.db',
        sources=(),
        is_global=True,
        authority_geometry_hash='new-geometry',
    )
    monkeypatch.setattr(retrieval, '_load_config', lambda _args: config)
    monkeypatch.setattr(
        retrieval, '_hard_refresh_required', lambda _config: True,
    )
    monkeypatch.setattr(
        'daecore.inference.accelerator.accelerator_notice', lambda: None,
    )
    monkeypatch.setattr(
        'daecore.inference.accelerator.detect_accelerator_status',
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    from daecore.retrieval.build import global_build, workspace_build

    calls: list[bool] = []
    monkeypatch.setattr(
        global_build,
        'build_global_index',
        lambda *_args, cold=False, **_kwargs: calls.append(cold) or {
            'chunk_count': 2,
            'cached': 0,
            'embedded': 2,
            'mode': 'cold',
        },
    )
    monkeypatch.setattr(
        workspace_build,
        'build_workspace_index',
        lambda *_args, **_kwargs: pytest.fail('hard swap used scoped refresh'),
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=False)
    )

    assert rc == 0
    assert calls == [True]


def test_approved_install_refresh_stays_scoped_before_the_first_generation(
    monkeypatch, tmp_path,
):
    """Frozen install inputs own scope; missing serving state cannot widen it."""
    from daecore.workspace.registry import load_registry

    repo = tmp_path / 'registered-repo'
    repo.mkdir()
    ident = _register_cwd(repo)
    config = SimpleNamespace(
        index_path=tmp_path / 'index.db',
        sources=(),
        is_global=True,
        authority_geometry_hash='approved-geometry',
    )
    registry = load_registry()
    monkeypatch.setattr(
        retrieval, '_hard_refresh_required', lambda _config: True,
    )
    monkeypatch.setattr(
        'daecore.inference.accelerator.accelerator_notice', lambda: None,
    )
    monkeypatch.setattr(
        'daecore.inference.accelerator.detect_accelerator_status',
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    from daecore.retrieval.build import global_build, workspace_build

    scoped = []
    monkeypatch.setattr(
        workspace_build,
        'build_workspace_index',
        lambda *_args, **kwargs: scoped.append(kwargs) or {
            'chunk_count': 2,
            'cached': 2,
            'embedded': 0,
            'mode': 'cached',
        },
    )
    monkeypatch.setattr(
        global_build,
        'build_global_index',
        lambda *_args, **_kwargs: pytest.fail(
            'approved workspace refresh widened to every workspace'
        ),
    )

    rc = retrieval._cmd_refresh(
        SimpleNamespace(
            cold=False,
            rebuild_global=False,
            reembed_only=False,
            workspace_root=repo,
            incremental=False,
        ),
        config_override=config,
        connected=True,
        workspace_config_overrides={ident.workspace_id: config},
        registry_override=registry,
    )

    assert rc == 0
    assert len(scoped) == 1


def test_plain_hard_refresh_is_installation_wide_from_an_unregistered_cwd(
    monkeypatch, tmp_path,
):
    registered = tmp_path / 'registered-repo'
    registered.mkdir()
    _register_cwd(registered)
    outside = tmp_path / 'outside'
    outside.mkdir()
    monkeypatch.chdir(outside)
    config = SimpleNamespace(
        index_path=tmp_path / 'index.db',
        sources=(),
        is_global=True,
        authority_geometry_hash='new-geometry',
    )
    monkeypatch.setattr(retrieval, '_load_config', lambda _args: config)
    monkeypatch.setattr(
        retrieval, '_hard_refresh_required', lambda _config: True,
    )
    monkeypatch.setattr(
        'daecore.inference.accelerator.accelerator_notice', lambda: None,
    )
    monkeypatch.setattr(
        'daecore.inference.accelerator.detect_accelerator_status',
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    from daecore.retrieval.build import global_build, workspace_build

    calls: list[bool] = []
    monkeypatch.setattr(
        global_build,
        'build_global_index',
        lambda *_args, cold=False, **_kwargs: calls.append(cold) or {
            'chunk_count': 2,
            'cached': 0,
            'embedded': 2,
            'mode': 'cold',
        },
    )
    monkeypatch.setattr(
        workspace_build,
        'build_workspace_index',
        lambda *_args, **_kwargs: pytest.fail('hard swap used scoped refresh'),
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=False)
    )

    assert rc == 0
    assert calls == [True]


def test_reembed_only_refuses_a_pending_hard_config_swap(
    monkeypatch, tmp_path, capsys,
):
    """A narrow maintenance mode must not half-apply hard configuration."""
    from daecore.cli import exit_codes

    repo = tmp_path / 'registered-repo'
    repo.mkdir()
    monkeypatch.chdir(repo)
    _register_cwd(repo)
    config = SimpleNamespace(
        index_path=tmp_path / 'index.db',
        sources=(),
        is_global=True,
        authority_geometry_hash='new-geometry',
    )
    monkeypatch.setattr(retrieval, '_load_config', lambda _args: config)
    monkeypatch.setattr(
        retrieval, '_hard_refresh_required', lambda _config: True,
    )
    from daecore.retrieval.build import reembed

    monkeypatch.setattr(
        reembed,
        'reembed_index',
        lambda *_args, **_kwargs: pytest.fail('hard swap reached re-embedding'),
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=True)
    )

    assert rc == exit_codes.FAILED
    err = capsys.readouterr().err
    assert 'cannot use --reembed-only' in err
    assert 'daecore refresh' in err


def test_hard_refresh_detection_uses_served_authority_geometry(
    monkeypatch, tmp_path,
):
    from daecore.storage.index import connections, metadata

    index_path = tmp_path / 'index.db'
    index_path.write_bytes(b'placeholder')
    config = SimpleNamespace(
        index_path=index_path,
        authority_geometry_hash='new-geometry',
    )
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(connections, 'open_db_readonly', lambda *_a, **_k: conn)
    monkeypatch.setattr(
        metadata,
        'get_meta',
        lambda _conn, key: 'old-geometry'
        if key == 'authority_geometry_hash'
        else None,
    )
    monkeypatch.setattr(
        'daecore.storage.index.pointer.resolve_index_path',
        lambda _path: index_path,
    )

    assert retrieval._hard_refresh_required(config) is True


def test_refresh_cold_usage_error_precedes_autonomous_drift_capture(
    monkeypatch,
    capsys,
):
    from daecore.cli import exit_codes
    from daecore.cli import parser as cli_parser

    monkeypatch.setattr(
        cli_parser.sys,
        "argv",
        ["daecore", "refresh", "--cold"],
    )
    monkeypatch.setattr(
        cli_parser,
        "_maybe_capture_drift",
        lambda _args: pytest.fail("usage error reached drift capture"),
    )

    with pytest.raises(SystemExit) as exc_info:
        cli_parser._dispatch()

    assert exc_info.value.code == exit_codes.USAGE
    assert "--cold requires --all" in capsys.readouterr().err


def test_refresh_refuses_when_registry_exists_but_workspace_absent(
    monkeypatch, tmp_path, capsys
):
    # The real intake case: a populated global registry that does NOT contain
    # cwd -> refuse, point at absorb, and index nothing. Configuration loads
    # first because a staged hard swap is installation-wide and may validly run
    # from outside every workspace. Registering a DIFFERENT workspace makes
    # the registry non-null without registering cwd.
    other = tmp_path / "other-repo"
    other.mkdir()
    _register_cwd(other)
    repo = tmp_path / "fresh-repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    monkeypatch.setattr(
        retrieval, "_load_config", lambda _args: _make_full_cfg(tmp_path),
    )
    monkeypatch.setattr(retrieval, "_hard_refresh_required", lambda _cfg: False)

    rc = retrieval.cmd_refresh(SimpleNamespace(incremental=False, reembed_only=False))

    assert rc == 1
    err = capsys.readouterr().err
    assert "absorb" in err
    assert "not registered" in err.lower()


def test_refresh_refuses_when_no_registry_at_all(monkeypatch, tmp_path, capsys):
    # No registry file (empty registry) = nothing has been absorbed: a bare
    # `daecore refresh` must REFUSE and point at the deliberate intake verb,
    # NOT silently build a throwaway per-repo index (a deliberate operator decision —
    # absorb/install are the only intake paths). Regression-inverts the prior
    # single-repo passthrough.
    repo = tmp_path / "solo-repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )

    monkeypatch.setattr(
        retrieval, "_load_config", lambda _args: _make_full_cfg(tmp_path),
    )
    monkeypatch.setattr(retrieval, "_hard_refresh_required", lambda _cfg: False)

    rc = retrieval.cmd_refresh(SimpleNamespace(incremental=False, reembed_only=False))

    assert rc == 1
    err = capsys.readouterr().err
    assert "\u2717 no workspace registered" in err
    assert "fix: daecore absorb <path>" in err
    assert "ERROR:" not in err


def test_refresh_proceeds_to_global_when_registered(monkeypatch, tmp_path):
    # Registered workspace -> gate passes; registry presence makes is_global True
    # so refresh rebuilds the shared global index (build_global_index).
    repo = tmp_path / "registered-repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _register_cwd(repo)

    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    calls: list[str] = []
    from daecore.retrieval.build import global_build

    monkeypatch.setattr(
        global_build,
        "build_global_index",
        # **_kwargs: the scoped fallback forwards yield_to_manual_priority;
        # this test is about routing, not preemption.
        lambda _cfg, _reg, **_kwargs: calls.append("global")
        or {"chunk_count": 3, "cached": 0, "embedded": 3, "workspaces": 1},
        raising=False,
    )

    rc = retrieval.cmd_refresh(SimpleNamespace(incremental=False, reembed_only=False))

    assert rc == 0
    assert calls == ["global"]


def test_refresh_rebuild_global_bypasses_cwd_gate_when_registry_nonempty(
    monkeypatch, tmp_path
):
    # The `--all` path (also set by update/import/install, which mean "rebuild the
    # index" not "intake cwd") skips the per-workspace CWD gate even in an
    # unregistered cwd — but only when the registry is non-empty (there is
    # something to rebuild). A populated registry makes is_global True, so the
    # rebuild routes to build_global_index.
    other = tmp_path / "other-repo"
    other.mkdir()
    _register_cwd(other)
    repo = tmp_path / "fresh-repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    cfg = SimpleNamespace(index_path=tmp_path / "index.db", sources=(), is_global=True)
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: cfg)
    calls: list[str] = []
    from daecore.retrieval.build import global_build

    monkeypatch.setattr(
        global_build,
        "build_global_index",
        lambda _cfg, _reg: calls.append("global")
        or {"chunk_count": 1, "cached": 0, "embedded": 1, "workspaces": 1},
        raising=False,
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=False, rebuild_global=True)
    )

    assert rc == 0
    assert calls == ["global"]


def test_refresh_reports_partial_when_memory_projection_is_incomplete(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.cli import exit_codes
    from daecore.retrieval.build import global_build

    other = tmp_path / "other-repo"
    other.mkdir()
    _register_cwd(other)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice",
        lambda: None,
    )
    config = SimpleNamespace(
        index_path=tmp_path / "index.db",
        sources=(),
        is_global=True,
    )
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        global_build,
        "build_global_index",
        lambda *_args, **_kwargs: {
            "chunk_count": 2,
            "cached": 0,
            "embedded": 2,
            "memory_projection_degraded": True,
            "memory_projection_error_type": "MemoryStoreUnavailable",
        },
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(
            incremental=False,
            reembed_only=False,
            rebuild_global=True,
        )
    )

    assert rc == exit_codes.DRIFT
    assert "memory projection incomplete" in capsys.readouterr().err


def _global_refresh_config(monkeypatch, tmp_path):
    """A registered home whose `--all` refresh reaches the build dispatch."""
    other = tmp_path / "other-repo"
    other.mkdir()
    _register_cwd(other)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None,
    )
    # Pin hardware detection: the compute row names the real GPU otherwise,
    # making these expectations depend on the machine running the tests.
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    config = SimpleNamespace(
        index_path=tmp_path / "index.db",
        sources=(),
        is_global=True,
    )
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: config)
    return config


def _refuse_build(monkeypatch):
    """Fail loudly if a rebuild is started; recovery must replace it."""
    from daecore.retrieval.build import global_build

    def _boom(*_args, **_kwargs):
        raise AssertionError(
            "a rebuild was started over an interrupted publication"
        )

    monkeypatch.setattr(global_build, "build_global_index", _boom)


def test_refresh_all_completes_an_interrupted_publication_instead_of_rebuilding(
    monkeypatch, tmp_path, capsys,
):
    # The crash-after-flip contract at the operator surface: the served
    # generation is already fresher than the one it replaced, so refresh
    # FINISHES its publication rather than paying for a whole new build.
    from daecore.cli import exit_codes
    from daecore.retrieval.build import publication as build_publication
    from daecore.retrieval.build.reconcile import PublicationOutcome

    config = _global_refresh_config(monkeypatch, tmp_path)
    _refuse_build(monkeypatch)
    seen: list[tuple] = []

    def _complete(cfg, registry):
        seen.append((cfg, registry))
        return PublicationOutcome(complete=True, rounds=2, applied_created=1)

    monkeypatch.setattr(build_publication, "complete_interrupted_publication", _complete)

    rc = retrieval.cmd_refresh(
        SimpleNamespace(
            incremental=False, reembed_only=False, rebuild_global=True,
        )
    )

    assert rc == exit_codes.OK
    out = capsys.readouterr().out
    assert "completed a previously interrupted publication" in out
    # Pin the wiring, not just the routing: recovery reconciles against the
    # config this refresh resolved and the registry it validated, or it would
    # complete some other home's generation.
    assert len(seen) == 1
    seen_config, seen_registry = seen[0]
    assert seen_config is config
    assert seen_registry is not None and seen_registry.workspaces


def test_refresh_all_is_non_success_when_the_publication_cannot_be_completed(
    monkeypatch, tmp_path, capsys,
):
    # Recovery that does not converge still leaves the generation SERVED; the
    # only thing withheld is the success claim.
    from daecore.cli import exit_codes
    from daecore.retrieval.build import publication as build_publication
    from daecore.retrieval.build.reconcile import PublicationOutcome

    _global_refresh_config(monkeypatch, tmp_path)
    _refuse_build(monkeypatch)
    monkeypatch.setattr(
        build_publication,
        "complete_interrupted_publication",
        lambda *_a, **_k: PublicationOutcome(
            complete=False, reason="the source inventory could not be captured",
        ),
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(
            incremental=False, reembed_only=False, rebuild_global=True,
        )
    )

    assert rc != exit_codes.OK
    assert rc == exit_codes.DRIFT
    err = capsys.readouterr().err
    assert "interrupted publication not completed" in err
    assert "could not be captured" in err


def test_refresh_all_rebuilds_normally_when_no_publication_was_interrupted(
    monkeypatch, tmp_path,
):
    # `None` is the "nothing to complete" signal; a healthy home must still get
    # the rebuild it asked for.
    from daecore.cli import exit_codes
    from daecore.retrieval.build import global_build
    from daecore.retrieval.build import publication as build_publication

    _global_refresh_config(monkeypatch, tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(
        build_publication, "complete_interrupted_publication", lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        global_build,
        "build_global_index",
        lambda *_a, **_k: calls.append("global")
        or {"chunk_count": 4, "cached": 0, "embedded": 4},
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(
            incremental=False, reembed_only=False, rebuild_global=True,
        )
    )

    assert rc == exit_codes.OK
    assert calls == ["global"]


def test_refresh_all_cold_skips_publication_resume_and_forwards_cold(
    monkeypatch, tmp_path,
):
    from daecore.cli import exit_codes
    from daecore.retrieval.build import global_build
    from daecore.retrieval.build import publication as build_publication

    _global_refresh_config(monkeypatch, tmp_path)
    calls: list[bool] = []
    monkeypatch.setattr(
        build_publication,
        "complete_interrupted_publication",
        lambda *_a, **_k: pytest.fail(
            "an explicit cold rebuild must not return through warm recovery"
        ),
    )
    monkeypatch.setattr(
        global_build,
        "build_global_index",
        lambda *_a, cold=False, **_k: calls.append(cold)
        or {
            "chunk_count": 4,
            "cached": 0,
            "embedded": 4,
            "mode": "cold",
        },
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(
            cold=True,
            incremental=False,
            reembed_only=False,
            rebuild_global=True,
        )
    )

    assert rc == exit_codes.OK
    assert calls == [True]


def test_refresh_reports_non_success_when_publication_did_not_complete(
    monkeypatch, tmp_path, capsys,
):
    # A build whose post-flip completion was withheld published a generation
    # that IS being served -- reporting exit 0 would tell CI the index is
    # attested current when nothing proved it.
    from daecore.cli import exit_codes
    from daecore.retrieval.build import global_build
    from daecore.retrieval.build import publication as build_publication

    _global_refresh_config(monkeypatch, tmp_path)
    monkeypatch.setattr(
        build_publication, "complete_interrupted_publication", lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        global_build,
        "build_global_index",
        lambda *_a, **_k: {
            "chunk_count": 4,
            "cached": 0,
            "embedded": 4,
            "publication_incomplete": "sources kept changing across 3 post-flip "
                                      "reconcile rounds",
        },
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(
            incremental=False, reembed_only=False, rebuild_global=True,
        )
    )

    assert rc == exit_codes.DRIFT
    err = capsys.readouterr().err
    assert "publication did not complete" in err
    assert "post-flip" in err


def test_scoped_refresh_never_probes_for_an_interrupted_publication(
    monkeypatch, tmp_path,
):
    # The recovery path belongs to the whole-index build alone: scoped and
    # delta updates never attest a publication, so probing there would attach
    # completion semantics to a build that cannot earn them.
    from daecore.cli import exit_codes
    from daecore.retrieval.build import global_build
    from daecore.retrieval.build import publication as build_publication

    repo = tmp_path / "registered-repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _register_cwd(repo)
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None,
    )
    # Pin hardware detection: the compute row names the real GPU otherwise,
    # making these expectations depend on the machine running the tests.
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )

    def _boom(*_a, **_k):
        raise AssertionError("the scoped path probed for a crashed publication")

    monkeypatch.setattr(build_publication, "complete_interrupted_publication", _boom)
    monkeypatch.setattr(
        global_build,
        "build_global_index",
        lambda *_a, **_k: {"chunk_count": 3, "cached": 0, "embedded": 3},
        raising=False,
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=False)
    )

    assert rc == exit_codes.OK


def test_refresh_reembed_only_bypasses_cwd_gate_when_registry_nonempty(
    monkeypatch, tmp_path
):
    # `--reembed-only` (embedder swap) re-vectors EXISTING rows in the resolved
    # global index and intakes nothing, so -- like `--all` -- it skips
    # the per-workspace CWD gate and needs only a non-empty registry. It must run
    # from ~ or any unregistered cwd (the natural place for an index-maintenance
    # op such as migrating to a new embedder).
    other = tmp_path / "other-repo"
    other.mkdir()
    _register_cwd(other)
    repo = tmp_path / "fresh-repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    cfg = SimpleNamespace(index_path=tmp_path / "index.db", sources=(), is_global=True)
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: cfg)
    calls: list[str] = []
    from daecore.retrieval.build import reembed

    monkeypatch.setattr(
        reembed,
        "reembed_index",
        lambda _cfg, **_kwargs: calls.append("reembed")
        or {"chunk_count": 2, "cached": 0, "embedded": 2, "mode": "reembed"},
        raising=False,
    )

    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=True)
    )

    assert rc == 0
    assert calls == ["reembed"]


def test_refresh_rebuild_global_refuses_when_registry_empty(
    monkeypatch, tmp_path, capsys
):
    # `--all` skips the per-workspace CWD gate but NOT the empty
    # registry check: with nothing absorbed, there is no index to rebuild, so
    # even the maintenance rebuild path refuses + hints (matches the bare path).
    repo = tmp_path / "fresh-repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    monkeypatch.setattr(
        retrieval, "_load_config", lambda _args: _make_full_cfg(tmp_path),
    )
    monkeypatch.setattr(retrieval, "_hard_refresh_required", lambda _cfg: False)

    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=False, rebuild_global=True)
    )

    assert rc == 1
    err = capsys.readouterr().err
    assert "\u2717 no workspace registered" in err
    assert "fix: daecore absorb <path>" in err


def test_cmd_refresh_always_full_rebuilds_no_incremental_mode(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    # The --incremental command-mode is RETIRED (a deliberate operator decision): refresh
    # is always a full deliberate rebuild through the SOLE global core
    # (build_global_index). A stray `incremental=True` on args is ignored, never
    # routed to a now-deleted incremental builder. The live per-chunk delta is
    # owned by the watcher, not a refresh mode.
    calls: list[str] = []
    cfg = SimpleNamespace(index_path=tmp_path / "index.db", sources=())
    # Even if a caller passes the old flag, it must not change behavior.
    args = SimpleNamespace(incremental=True, reembed_only=False)

    monkeypatch.setattr(retrieval, "_require_registered_workspace", lambda _a: _gate_entry())
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: cfg)
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice",
        lambda: None,
    )
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry", lambda: object(), raising=False
    )

    from daecore.retrieval.build import workspace_build

    # Bare `refresh` routes to the SCOPED per-workspace core (default). It is still
    # a full rebuild — no incremental command-mode.
    monkeypatch.setattr(
        workspace_build,
        "build_workspace_index",
        lambda _cfg, _reg, _ws: calls.append("full")
        or {"chunk_count": 0, "cached": 0, "embedded": 0},
        raising=False,
    )
    # The incremental builder no longer exists; assert no attribute lookup of it.
    assert not hasattr(workspace_build, "build_index_incremental")
    # And the deleted single-repo build core is gone.
    assert not hasattr(workspace_build, "_build_index_core")

    assert retrieval.cmd_refresh(args) == 0

    captured = capsys.readouterr()
    assert calls == ["full"]
    assert "Needs attention — indexed 0 chunk(s)" in captured.out
    # The retired incremental detail fields must not surface.
    assert "updated_files" not in captured.out


def _register_extra(tmp_path, ws_id):
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._authority_fixtures import sync_authority_with_registry

    register_workspace(
        WorkspaceEntry(
            workspace_id=ws_id, display_name=ws_id, root_path=str(tmp_path / ws_id),
            git_remote=None, added_at="2026-06-19T00:00:00Z",
        )
    )
    sync_authority_with_registry()


def test_refresh_scopes_to_cwd_workspace_when_multiple_registered(monkeypatch, tmp_path):
    # MULTIPLE registered workspaces: a bare `refresh` re-indexes ONLY the cwd
    # workspace via the scoped core — NOT the whole global index.
    repo = tmp_path / "registered-repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    ident = _register_cwd(repo)
    _register_extra(tmp_path, "ws-other")  # >1 so scoped != global fallback
    monkeypatch.setattr(retrieval, "_hard_refresh_required", lambda _cfg: False)
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    calls: list[tuple] = []
    from daecore.retrieval.build import global_build, workspace_build
    monkeypatch.setattr(
        workspace_build, "build_workspace_index",
        lambda _c, _reg, ws: calls.append(("scoped", ws)) or {"chunk_count": 2, "cached": 0, "embedded": 2},
        raising=False,
    )
    monkeypatch.setattr(
        global_build, "build_global_index",
        lambda _c, _reg: calls.append(("global", None)) or {"chunk_count": 9},
        raising=False,
    )
    assert retrieval.cmd_refresh(SimpleNamespace(incremental=False, reembed_only=False)) == 0
    assert calls == [("scoped", ident.workspace_id)]  # scoped path, cwd workspace, NOT global


def test_refresh_all_rebuilds_every_workspace(monkeypatch, tmp_path):
    # `--all` (rebuild_global=True) routes to the global core even with >1 workspace.
    repo = tmp_path / "registered-repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _register_cwd(repo)
    _register_extra(tmp_path, "ws-other2")
    monkeypatch.setattr(retrieval, "_hard_refresh_required", lambda _cfg: False)
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    calls: list[str] = []
    from daecore.retrieval.build import global_build, workspace_build
    monkeypatch.setattr(global_build, "build_global_index",
                        lambda _c, _reg: calls.append("global") or {"chunk_count": 9}, raising=False)
    monkeypatch.setattr(workspace_build, "build_workspace_index",
                        lambda _c, _reg, _ws: calls.append("scoped") or {"chunk_count": 2}, raising=False)
    rc = retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=False, rebuild_global=True)
    )
    assert rc == 0
    assert calls == ["global"]


def test_refresh_skips_missing_root_and_publishes_healthy_workspace(
    monkeypatch, tmp_path, capsys, generation_publication_authority,
):
    from daecore.cli import exit_codes

    # Excluding an unavailable root is reported as partial completion while
    # healthy workspace publication still succeeds.
    repo = tmp_path / "registered-repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\n',
        encoding="utf-8",
    )
    (repo / "docs" / "a.md").write_text(
        "# Alpha\n\nEnough body content for the section parser to index a real "
        "chunk into the shared global index.\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(repo)
    _register_cwd(repo)

    # Register a SECOND workspace whose root does not exist on disk.
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    ghost_root = tmp_path / "deleted-repo"  # never created
    register_workspace(
        WorkspaceEntry(
            workspace_id="ws-ghost",
            display_name="ghost",
            root_path=str(ghost_root),
            git_remote=None,
            added_at="2026-06-19T00:00:00Z",
        )
    )
    from tests._authority_fixtures import sync_authority_with_registry
    sync_authority_with_registry()
    assert not ghost_root.exists()

    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: SimpleNamespace(gpu_hardware_detail=None),
    )
    import numpy as np

    from daecore.retrieval import embedders

    class _FakeEmbedder:
        def embed(self, texts, batch_size=None, parallel=None):
            return [np.ones(768, dtype=np.float32) for _ in texts]

    monkeypatch.setattr(embedders, "make_embedder", lambda **_kw: _FakeEmbedder())
    monkeypatch.delenv("DAECORE_CLASSIFIER_DIR", raising=False)

    assert retrieval.cmd_refresh(SimpleNamespace(incremental=False, reembed_only=False)) == exit_codes.PARTIAL
    from daecore.workspace.registry import load_registry

    ghost = load_registry().get('ws-ghost')
    assert ghost.availability == 'inaccessible' and ghost.missing_since == 0

    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert 'unavailable workspace roots excluded' in combined
    assert ghost.root_path in combined.replace('\\', '/')


# ---------------------------------------------------------------------------
# Daemon notice tests (Edit 1: tail of cmd_refresh)
# ---------------------------------------------------------------------------

def _make_alive_snap(accel_label: str = 'Vulkan', port: int = 7424) -> dict:
    """Minimal build_snapshot return dict with alive=True."""
    return {
        'alive': True,
        'port': port,
        'accelerator': {'label': accel_label, 'providers': ['WebGpuExecutionProvider']},
        'models_warm': True,
        # other keys are not read by cmd_refresh tail
    }


def _make_full_cfg(tmp_path):
    return SimpleNamespace(index_path=tmp_path / "index.db", sources=())


def _patch_build_global(monkeypatch, result=None):
    # Patch BOTH build paths (default scoped + `--all` global) and a stub
    # registry so the daemon-notice tail is exercised model-free regardless of
    # which path the test's args select.
    from daecore.retrieval.build import global_build, workspace_build
    if result is None:
        result = {"chunk_count": 1, "cached": 0, "embedded": 1, "workspaces": 1}
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry", lambda: object(), raising=False
    )
    monkeypatch.setattr(global_build, "build_global_index", lambda _c, _reg: result, raising=False)
    monkeypatch.setattr(
        workspace_build, "build_workspace_index", lambda _c, _reg, _ws: result, raising=False
    )


def test_cmd_refresh_restarts_daemon_when_alive(monkeypatch, tmp_path):
    """When build_snapshot reports alive=True (and chunk_count > 0), cmd_refresh
    auto-invokes cmd_restart so every runtime reopens the fresh generation
    immediately, instead of the retired static "daemon running on <port>"
    advisory print. Restart is mocked out: a real cmd_restart drains/spawns a
    daemon, which is neither hermetic nor what this unit test is pinning."""
    monkeypatch.setattr(retrieval, "_require_registered_workspace", lambda _a: _gate_entry())
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: _make_full_cfg(tmp_path))
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    _patch_build_global(monkeypatch)

    monkeypatch.setattr(
        "daecore.daemon.status.build_snapshot",
        lambda **_kw: _make_alive_snap(accel_label='Vulkan', port=7424),
    )
    from daecore.cli import restart_commands
    restart_calls = []
    monkeypatch.setattr(
        restart_commands, "cmd_restart",
        lambda args, **_kwargs: restart_calls.append(args) or 0,
    )

    args = SimpleNamespace(incremental=False, reembed_only=False)
    rc = retrieval.cmd_refresh(args)
    assert rc == 0
    assert restart_calls == [args], (
        "an alive daemon (chunk_count > 0) must be auto-restarted after refresh"
    )


def test_cmd_refresh_reports_partial_when_restart_fails(monkeypatch, tmp_path, capsys):
    """Publication succeeded, but readiness is partial until restart applies."""
    monkeypatch.setattr(retrieval, "_require_registered_workspace", lambda _a: _gate_entry())
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: _make_full_cfg(tmp_path))
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    _patch_build_global(monkeypatch)

    monkeypatch.setattr(
        "daecore.daemon.status.build_snapshot",
        lambda **_kw: _make_alive_snap(),
    )
    from daecore.cli import restart_commands

    def _boom(_args, **_kwargs):
        raise RuntimeError("daemon busy")

    monkeypatch.setattr(restart_commands, "cmd_restart", _boom)

    rc = retrieval.cmd_refresh(SimpleNamespace(incremental=False, reembed_only=False))
    from daecore.cli import exit_codes

    assert rc == exit_codes.FAILED

    out = capsys.readouterr().out
    assert "automatic restart failed" in out
    assert "daecore restart" in out


def test_refresh_composes_real_restart_under_one_ordered_terminal_verdict(
    monkeypatch, tmp_path, capsys,
):
    """The restart child contributes detail, never a second lifecycle/final."""
    monkeypatch.setattr(retrieval, "_require_registered_workspace", lambda _a: _gate_entry())
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: _make_full_cfg(tmp_path))
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    _patch_build_global(monkeypatch)
    monkeypatch.setenv("DAECORE_ARTIFACT_PRUNE_DISABLED", "1")
    monkeypatch.setattr(
        "daecore.daemon.status.build_snapshot",
        lambda **_kw: _make_alive_snap(),
    )
    monkeypatch.setattr("daecore.daemon.spawn_guard.daemon_spawn_refusal", lambda: None)
    monkeypatch.setattr(
        "daecore.daemon.process_control.resolve_endpoint",
        lambda: ("http://127.0.0.1:7424", "127.0.0.1", 7424, False),
    )
    health = iter((None, {"runtime_fingerprint": "new-runtime", "version": "1.2.3"}))
    monkeypatch.setattr(
        "daecore.daemon.process_control.daemon_health",
        lambda *_args: next(health),
    )
    monkeypatch.setattr("daecore.relay.tcp_alive", lambda *_a: False)
    monkeypatch.setattr(
        "daecore.daemon.process_control.spawn_and_wait",
        lambda *_a: True,
    )

    rc = retrieval.cmd_refresh(SimpleNamespace(incremental=False, reembed_only=False))

    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("lifecycle: Index refresh") == 1
    assert "lifecycle: Daemon restart" not in out
    assert out.count("  Ready — indexed ") == 1
    kinds = [
        line.strip().split(":", 1)[0]
        for line in out.splitlines()
        if line.startswith(("  resolved:", "  preflight:", "  apply:", "  verify:"))
    ]
    rank = {"resolved": 0, "preflight": 1, "apply": 2, "verify": 3}
    assert [rank[kind] for kind in kinds] == sorted(rank[kind] for kind in kinds)


def test_cmd_refresh_silent_when_daemon_not_alive(monkeypatch, tmp_path, capsys):
    """When build_snapshot reports alive=False, no daemon notice is printed."""
    monkeypatch.setattr(retrieval, "_require_registered_workspace", lambda _a: _gate_entry())
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: _make_full_cfg(tmp_path))
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    _patch_build_global(monkeypatch)

    monkeypatch.setattr(
        "daecore.daemon.status.build_snapshot",
        lambda **_kw: {'alive': False},
    )

    rc = retrieval.cmd_refresh(SimpleNamespace(incremental=False, reembed_only=False))
    assert rc == 0

    out = capsys.readouterr().out
    # No daemon notice — but no crash either
    # The summary line will mention "chunks"; "daemon running on" must NOT appear
    assert "daemon running on" not in out


def test_refresh_advisory_never_provisions_an_empty_memory_store(
    monkeypatch, tmp_path,
):
    """Post-build memory diagnostics are read-only on a fresh installation."""
    monkeypatch.setattr(
        retrieval, '_require_registered_workspace', lambda _a: _gate_entry(),
    )
    monkeypatch.setattr(
        retrieval, '_load_config', lambda _a: _make_full_cfg(tmp_path),
    )
    monkeypatch.setattr(
        'daecore.inference.accelerator.accelerator_notice', lambda: None,
    )
    _patch_build_global(monkeypatch)
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot', lambda **_kw: {'alive': False},
    )

    from daecore.memory import store as memory_store

    observed = []

    def absent_store(_config, *, create=True, **_kwargs):
        observed.append(create)
        raise memory_store.StoreNotProvisionedError('no owned memory')

    monkeypatch.setattr(memory_store, 'MemoryStore', absent_store)

    assert retrieval.cmd_refresh(
        SimpleNamespace(incremental=False, reembed_only=False)
    ) == 0
    assert observed == [False]


def test_cmd_refresh_never_raises_when_build_snapshot_raises(monkeypatch, tmp_path):
    """A crash in build_snapshot must never propagate — cmd_refresh always returns 0."""
    monkeypatch.setattr(retrieval, "_require_registered_workspace", lambda _a: _gate_entry())
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: _make_full_cfg(tmp_path))
    monkeypatch.setattr("daecore.inference.accelerator.accelerator_notice", lambda: None)
    _patch_build_global(monkeypatch)

    def _boom(**_kw):
        raise ConnectionRefusedError("daemon unreachable")

    monkeypatch.setattr("daecore.daemon.status.build_snapshot", _boom)

    rc = retrieval.cmd_refresh(SimpleNamespace(incremental=False, reembed_only=False))
    assert rc == 0


def _refresh_with_config(tmp_path) -> int:
    return retrieval.cmd_refresh(
        SimpleNamespace(reembed_only=False),
        config_override=SimpleNamespace(index_path=tmp_path / 'index.db'),
    )


def test_a_pending_profile_transition_blocks_refresh_and_points_at_update(tmp_path, capsys):
    # Refresh never builds over an interrupted update's transition; the update converges it.
    from daecore.cli import exit_codes
    from daecore.inference import profile

    profile.invalidate_cache()
    profile.write_activation(
        requested_mode='cpu', requested_source='explicit', profile=profile.FLOOR_PROFILE,
        runtime_target=str(tmp_path / 'runtime' / 'daecore-1.0.0'), onnx_runtime_version='1.24.4',
        selection_reason='test', verification_detail='test',
    )
    profile.record_pending(
        profile=profile.FLOOR_PROFILE, runtime_target=str(tmp_path / 'runtime' / 'daecore-1.1.0'),
        reason='runtime-transition', served_generation=None,
    )

    assert _refresh_with_config(tmp_path) == exit_codes.FAILED
    err = capsys.readouterr().err
    assert 'pending profile transition cannot be completed' in err
    assert "'runtime-transition'" in err
    assert 'daecore update' in err


def test_unreadable_profile_state_blocks_refresh(tmp_path, capsys):
    from daecore.cli import exit_codes
    from daecore.inference import profile

    profile.state_path().parent.mkdir(parents=True, exist_ok=True)
    profile.state_path().write_text('{broken', encoding='utf-8')
    profile.invalidate_cache()

    assert _refresh_with_config(tmp_path) == exit_codes.FAILED
    assert 'execution-profile state is unreadable' in capsys.readouterr().err
