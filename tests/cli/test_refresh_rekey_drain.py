"""`daecore refresh` drains content-rekey debt before the reproject.

A record written under the legacy scope-keyed id is stranded off its content-only
id; a later exact-repeat ``remember`` misses it and duplicates instead of
reinforcing. The self-heal is NOT in the ``remember`` hot path (the write-time
legacy probe was deliberately removed -- a clean break). Instead an operator
``daecore refresh --all`` (the global rebuild that reprojects the memory store)
opportunistically drains the debt as its pre-reproject step, gated on a cheap
census so a clean store is a no-op. These tests cover the drain helper directly
and its wiring gate in ``_cmd_refresh`` (operator global refresh only, never for a
scoped refresh, reembed-only, or the daemon convergence pass).
"""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.cli import retrieval_commands as retrieval
from daecore.memory import MemoryStore
from daecore.memory.migrations.content_rekey import content_rekey
from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier, memory_id


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    """Isolate DAECORE_HOME so nothing touches the real home."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "daecore-home"))


def _seed_record(store, content, stale_id):
    """Write a record at `stale_id` directly through the backend (mirrors the
    content-rekey suite's seeding). A stale_id != content-only id is stranded."""
    created = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    rec = MemoryRecord(
        id=stale_id,
        content=content,
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source="test",
        types=["trap"],
        workspace_id="repo-a",
        created_at=created,
        updated_at=created,
        observed_at=created,
        last_activated_at=created,
        content_type="trap",
        epistemic_class="agent_authored",
        validation_status="unverified",
    )
    with store._locked():
        existing = store._backend._read_records()
        existing[rec.id] = rec
        store._backend._write_records(existing)


# --------------------------------------------------------------------------- #
# Drain helper (unit)                                                          #
# --------------------------------------------------------------------------- #

def test_drain_rekeys_stranded_record(tmp_path):
    loc = tmp_path / "store"
    store = MemoryStore(loc)
    _seed_record(store, "drain me content", "mem_stale_legacy_id")
    assert content_rekey(store, apply=False)["records_rekeyed"] == 1  # debt present

    retrieval._drain_content_rekey_debt(loc)

    assert content_rekey(store, apply=False)["records_rekeyed"] == 0  # drained
    assert {r.id for r in store.list_records(include_inactive=True)} == {
        memory_id("drain me content")
    }
    # A recovery backup was taken before the mutation.
    assert (store.memory_dir / "backups" / "content-rekey").exists()


def test_drain_noop_on_clean_store(tmp_path):
    loc = tmp_path / "store"
    store = MemoryStore(loc)
    # A record already keyed at its content-only id is not stranded.
    _seed_record(store, "already uniform", memory_id("already uniform"))
    assert content_rekey(store, apply=False)["records_rekeyed"] == 0

    retrieval._drain_content_rekey_debt(loc)

    # No mutation and no backup for a clean store.
    assert not (store.memory_dir / "backups" / "content-rekey").exists()
    assert {r.id for r in store.list_records(include_inactive=True)} == {
        memory_id("already uniform")
    }


def test_drain_silent_on_absent_store(tmp_path, capsys):
    # No store on disk -> silent skip, no crash, no output.
    retrieval._drain_content_rekey_debt(tmp_path / "nonexistent")
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == ""


def test_drain_defers_collision_merges_to_the_operator(tmp_path, capsys):
    """A multi-record content collision is NEVER auto-merged by refresh: a
    merge can bury a live record or fold cross-scope metadata, so the drain
    re-keys only the safe singleton and warns the operator toward the
    explicit `store rekey` preview + apply."""
    loc = tmp_path / "store"
    store = MemoryStore(loc)
    _seed_record(store, "colliding content", "mem_stale_dup_a")
    _seed_record(store, "colliding content", "mem_stale_dup_b")
    _seed_record(store, "safe singleton content", "mem_stale_single")

    retrieval._drain_content_rekey_debt(loc)

    ids = {r.id for r in store.list_records(include_inactive=True)}
    # The singleton was re-keyed; BOTH collision members survive untouched.
    assert ids == {
        "mem_stale_dup_a",
        "mem_stale_dup_b",
        memory_id("safe singleton content"),
    }
    out = capsys.readouterr().out
    assert "content-collision group(s) need review" in out
    assert "store rekey" in out


def test_drain_collision_only_store_warns_without_backup_or_mutation(
    tmp_path, capsys,
):
    """When the ONLY debt is deferred collisions there is nothing safe to
    apply: no backup, no store rewrite — just the operator-facing warning."""
    loc = tmp_path / "store"
    store = MemoryStore(loc)
    _seed_record(store, "collision only content", "mem_stale_dup_a")
    _seed_record(store, "collision only content", "mem_stale_dup_b")

    retrieval._drain_content_rekey_debt(loc)

    assert not (store.memory_dir / "backups" / "content-rekey").exists()
    ids = {r.id for r in store.list_records(include_inactive=True)}
    assert ids == {"mem_stale_dup_a", "mem_stale_dup_b"}
    out = capsys.readouterr().out
    assert "content-collision group(s) need review" in out


def test_drain_warns_on_apply_failure(tmp_path, monkeypatch, capsys):
    loc = tmp_path / "store"
    store = MemoryStore(loc)
    _seed_record(store, "undrainable body", "mem_stale_x")
    real = content_rekey

    def _boom(store_arg, *, apply=False, **kw):
        # Census still surfaces the debt; only the mutating apply fails.
        if apply:
            raise RuntimeError("backend locked")
        return real(store_arg, apply=False, **kw)

    monkeypatch.setattr(
        "daecore.memory.migrations.content_rekey.content_rekey", _boom, raising=True
    )

    retrieval._drain_content_rekey_debt(loc)  # must NOT raise

    assert "content-rekey drain deferred" in capsys.readouterr().out
    # Apply failed -> store still stranded, refresh left it as-is.
    assert real(store, apply=False)["records_rekeyed"] == 1


# --------------------------------------------------------------------------- #
# Wiring gate in _cmd_refresh                                                  #
# --------------------------------------------------------------------------- #

def _spy_drain(monkeypatch):
    calls: list[object] = []
    monkeypatch.setattr(
        retrieval, "_drain_content_rekey_debt", lambda cfg: calls.append(cfg)
    )
    return calls


def _patch_refresh_frame(monkeypatch, tmp_path):
    """Patch _cmd_refresh's frame so a global rebuild reaches (and stops at) the
    build core without any real index/daemon work. The build raises a sentinel so
    the test never depends on the daemon-restart tail; the drain gate runs BEFORE
    the build, so the spy state is fully determined by the gate."""
    from daecore.retrieval import indexer

    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None
    )
    monkeypatch.setattr(retrieval, "_approved_install_config_matches", lambda _c: True)
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry",
        lambda: SimpleNamespace(workspaces={"ws": 1}),
        raising=False,
    )

    class _Stop(Exception):
        pass

    def _stop(*_a, **_k):
        raise _Stop()

    monkeypatch.setattr(indexer, "build_global_index", _stop, raising=False)
    monkeypatch.setattr(indexer, "build_workspace_index", _stop, raising=False)
    monkeypatch.setattr(indexer, "reembed_index", _stop, raising=False)
    return _Stop


def test_operator_global_refresh_runs_drain(monkeypatch, tmp_path):
    calls = _spy_drain(monkeypatch)
    stop = _patch_refresh_frame(monkeypatch, tmp_path)
    cfg = SimpleNamespace(index_path=tmp_path / "index.db", sources=())
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: cfg)
    args = SimpleNamespace(incremental=False, reembed_only=False, rebuild_global=True)
    with pytest.raises(stop):
        retrieval._cmd_refresh(args, config_override=None, connected=True)
    assert calls == [cfg]  # drain invoked with the operator-resolved config


def test_daemon_convergence_skips_drain(monkeypatch, tmp_path):
    # config_override marks the daemon convergence pass: it must NOT mutate the
    # store out from under the daemon's live writes.
    calls = _spy_drain(monkeypatch)
    stop = _patch_refresh_frame(monkeypatch, tmp_path)
    override = SimpleNamespace(index_path=tmp_path / "idx.db", sources=())
    args = SimpleNamespace(incremental=False, reembed_only=False, rebuild_global=True)
    with pytest.raises(stop):
        retrieval._cmd_refresh(args, config_override=override, connected=True)
    assert calls == []


def test_reembed_only_skips_drain(monkeypatch, tmp_path):
    # Reembed re-vectors existing chunks and never reprojects from records, so a
    # rekey there would strand the index -> the drain must not fire.
    calls = _spy_drain(monkeypatch)
    stop = _patch_refresh_frame(monkeypatch, tmp_path)
    cfg = SimpleNamespace(index_path=tmp_path / "index.db", sources=())
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: cfg)
    args = SimpleNamespace(incremental=False, reembed_only=True, rebuild_global=False)
    with pytest.raises(stop):
        retrieval._cmd_refresh(args, config_override=None, connected=True)
    assert calls == []


def test_scoped_refresh_skips_drain(monkeypatch, tmp_path):
    # A bare (scoped) refresh re-indexes ONLY the cwd workspace and leaves the
    # memory store untouched -- it never reprojects records, so a rekey there would
    # strand the served index on the pre-rekey ids. The drain is gated to the global
    # (`--all`) refresh, which does reproject memory; a scoped refresh must NOT drain.
    calls = _spy_drain(monkeypatch)
    stop = _patch_refresh_frame(monkeypatch, tmp_path)
    cfg = SimpleNamespace(index_path=tmp_path / "index.db", sources=())
    monkeypatch.setattr(retrieval, "_load_config", lambda _a: cfg)
    monkeypatch.setattr(retrieval, "_refresh_workspace_root", lambda _a: tmp_path)
    monkeypatch.setattr(
        "daecore.workspace.identity.identify_workspace",
        lambda _root: SimpleNamespace(display_name="ws", workspace_id="ws"),
        raising=False,
    )

    class _Reg:  # a registered workspace: the scoped intake gate must pass so the
        workspaces = {"ws": 1}  # run reaches the drain gate (not an early return)

        def get(self, wid):
            return 1 if wid == "ws" else None

    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry", lambda: _Reg(), raising=False
    )
    args = SimpleNamespace(incremental=False, reembed_only=False, rebuild_global=False)
    with pytest.raises(stop):
        retrieval._cmd_refresh(args, config_override=None, connected=True)
    assert calls == []  # scoped refresh does not drain (no memory reproject follows)
