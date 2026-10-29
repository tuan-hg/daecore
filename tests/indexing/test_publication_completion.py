"""Post-flip publication completion, and recovery from a crash after the flip.

The pointer flip is not the end of publication. A candidate is complete as of
the pre-flip cutoff; edits that land after it are ordinary deltas against the
now-SERVED generation. These cover that second window: under the same
generation lease, the served generation is reconciled once more against a fresh
complete inventory and only then attested ``complete``.

Two asymmetries drive every test here:

  - Post-flip failure NEVER rolls back. The served generation is strictly
    fresher than its predecessor, and rollback heals corruption, not staleness.
    A non-quiescent or unreadable verdict therefore leaves the generation
    served, records no completion, and reports a non-success outcome.
  - An attestation is EARNED by one generation. A scoped build copies the
    served generation (``VACUUM INTO``) and inherits its publication row, so the
    attestation is bound to a generation number and a mismatch reads as no
    attestation at all.

The post-flip window is injected by wrapping ``commit_generation``, which is
exactly the instant the pointer becomes visible.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.retrieval import delta, embedders
from daecore.retrieval.build import global_build, workspace_build
from daecore.retrieval.build import publication as build_publication
from daecore.retrieval.build import reconcile as reconcile_mod
from daecore.retrieval.build.state import (
    PUBLICATION_COMPLETION_META,
    read_earned_publication_state,
    read_publication_evidence,
    read_publication_state,
)
from daecore.storage.index import connections, metadata, profiles
from daecore.storage.index import generations as gens_mod
from daecore.storage.index.pointer import generation_path, read_pointer
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)

pytestmark = pytest.mark.usefixtures(
    # Index builds reach guarded writers that refuse without an admitted operation.
    'index_and_store_write_authority',
    'isolated_daecore_home',
    'controlled_embedder_assets',
)

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def close(self):
        """Publication fixtures own no native model allocation."""


def _make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")


def _entry(wsid: str, root: Path, name: str) -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
        added_at="2026-06-13T00:00:00Z",
    )


def _sync_stanzas() -> None:
    """One declared-docs stanza per registered workspace."""
    from daecore.workspace.registry import load_registry as _load_registry
    from tests._authority_fixtures import (
        docs_source_stanza,
        sync_authority_with_registry,
    )
    sync_authority_with_registry({
        entry.workspace_id: docs_source_stanza(entry.workspace_id)
        for entry in _load_registry().workspaces
    })


def _write_doc(root: Path, name: str, body: str) -> Path:
    path = root / "docs" / name
    path.write_text(body, encoding="utf-8")
    return path


def _one_workspace(tmp_path) -> tuple:
    root = tmp_path / "repo-a"
    _make_workspace(
        root,
        doc_name="a.md",
        body="# Alpha\n\nThe alpha document with enough body content for the "
             "section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    return root, load_config(repo_root=root)


def _build(cfg, *, after_flip=None, allow_empty=False, **kwargs):
    """Build globally, optionally acting in the POST-flip window.

    ``after_flip`` runs the instant the pointer names the new generation and
    before post-flip reconciliation observes it -- the window a crash or a late
    edit occupies. ``allow_empty`` sets the operator override that authorizes a
    build to reduce a populated index to nothing.
    """
    real_commit = gens_mod.commit_generation

    def _wrapped_commit(base, built, **commit_kwargs):
        # Forward the production call shape verbatim (encryption_key included)
        # so the wrapper never masks a commit-boundary signature change.
        pointer = real_commit(base, built, **commit_kwargs)
        if after_flip is not None:
            after_flip()
        return pointer

    with mock.patch.dict(os.environ), \
            mock.patch.object(
                embedders, "make_embedder", return_value=_FakeEmbedder()
            ), \
            mock.patch.object(gens_mod, "commit_generation", _wrapped_commit):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        if allow_empty:
            os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
        else:
            os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
        return global_build.build_global_index(cfg, load_registry(), **kwargs)


def _published_content(index_path: Path) -> str:
    conn = connections.open_db(index_path)
    try:
        return "\n".join(
            conn.payloads.read([bytes.fromhex(row[0])])[0].decode('utf-8')
            for row in conn.execute(
                "SELECT content_ref FROM chunks WHERE memory_id IS NULL "
                "ORDER BY source_path"
            )
        )
    finally:
        conn.close()


def _published_sources(index_path: Path) -> set[str]:
    conn = connections.open_db(index_path)
    try:
        return {
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT source_path FROM chunks "
                "WHERE memory_id IS NULL"
            )
        }
    finally:
        conn.close()


def _served(cfg):
    pointer = read_pointer(cfg.index_path)
    assert pointer is not None
    return pointer


def _state(cfg):
    pointer = _served(cfg)
    conn = connections.open_db(pointer.path)
    try:
        return read_publication_state(conn)
    finally:
        conn.close()


def _completion_evidence(cfg) -> dict | None:
    conn = connections.open_db(cfg.index_path)
    try:
        return read_publication_evidence(conn, key=PUBLICATION_COMPLETION_META)
    finally:
        conn.close()


def _retrieval_inspection(cfg):
    """Inspect the served generation through Doctor's production owner."""
    from daecore.retrieval.assurance_provider import (
        inspect_retrieval_generation_full,
    )
    from daecore.security.key_material import resolve_master

    master = resolve_master()
    return inspect_retrieval_generation_full(cfg, master.key)


@pytest.mark.parametrize('damage', ['pending', 'missing_state', 'component'])
def test_full_inspection_counts_keyword_damage_and_finishes_other_checks(tmp_path, damage):
    _root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    conn = connections.open_db(cfg.index_path)
    try:
        if damage == 'pending':
            conn.execute('INSERT INTO lexical_pending SELECT atom_id,text_sha256,0 FROM search_atoms LIMIT 1')
        elif damage == 'missing_state':
            conn.execute('DELETE FROM lexical_state')
        else:
            for name, page, length in conn.execute("SELECT name,page,length FROM lexical_pages WHERE name LIKE '%.term'").fetchall():
                ref = conn.payloads.stage(bytes(length))
                conn.execute('UPDATE lexical_pages SET reference=? WHERE name=? AND page=?', (ref, name, page))
            conn.payloads.flush()
        # Simulate committed damage outside the owning publication hook.
        conn.execute('COMMIT')
    finally:
        conn.close()
    report = _retrieval_inspection(cfg)
    assert report.fts_faults >= 1
    assert report.chunk_count > 0 and report.report_count > 0
    assert report.config_hash_faults == 0
    assert report.functional_probe_faults >= 1
    # Incomplete keyword coverage makes the daemon refuse; corrupt pages surface only here.
    assert report.index_faults == int(damage != 'component')


@pytest.mark.parametrize('depth', ['quick', 'full'])
@pytest.mark.parametrize('fault', ['embedding-identity', 'embedder-model', 'payload-binding'])
def test_doctor_reports_a_generation_the_installed_models_cannot_serve(tmp_path, depth, fault):
    """A generation serving refuses as an index fault is the same fault to Doctor."""
    from daecore.retrieval.assurance_provider import inspect_retrieval_generation
    from daecore.security.key_material import resolve_master

    _root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    conn = connections.open_db(cfg.index_path)
    try:
        if fault == 'payload-binding':
            conn.execute('DELETE FROM shared_payloads')
        else:
            metadata.set_meta(conn, *{'embedding-identity': ('embed_compat_contract', 'another.release.v1'),
                                      'embedder-model': ('embedder_model', 'another-embedder')}[fault])
        conn.commit()
    finally:
        conn.close()
    report = _retrieval_inspection(cfg) if depth == 'full' else inspect_retrieval_generation(cfg, resolve_master().key)
    assert report.index_faults == 1
    assert (report.payload_faults == 1) is (fault == 'payload-binding')
    # A layout that still reads keeps every other full check running.
    assert (report.chunk_count is not None) is (depth == 'full' and fault != 'payload-binding')


def _interrupt_publication(cfg) -> None:
    """Rewind the served generation to the state a crash after the flip leaves.

    The pointer is installed and the generation is being served, but the
    post-flip pass never ran: the phase is still the pre-flip attestation and
    no completion time was recorded.
    """
    pointer = _served(cfg)
    conn = connections.open_db(pointer.path)
    try:
        conn.execute(
            "UPDATE build_publication SET phase = 'pre-flip-complete', "
            "completed_at = NULL WHERE singleton = 1"
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Post-flip deltas are pinned to the served generation
# ---------------------------------------------------------------------------

def test_post_flip_deltas_are_pinned_to_the_served_generation(tmp_path, monkeypatch):
    # THE aiming oracle. Workspace configs can carry their own index_path; the
    # pre-flip applier pins each delta to the candidate, and the post-flip one
    # must pin to the exact served generation the same way. Resolving through
    # the workspace config instead would update a DIFFERENT index (or none)
    # while this generation is attested complete.
    import hashlib
    from dataclasses import replace as dc_replace
    from types import SimpleNamespace

    from daecore.config import load_config

    root = tmp_path / "repo-a"
    (root / "docs").mkdir(parents=True)
    body = b"# Alpha\n\nBytes the delta engine parses.\n"
    (root / "docs" / "a.md").write_bytes(body)

    pcfg = dc_replace(
        load_config(repo_root=root),
        # A DIFFERENT logical index than the one being published.
        index_path=tmp_path / "somewhere-else" / "index.db",
        workspace_id="ws-a",
    )
    served = tmp_path / "index.db.gen-0007"
    received = []

    def _recording_delta(
        cfg,
        abs_path,
        *,
        bump_watermark=True,
        refresh_discovered_admission=False,
    ):
        received.append((
            Path(cfg.index_path),
            Path(abs_path),
            bump_watermark,
            refresh_discovered_admission,
        ))
        return {
            "action": "modified", "source_path": "docs/a.md",
            "inserted": 1, "deleted": 0, "unchanged": 0, "chunk_count": 1,
            "parse_outcome": {"input_content_hash": hashlib.sha256(body).hexdigest()},
        }

    monkeypatch.setattr(delta, "delta_update_for_file", _recording_delta)

    applier = build_publication._post_flip_delta_applier({"ws-a": pcfg}, served=served)
    item = SimpleNamespace(
        workspace_id="ws-a",
        source_name="docs",
        normalized_path="docs/a.md",
        content_sha256=hashlib.sha256(body).hexdigest(),
    )
    application = applier(item, "changed")

    assert received, "the delta engine must have been invoked"
    assert received[0][0] == served, (
        "every post-flip delta must aim at the exact served generation, not at "
        "whatever index the workspace config resolves to"
    )
    assert received[0][1] == root / "docs" / "a.md"
    assert received[0][2] is False, "publication deltas never bump the watermark"
    assert received[0][3] is False
    # The applier reports what verifiably landed: the engine's action and the
    # digest of the bytes around the parse.
    assert application.action == "modified"
    assert application.content_sha256 == item.content_sha256


def test_publication_delta_refuses_a_legacy_external_source_identity(
    tmp_path, monkeypatch,
):
    """A persisted legacy name cannot grant authority outside the workspace."""
    from types import SimpleNamespace

    repo = tmp_path / "repo"
    repo.mkdir()
    external = tmp_path / "external" / "knowledge.md"
    external.parent.mkdir()
    body = b"# External\n\nKnowledge stored outside the workspace root.\n"
    external.write_bytes(body)
    received = []

    def _recording_delta(
        cfg,
        abs_path,
        *,
        bump_watermark=True,
        refresh_discovered_admission=False,
    ):
        received.append((
            Path(abs_path),
            refresh_discovered_admission,
        ))
        return {"action": "modified"}

    monkeypatch.setattr(delta, "delta_update_for_file", _recording_delta)
    item = SimpleNamespace(
        normalized_path="@absolute:" + external.as_posix(),
    )

    pcfg = load_config(repo_root=repo)
    with pytest.raises(ValueError, match='outside the authorized workspace'):
        build_publication._apply_inventory_delta(
            pcfg, item, index_path=tmp_path / "index.db.gen-0002",
        )
    assert received == []


# ---------------------------------------------------------------------------
# The post-flip window is closed
# ---------------------------------------------------------------------------

def test_a_healthy_build_ends_at_publication_complete(tmp_path):
    # The publication steady state, and the regression guard for the doctor's
    # `generation-publication` interlock: that check FAILs a served generation
    # carrying any phase other than `complete`, so a build that stopped at the
    # flip would make every healthy home report a failed row.
    _root, cfg = _one_workspace(tmp_path)

    result = _build(cfg)

    state = _state(cfg)
    assert state is not None
    assert state.phase == "complete"
    assert state.completed_at is not None
    assert state.generation == _served(cfg).generation
    assert "publication_incomplete" not in result


def test_an_edit_after_the_flip_is_reconciled_into_the_served_generation(tmp_path):
    # THE killing oracle for the post-flip half. Claiming publication at the
    # flip ships a generation that is knowably behind disk the moment it becomes
    # visible. The edit carries an OLD mtime, so only a content-hash inventory
    # can see it.
    root, cfg = _one_workspace(tmp_path)

    def _backdated_rewrite():
        target = root / "docs" / "a.md"
        stale = os.stat(target).st_mtime - 86_400
        target.write_text(
            "# Alpha\n\nPOSTFLIPBODY: the bytes changed after the pointer flip, "
            "but the modification time was set into the past.\n",
            encoding="utf-8",
        )
        os.utime(target, (stale, stale))

    _build(cfg, after_flip=_backdated_rewrite)

    assert "POSTFLIPBODY" in _published_content(cfg.index_path), (
        "an edit landing after the flip must be reconciled into the SERVED "
        "generation before publication is claimed complete"
    )
    state = _state(cfg)
    assert state.phase == "complete"
    # The completion attestation describes what was settled post-flip, not the
    # pre-flip snapshot it superseded.
    evidence = _completion_evidence(cfg)
    assert evidence is not None
    assert evidence["applied_changed"] == 1
    assert evidence["complete"] is True


def test_a_file_created_after_the_flip_is_published(tmp_path):
    # The membership half of the same window: a loop that only re-hashes known
    # identities would carry a changed file across but never notice a new one.
    root, cfg = _one_workspace(tmp_path)

    result = _build(
        cfg,
        after_flip=lambda: _write_doc(
            root,
            "later.md",
            "# Later\n\nCreated after the pointer flip but before publication "
            "completed, so it must still reach the served generation.\n",
        ),
    )

    assert any(s.endswith("later.md") for s in _published_sources(cfg.index_path))
    assert _state(cfg).phase == "complete"
    # `add` reports these counts, so they describe what was published.
    conn = connections.open_db(cfg.index_path)
    try:
        assert result["workspace_chunks"] == profiles.get_workspace_chunk_counts(conn)
        assert result["chunk_count"] == profiles.get_chunk_count(conn)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Post-flip failure never rolls back
# ---------------------------------------------------------------------------

def test_never_settling_sources_after_the_flip_complete_with_drift(tmp_path):
    # Edits never stop a build: post-flip churn completes the publication over
    # what landed instead of leaving it incomplete, and the pointer stays.
    root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    before = _served(cfg)

    flipped = {"yes": False, "n": 0}
    real_capture = reconcile_mod.capture_current_inventory

    def _churning_capture(configs, **kwargs):
        configs = list(configs)
        if flipped["yes"]:
            flipped["n"] += 1
            _write_doc(
                root,
                f"churn-{flipped['n']}.md",
                f"# Churn {flipped['n']}\n\nA new document lands on every "
                "post-flip inventory capture, so the tree never settles.\n",
            )
        return real_capture(configs, **kwargs)

    with mock.patch.object(
        reconcile_mod, "capture_current_inventory", _churning_capture
    ):
        result = _build(
            cfg,
            after_flip=lambda: flipped.__setitem__("yes", True),
        )

    after = _served(cfg)
    assert after.generation == before.generation + 1, "the flip happened and stays"
    assert "publication_incomplete" not in result
    state = _state(cfg)
    assert state.phase == "complete" and state.completed_at is not None
    assert _published_sources(cfg.index_path)


def test_a_post_flip_capture_error_never_rolls_back_or_completes(tmp_path):
    # An unreadable tree is fail-closed BEFORE the flip, where the typed error
    # propagates and aborts. After the flip the same error must not propagate:
    # it cannot prove the served generation current, and it cannot make it
    # stale -- so it withholds the completion and touches nothing else.
    from daecore.retrieval.build.inventory import InventoryUnreadableError

    _root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    before = _served(cfg)

    flipped = {"yes": False}
    real_capture = reconcile_mod.capture_current_inventory

    def _unreadable_after_flip(configs, **kwargs):
        if flipped["yes"]:
            raise InventoryUnreadableError(
                "source file is not readable: docs/a.md"
            )
        return real_capture(list(configs), **kwargs)

    with mock.patch.object(
        reconcile_mod, "capture_current_inventory", _unreadable_after_flip
    ):
        result = _build(
            cfg,
            after_flip=lambda: flipped.__setitem__("yes", True),
        )

    after = _served(cfg)
    assert after.generation == before.generation + 1
    assert after.path.exists()
    assert result["publication_incomplete"]
    assert "not readable" in result["publication_incomplete"]
    assert _state(cfg).phase == "pre-flip-complete"


def test_a_post_flip_wipe_of_every_source_is_refused(tmp_path):
    # The post-flip half of the empty-rebuild guard. A workspace whose root is
    # still PRESENT but whose content was all deleted mid-build captures as an
    # empty inventory, which reads as "delete everything" -- and post-flip that
    # applies to the SERVED index. A vanished root is already caught by the
    # workspace-coverage refusal; this is the present-but-emptied case, which
    # nothing else sees. Refusal follows the post-flip doctrine: no rollback, no
    # raise -- the generation stays served with its completion withheld.
    root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    before = _served(cfg)

    def _delete_every_source():
        for path in (root / "docs").glob("*.md"):
            path.unlink()

    result = _build(cfg, after_flip=_delete_every_source)

    after = _served(cfg)
    assert after.generation == before.generation + 1, (
        "the flip stands: a withheld completion never unwinds the pointer"
    )
    assert _published_sources(cfg.index_path), (
        "the served generation must keep its corpus rows -- an unauthorized "
        "post-flip reconcile may not wipe a populated index"
    )
    assert result["publication_incomplete"]
    state = _state(cfg)
    assert state.phase == "pre-flip-complete"
    assert state.completed_at is None


def test_an_authorized_post_flip_wipe_proceeds(tmp_path):
    # The override is the whole difference: with it the same reconcile empties
    # the served generation and attests the publication complete. Killing
    # mutation: a guard that refuses unconditionally, which would strand every
    # legitimately-emptied workspace at a permanently incomplete publication.
    root, cfg = _one_workspace(tmp_path)
    _build(cfg)

    def _delete_every_source():
        for path in (root / "docs").glob("*.md"):
            path.unlink()

    result = _build(cfg, after_flip=_delete_every_source, allow_empty=True)

    assert "publication_incomplete" not in result
    assert _published_sources(cfg.index_path) == set()
    assert _state(cfg).phase == "complete"


def test_a_partial_post_flip_deletion_is_still_applied(tmp_path):
    # Boundary: the guard fires ONLY when a round would leave nothing. An
    # ordinary deletion that leaves other sources standing must still reconcile
    # through. Killing mutation: refusing on any deletion at all, which would
    # break the normal post-flip delete path.
    root, cfg = _one_workspace(tmp_path)
    _write_doc(
        root,
        "b.md",
        "# Bravo\n\nA second document with enough body content for the section "
        "parser to index it as a real chunk.\n",
    )
    _build(cfg)

    result = _build(cfg, after_flip=lambda: (root / "docs" / "b.md").unlink())

    assert "publication_incomplete" not in result
    sources = _published_sources(cfg.index_path)
    assert not any(s.endswith("b.md") for s in sources)
    assert any(s.endswith("a.md") for s in sources)
    assert _state(cfg).phase == "complete"


def test_an_unexpected_post_flip_failure_is_reported_not_raised(tmp_path):
    # The pointer has already moved. Raising here would hand a caller an
    # exception from a build whose generation IS being served -- and a caller
    # that reads an exception as "the build failed" may act on the generation.
    # Every post-flip failure is a withheld completion instead.
    _root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    before = _served(cfg)

    def _explode(*_args, **_kwargs):
        raise RuntimeError("the completion pass hit an unmapped failure")

    with mock.patch.object(reconcile_mod, "reconcile_after_flip", _explode):
        result = _build(cfg)

    assert read_pointer(cfg.index_path).generation == before.generation + 1
    assert result["publication_incomplete"]
    assert "the completion pass hit an unmapped failure" in result["publication_incomplete"]
    assert "RuntimeError" not in result["publication_incomplete"]
    assert _state(cfg).phase == "pre-flip-complete"


# ---------------------------------------------------------------------------
# Memory obligations are observed, never consumed
# ---------------------------------------------------------------------------

def test_completion_records_the_memory_watermark_without_consuming_obligations(
    tmp_path,
):
    # The corpus publication path may READ the store's projection watermark as
    # evidence; acknowledging or clearing a canonical projection obligation
    # belongs to the projection worker alone. Measured across the POST-FLIP
    # window only, so the build's own memory projection cannot mask a consuming
    # reconcile.
    _root, cfg = _one_workspace(tmp_path)
    snapshot = {
        "semantic_sha256": "c" * 64,
        "schema_version": "9",
        "record_count": 5,
        "projection_outbox_count": 3,
        "projection_outbox_max_seq": 77,
    }
    from daecore.memory.store import MemoryStore

    store = MemoryStore(cfg)
    store.remember("A durable memory makes the watermark subject real.")
    store.close()

    with mock.patch.object(
        MemoryStore, "read_identity_snapshot", return_value=dict(snapshot)
    ):
        _build(cfg)

    evidence = _completion_evidence(cfg)
    assert evidence is not None
    assert evidence["memory"]["projection_outbox_count"] == 3
    assert evidence["memory"]["projection_outbox_max_seq"] == 77
    assert evidence["memory"]["record_count"] == 5


def test_a_corpus_only_build_does_not_create_an_empty_memory_store(tmp_path):
    from daecore.paths import store_on_disk
    from daecore.reconcile import plan_current

    _root, cfg = _one_workspace(tmp_path)

    _build(cfg)

    assert store_on_disk() is False
    # A fresh build owes no migration, and planning one never provisions an
    # empty memory authority.
    assert plan_current(cfg) == ()
    assert store_on_disk() is False
    evidence = _completion_evidence(cfg)
    assert evidence is not None
    assert evidence["memory"]["unavailable"]


def test_completion_leaves_real_outbox_obligations_untouched(tmp_path):
    # The mocked watermark above proves the snapshot is READ; only a real store
    # can prove nothing was drained. A completion pass that acknowledged what it
    # observed would destroy work the projection worker still owes.
    from daecore.memory.store import MemoryStore

    _root, cfg = _one_workspace(tmp_path)
    store = MemoryStore(cfg)
    store.remember(
        "Durable note: the projection outbox is the worker's ledger, never the "
        "corpus reconcile's to drain.",
    )
    observed: dict[str, object] = {}

    def _snapshot_outbox() -> int:
        return int(
            MemoryStore(cfg).read_identity_snapshot()["projection_outbox_count"]
        )

    _build(cfg, after_flip=lambda: observed.update(before=_snapshot_outbox()))

    assert "before" in observed, "the post-flip window must have been entered"
    assert observed["before"] > 0, (
        "the oracle is only meaningful with a pending obligation to consume; "
        f"observed {observed['before']}"
    )
    assert _snapshot_outbox() == observed["before"], (
        "post-flip completion must never consume a canonical projection "
        "obligation"
    )


# ---------------------------------------------------------------------------
# Crash after the flip is completed, not rebuilt
# ---------------------------------------------------------------------------

def test_a_crash_after_the_flip_is_completed_without_rebuilding(tmp_path):
    # The recovery contract: the served generation is already fresher than its
    # predecessor, so the next refresh FINISHES it (hash reconciliation +
    # receipt) instead of paying for a whole new build.
    root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    served = _served(cfg)
    _interrupt_publication(cfg)
    # The edit the interrupted process never got to reconcile.
    _write_doc(
        root,
        "orphaned.md",
        "# Orphaned\n\nWritten while the publication was interrupted, so only "
        "a completing reconcile can bring it into the served generation.\n",
    )

    with mock.patch.object(embedders, "make_embedder", return_value=_FakeEmbedder()):
        outcome = build_publication.complete_interrupted_publication(cfg, load_registry())

    assert outcome is not None
    assert outcome.complete is True
    assert outcome.applied_created == 1
    after = _served(cfg)
    assert after.generation == served.generation, (
        "recovery completes the SERVED generation; it must not rebuild"
    )
    assert not generation_path(cfg.index_path, served.generation + 1).exists()
    assert any(s.endswith("orphaned.md") for s in _published_sources(cfg.index_path))
    state = _state(cfg)
    assert state.phase == "complete"
    assert state.completed_at is not None


def test_recovery_is_declined_when_the_served_generation_completed(tmp_path):
    # A healthy home must never pay the recovery path: `None` is the signal the
    # caller uses to run the ordinary build it was asked for.
    _root, cfg = _one_workspace(tmp_path)
    _build(cfg)

    assert build_publication.complete_interrupted_publication(cfg, load_registry()) is None


def test_recovery_is_declined_before_anything_is_published(tmp_path):
    # A first build has no pointer at all; a probe that treated "cannot read a
    # publication" as "interrupted" would divert every fresh install away from
    # the build it needs.
    _root, cfg = _one_workspace(tmp_path)

    assert build_publication.complete_interrupted_publication(cfg, load_registry()) is None


def test_recovery_refuses_rather_than_deleting_an_unresolvable_workspaces_files(
    tmp_path,
):
    # A workspace whose root vanished resolves to nothing, and a fresh inventory
    # that cannot see its files would read every one of them as DELETED --
    # reconciliation would then strip that workspace out of the served
    # generation. Refusing is the only safe verdict.
    _root, cfg = _one_workspace(tmp_path)
    second = tmp_path / "repo-b"
    _make_workspace(
        second,
        doc_name="b.md",
        body="# Bravo\n\nA second workspace whose root is about to disappear "
             "while a publication is interrupted.\n",
    )
    register_workspace(_entry("ws-b", second, "repo-b"))
    _sync_stanzas()
    _build(cfg)
    before = _published_sources(cfg.index_path)
    assert any(s.endswith("b.md") for s in before)
    _interrupt_publication(cfg)

    import shutil

    shutil.rmtree(second)

    with mock.patch.object(embedders, "make_embedder", return_value=_FakeEmbedder()):
        outcome = build_publication.complete_interrupted_publication(cfg, load_registry())

    assert outcome is not None
    assert outcome.complete is False
    assert "ws-b" in (outcome.reason or "")
    assert outcome.requires_rebuild
    assert any(s.endswith("b.md") for s in _published_sources(cfg.index_path)), (
        "an unresolvable workspace must never be reconciled away"
    )
    assert _state(cfg).phase == "pre-flip-complete"


def test_recovery_refuses_to_empty_a_served_generation_and_honors_the_override(
    tmp_path,
):
    # Recovery runs the SAME post-flip loop, so it inherits the same refusal:
    # a root still present but emptied would strip the generation recovery is
    # supposed to be COMPLETING. The sibling test above covers a VANISHED root
    # (a workspace-coverage refusal); this is the present-but-emptied case,
    # which resolves fine and reaches the reconcile loop. The override means the
    # same thing here as on a build. Killing mutation: never threading the
    # authorization into the recovery call, so the override silently does
    # nothing on this path while it works on the build path.
    root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    _interrupt_publication(cfg)
    for path in (root / "docs").glob("*.md"):
        path.unlink()

    with mock.patch.dict(os.environ), \
            mock.patch.object(
                embedders, "make_embedder", return_value=_FakeEmbedder()
            ):
        os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
        refused = build_publication.complete_interrupted_publication(cfg, load_registry())

    assert refused is not None
    assert refused.complete is False
    assert refused.reason
    assert _published_sources(cfg.index_path), (
        "an unauthorized recovery must not reconcile the served generation away"
    )
    assert _state(cfg).phase == "pre-flip-complete"

    with mock.patch.dict(os.environ), \
            mock.patch.object(
                embedders, "make_embedder", return_value=_FakeEmbedder()
            ):
        os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
        authorized = build_publication.complete_interrupted_publication(cfg, load_registry())

    assert authorized is not None
    assert authorized.complete is True
    assert _published_sources(cfg.index_path) == set()
    assert _state(cfg).phase == "complete"


# ---------------------------------------------------------------------------
# An attestation is earned by one generation
# ---------------------------------------------------------------------------

def test_a_scoped_builds_generation_carries_no_earned_attestation(tmp_path):
    # A scoped build copies the served generation with VACUUM INTO, so it
    # INHERITS that generation's publication row verbatim. Read without the
    # binding, the copy claims an attestation it never earned -- and a copy made
    # from an interrupted predecessor would claim a crash the new generation
    # never had. Neither may be believed.
    root, cfg = _one_workspace(tmp_path)
    second = tmp_path / "repo-b"
    _make_workspace(
        second,
        doc_name="b.md",
        body="# Bravo\n\nA second workspace so the scoped path is not simply "
             "promoted to a full global rebuild.\n",
    )
    register_workspace(_entry("ws-b", second, "repo-b"))
    _sync_stanzas()
    _build(cfg)
    published = _served(cfg)
    assert _state(cfg).phase == "complete"

    _write_doc(root, "extra.md", "# Extra\n\nAdded before the scoped update.\n")
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        workspace_build.build_workspace_index(cfg, load_registry(), "ws-a")

    scoped = _served(cfg)
    assert scoped.generation == published.generation + 1
    conn = connections.open_db(scoped.path)
    try:
        inherited = read_publication_state(conn)
        earned = read_earned_publication_state(conn, generation=scoped.generation)
    finally:
        conn.close()
    # The row rode along, still bound to the generation that earned it.
    assert inherited is not None
    assert inherited.generation == published.generation
    # ...and is therefore no attestation of THIS generation.
    assert earned is None, (
        "an inherited publication row must never read as an attestation the "
        "new generation earned"
    )
    # Not falsely crashed either: recovery declines rather than trying to
    # complete a generation that never began a publication of its own...
    assert build_publication.complete_interrupted_publication(cfg, load_registry()) is None
    # Doctor's publication arm must also stay quiet. The stale caller config in
    # this fixture means unrelated config-revision evidence is not asserted.
    assert _retrieval_inspection(cfg).publication_faults == 0


def test_an_interrupted_predecessor_is_not_reported_as_this_generations_crash(
    tmp_path,
):
    # The other half of the inherited-row hazard: copying an INTERRUPTED
    # generation carries `pre-flip-complete` into the copy. Bound to the
    # predecessor, it cannot make the new generation look crashed to a reader
    # that asks whether THIS generation earned its state.
    root, cfg = _one_workspace(tmp_path)
    second = tmp_path / "repo-b"
    _make_workspace(
        second,
        doc_name="b.md",
        body="# Bravo\n\nA second workspace so the scoped path stays scoped.\n",
    )
    register_workspace(_entry("ws-b", second, "repo-b"))
    _sync_stanzas()
    _build(cfg)
    _interrupt_publication(cfg)
    interrupted = _served(cfg)

    _write_doc(root, "extra.md", "# Extra\n\nAdded before the scoped update.\n")
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        workspace_build.build_workspace_index(cfg, load_registry(), "ws-a")

    scoped = _served(cfg)
    assert scoped.generation == interrupted.generation + 1
    conn = connections.open_db(scoped.path)
    try:
        earned = read_earned_publication_state(conn, generation=scoped.generation)
    finally:
        conn.close()
    assert earned is None
    inspection = _retrieval_inspection(cfg)
    assert inspection.publication_faults == 0, inspection


def test_a_foreign_shaped_publication_row_reads_as_no_attestation(tmp_path):
    # A row written by a different shape of this table (a copy from another
    # installation, an older build) is untrusted state, not an attestation.
    # Discarding it is what keeps `record_publication_phase` writable against
    # any generation it is handed.
    from daecore.retrieval.build.state import record_publication_phase

    path = tmp_path / "index.db.gen-0003"
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE build_publication ("
            "singleton INTEGER PRIMARY KEY CHECK (singleton = 1), phase TEXT)"
        )
        conn.execute("INSERT INTO build_publication VALUES (1, 'complete')")
        conn.commit()

        record_publication_phase(conn, phase="pre-flip-complete", generation=3)
        conn.commit()
        state = read_publication_state(conn)
    finally:
        conn.close()

    assert state is not None
    assert state.phase == "pre-flip-complete"
    assert state.generation == 3


# ---------------------------------------------------------------------------
# Doctor interlock
# ---------------------------------------------------------------------------

def test_doctor_tracks_a_real_build_through_publication_interruption(
    tmp_path,
):
    # Doctor owns publication completeness. A served generation carrying
    # any phase other than `complete` must contribute a consistency fault, and
    # the fault must clear once recovery completes the same generation.
    _root, cfg = _one_workspace(tmp_path)
    _build(cfg)

    def _inspection():
        return _retrieval_inspection(cfg)

    healthy = _inspection()
    assert healthy.publication_faults == 0, healthy
    assert healthy.consistency_faults == 0, healthy

    _interrupt_publication(cfg)
    interrupted = _inspection()
    assert interrupted.publication_faults > 0, interrupted
    assert interrupted.consistency_faults > 0, interrupted

    with mock.patch.object(embedders, "make_embedder", return_value=_FakeEmbedder()):
        assert build_publication.complete_interrupted_publication(
            cfg, load_registry()
        ).complete is True

    recovered = _inspection()
    assert recovered.publication_faults == 0, recovered
    assert recovered.consistency_faults == 0, recovered


def test_publication_evidence_and_completion_evidence_are_separate_records(
    tmp_path,
):
    # Pre-flip reconciliation and post-flip completion are two different passes
    # over two different windows; folding one onto the other would erase what
    # the candidate settled before it was ever visible.
    root, cfg = _one_workspace(tmp_path)

    _build(
        cfg,
        after_flip=lambda: _write_doc(
            root,
            "post.md",
            "# Post\n\nOnly the completion pass can have seen this file.\n",
        ),
    )

    conn = connections.open_db(cfg.index_path)
    try:
        pre = read_publication_evidence(conn)
        post = read_publication_evidence(conn, key=PUBLICATION_COMPLETION_META)
        raw = metadata.get_meta(conn, PUBLICATION_COMPLETION_META)
    finally:
        conn.close()
    assert pre is not None and post is not None
    assert pre["applied_created"] == 0
    assert post["applied_created"] == 1
    assert json.loads(raw)["complete"] is True
