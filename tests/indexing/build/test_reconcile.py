"""Pre-flip source reconciliation: the hash-authoritative convergence loop.

``reconcile_before_flip`` is the last correctness gate before an index
generation becomes visible. Its contract:

  - a COMPLETE normalized inventory, re-hashed from disk, is the authority --
    file-system hints only mark where to look and prove the watcher was live,
    and can never suppress or shortcut a capture;
  - publication is claimed only after TWO CONSECUTIVE inventories agree (round
    one agrees against the state the build sealed);
  - sources still changing after the last round publish the inventory that
    verifiably landed, with drift, because edits never stop a build;
  - a fail-closed capture error or a structural delta failure aborts BEFORE the
    pointer flip while leaving the candidate resumable.

These exercise the loop against real sealed candidate databases and a real
on-disk tree; the single-file delta machinery is injected so the loop's own
semantics are what is under test (the real wiring is covered end-to-end in
tests/indexing/test_reconcile_publication.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.retrieval.build.contract import (
    ArtifactDigest,
    BuildSemanticContract,
    SourceRevision,
    SourceSnapshotItem,
)
from daecore.retrieval.build.inventory import (
    InventoryUnreadableError,
    capture_current_inventory,
)
from daecore.retrieval.build.reconcile import (
    DeltaApplication,
    DeltaApplicationFailedError,
    _run_reconcile_rounds,
    reconcile_after_flip,
    reconcile_before_flip,
)
from daecore.retrieval.build.state import (
    complete_stage,
    initialize_build_state,
    read_earned_publication_state,
    read_publication_inventory_json,
    read_publication_state,
    read_source_revision,
)
from daecore.storage.index import chunk_projection, connections
from tests._helpers.build_contract import make_build_semantic_contract


def _source(name, *, path=None, glob=None, recursive=True, exclude_globs=()):
    return SimpleNamespace(
        name=name,
        path=path,
        path_glob=None,
        glob=glob,
        recursive=recursive,
        exclude_globs=tuple(exclude_globs),
        parser="markdown",
    )


def _config(workspace_id, repo_root):
    return SimpleNamespace(
        workspace_id=workspace_id,
        repo_root=Path(repo_root),
        sources=(_source("docs", path="docs", glob="*.md"),),
        discovery_content_snapshot_store=None,
    )


def _contract() -> BuildSemanticContract:
    return make_build_semantic_contract(
        embedder_artifacts=(ArtifactDigest("model.onnx", "2" * 64),),
        tokenizer_artifacts=(ArtifactDigest("tokenizer.json", "3" * 64),),
    )


class _NullSession:
    """Stand-in for the watchdog-absent capture session."""

    alive = False

    def __init__(self) -> None:
        self.drains = 0

    def drain_count(self) -> int:
        self.drains += 1
        return 0

    def close(self) -> None:
        pass


class _HintingSession:
    """Live session that yields hints on its first drain only."""

    def __init__(self, hints, *, alive=True):
        self._hints = list(hints)
        self.alive = alive
        self.drains = 0

    def drain_count(self) -> int:
        self.drains += 1
        drained = self._hints
        self._hints = []
        return len(drained)

    def close(self) -> None:
        pass


def _write(root: Path, name: str, body: str) -> Path:
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    path = docs / name
    path.write_text(body, encoding="utf-8")
    return path


def _seal(path: Path, *cfgs) -> sqlite3.Connection:
    """Open a candidate whose sealed source revision matches the disk exactly."""
    conn = connections.open_db(path)
    chunk_projection.init_schema(conn, embed_dim=3)
    revision = SourceRevision.from_items(
        capture_current_inventory(list(cfgs)).as_source_revision_items()
    )
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=revision,
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    for stage in ("rows", "embed"):
        complete_stage(
            conn,
            stage=stage,
            item_ids=[],
            completed_at="2026-07-18T12:01:00Z",
            ordered_unique=True,
        )
    conn.commit()
    return conn


_ACTION_FOR_KIND = {"deleted": "deleted", "created": "created", "changed": "modified"}


class _Recorder:
    """Injected single-file delta machinery; records what the loop asked for.

    Reports an honest, cleanly-applied outcome: the engine action that matches
    the change kind, and (for present files) exactly the content digest the
    capture recorded — the shape a delta that read the same bytes reports.
    """

    def __init__(self, on_apply=None):
        self.calls: list[tuple[str, str]] = []
        self._on_apply = on_apply

    def __call__(self, item, change_kind: str) -> DeltaApplication:
        self.calls.append((change_kind, item.normalized_path))
        if self._on_apply is not None:
            self._on_apply(item, change_kind)
        return DeltaApplication(
            action=_ACTION_FOR_KIND[change_kind],
            content_sha256=(
                None if change_kind == "deleted" else item.content_sha256
            ),
        )

    @property
    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.calls]


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "repo"
    _write(root, "a.md", "# Alpha\n\nOriginal alpha body.\n")
    _write(root, "b.md", "# Bravo\n\nOriginal bravo body.\n")
    return root


# ---------------------------------------------------------------------------
# Quiescence
# ---------------------------------------------------------------------------

def test_shared_round_loop_owns_capture_apply_and_settle_order(tmp_path, repo):
    """Both publication sides use one capture/apply/convergence engine."""
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    previous = capture_current_inventory([cfg])
    events: list[str] = []
    try:
        _write(repo, "new.md", "# New\n\nCreated after the baseline.\n")
        outcome = _run_reconcile_rounds(
            conn,
            [cfg],
            previous=previous,
            session=_HintingSession(
                [("created", "ws-a", str(repo / "docs" / "new.md"))]
            ),
            apply_delta=_Recorder(),
            max_rounds=3,
            settle_seconds=0.0,
            allow_empty=False,
            refuse_empty_reduction=False,
            on_first_mutation=lambda: events.append("mutation"),
            on_quiescent=lambda inventory, mutated: events.append("quiet"),
            after_apply=lambda: events.append("applied"),
        )

        assert outcome.status == "quiescent"
        assert outcome.rounds == 2
        assert outcome.applied_created == 1
        assert outcome.hints_observed == 1
        assert events == ["mutation", "applied", "quiet"]
    finally:
        conn.close()

def test_unchanged_tree_is_quiescent_in_one_round_and_seals_the_phase(
    tmp_path, repo,
):
    # Fault model: a loop that always re-captures/re-applies (or never reaches
    # a verdict) on a stable tree would burn rounds and apply spurious deltas.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    apply_delta = _Recorder()
    try:
        outcome = reconcile_before_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=apply_delta,
            now=lambda: 500.0,
        )

        assert outcome.quiescent is True
        assert outcome.rounds == 1
        assert apply_delta.calls == []
        assert (
            outcome.applied_created,
            outcome.applied_changed,
            outcome.applied_deleted,
        ) == (0, 0, 0)
        # The attested digest is the inventory that was actually observed.
        assert outcome.inventory_sha256 == capture_current_inventory([cfg]).sha256

        state = read_publication_state(conn)
        assert state is not None
        assert state.phase == "pre-flip-complete"
        assert state.inventory_sha256 == outcome.inventory_sha256
        assert state.captured_at == 500.0
        # The attestation is bound to the generation it will be installed at, and
        # carries the settled ITEMS: a database copied out of this one describes
        # a different generation, and a digest alone cannot be diffed against.
        assert state.generation == 1
        assert read_earned_publication_state(conn, generation=1) == state
        assert read_earned_publication_state(conn, generation=2) is None
        payload = read_publication_inventory_json(conn)
        assert payload is not None
        assert (
            json.loads(payload)
            == [asdict(item) for item in capture_current_inventory([cfg]).items]
        )
    finally:
        conn.close()


def test_quiescent_reconcile_leaves_the_sealed_revision_matching_the_inventory(
    tmp_path, repo,
):
    # `pre-flip-complete` attests exactly this: what the manifest seals is what
    # is on disk. A reseal that skipped the manifest would break the attestation.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    try:
        _write(repo, "c.md", "# Charlie\n\nArrived after the build sealed.\n")
        reconcile_before_flip(
            conn, [cfg], generation=1, session=_NullSession(), apply_delta=_Recorder(),
        )

        sealed = read_source_revision(conn)
        expected = SourceRevision.from_items(
            capture_current_inventory([cfg]).as_source_revision_items()
        )
        assert sealed.sha256 == expected.sha256
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# The authority: content hashes, not timestamps
# ---------------------------------------------------------------------------

def test_a_backdated_edit_is_caught_because_content_hashes_are_the_authority(
    tmp_path, repo,
):
    # THE killing oracle. An edit stamped with an OLD mtime is invisible to any
    # mtime sweep but changes the bytes. Swapping the content-hash comparison
    # for an mtime comparison must fail this test.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    apply_delta = _Recorder()
    try:
        target = repo / "docs" / "a.md"
        stale = os.stat(target).st_mtime - 86_400
        target.write_text("# Alpha\n\nRewritten body, backdated.\n", encoding="utf-8")
        os.utime(target, (stale, stale))
        assert os.stat(target).st_mtime == pytest.approx(stale, abs=1)

        outcome = reconcile_before_flip(
            conn, [cfg], generation=1, session=_NullSession(), apply_delta=apply_delta,
        )

        assert outcome.quiescent is True
        assert outcome.applied_changed == 1
        assert apply_delta.kinds == ["changed"]
        assert apply_delta.calls[0][1].endswith("a.md")
    finally:
        conn.close()


def test_creations_and_deletions_are_applied_with_their_change_kind(
    tmp_path, repo,
):
    # Fault model: a loop that only handled modifications would silently publish
    # a candidate missing a new file and still carrying a removed one.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    apply_delta = _Recorder()
    try:
        _write(repo, "new.md", "# New\n\nCreated after the seal.\n")
        (repo / "docs" / "b.md").unlink()

        outcome = reconcile_before_flip(
            conn, [cfg], generation=1, session=_NullSession(), apply_delta=apply_delta,
        )

        assert outcome.quiescent is True
        assert outcome.applied_created == 1
        assert outcome.applied_deleted == 1
        by_kind = {kind: path for kind, path in apply_delta.calls}
        assert by_kind["created"].endswith("new.md")
        assert by_kind["deleted"].endswith("b.md")
    finally:
        conn.close()


def test_one_change_then_quiet_converges_in_two_rounds(tmp_path, repo):
    # A settled change costs exactly one extra round: round one applies it,
    # round two confirms agreement. A loop that published on the first capture
    # would report one round and never confirm.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    apply_delta = _Recorder()
    try:
        _write(repo, "first.md", "# First\n\nLanded before round one.\n")

        outcome = reconcile_before_flip(
            conn, [cfg], generation=1, session=_NullSession(), apply_delta=apply_delta,
        )

        assert outcome.quiescent is True
        assert outcome.rounds == 2
        assert outcome.applied_created == 1
    finally:
        conn.close()


def test_a_change_landing_during_apply_is_never_published_unconfirmed(
    tmp_path, repo,
):
    # THE reason one agreeing capture is not enough. A file lands WHILE round
    # one's applies are running -- after that round's capture already read the
    # tree. Publishing on a single capture would ship the candidate without it;
    # the loop must notice it in the next round and re-confirm after applying.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    late = {"written": False}

    def _mutate_during_first_apply(item, change_kind):  # noqa: ARG001
        if not late["written"]:
            late["written"] = True
            _write(repo, "late.md", "# Late\n\nLanded during the first apply.\n")

    apply_delta = _Recorder(on_apply=_mutate_during_first_apply)
    try:
        _write(repo, "first.md", "# First\n\nLanded before round one.\n")

        outcome = reconcile_before_flip(
            conn, [cfg], generation=1, session=_NullSession(), apply_delta=apply_delta,
        )

        assert outcome.quiescent is True
        # Round 1 applied `first`, round 2 discovered + applied `late`, round 3
        # confirmed. Every applied round must be followed by an agreeing one.
        assert outcome.rounds == 3
        assert outcome.applied_created == 2
        applied = {path for _, path in apply_delta.calls}
        assert any(p.endswith("first.md") for p in applied)
        assert any(p.endswith("late.md") for p in applied), (
            "a change landing after its round's capture must still be applied"
        )
        assert outcome.inventory_sha256 == capture_current_inventory([cfg]).sha256
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Sources that never settle publish what landed, with drift
# ---------------------------------------------------------------------------

def _attested_paths(conn) -> set[str]:
    return {entry["normalized_path"] for entry in json.loads(read_publication_inventory_json(conn))}


def test_never_settling_sources_publish_what_landed_with_drift(tmp_path, repo):
    # Edits never stop a build: after the last round the candidate seals the
    # last inventory that verifiably landed and names the drift, instead of
    # refusing. The file still arriving belongs to the next sync.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    churn = {"n": 0}

    def _keep_changing(item, change_kind):  # noqa: ARG001
        churn["n"] += 1
        _write(repo, f"churn-{churn['n']}.md", f"# Churn {churn['n']}\n\nMore.\n")

    try:
        _write(repo, "seed.md", "# Seed\n\nStarts the churn.\n")

        outcome = reconcile_before_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=_Recorder(on_apply=_keep_changing),
            max_rounds=3,
        )

        assert outcome.quiescent is False and "across 3 catch-up rounds" in outcome.drift
        assert read_publication_state(conn).phase == "pre-flip-complete"
        attested = _attested_paths(conn)
        assert {"docs/seed.md", "docs/churn-2.md"} <= attested and "docs/churn-3.md" not in attested
        assert outcome.inventory_sha256 != capture_current_inventory([cfg]).sha256
    finally:
        conn.close()


def test_a_drifted_candidate_is_sealed_consistently(tmp_path, repo):
    # The seal after drift must leave the manifest and the stage seals agreeing
    # with the corpus the applies produced, or finalization refuses the candidate.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    churn = {"n": 0}

    def _keep_changing(item, change_kind):  # noqa: ARG001
        churn["n"] += 1
        _write(repo, f"churn-{churn['n']}.md", f"# Churn {churn['n']}\n\nMore.\n")

    try:
        _write(repo, "seed.md", "# Seed\n\nStarts the churn.\n")
        outcome = reconcile_before_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=_Recorder(on_apply=_keep_changing),
            max_rounds=2,
        )

        assert outcome.quiescent is False
        # read_source_revision re-derives and re-verifies against the manifest.
        assert read_source_revision(conn).sha256 == SourceRevision.from_items(
            SourceSnapshotItem(**entry) for entry in json.loads(read_publication_inventory_json(conn))
        ).sha256
        from daecore.retrieval.build.state import read_completed_stages

        assert {stage.stage for stage in read_completed_stages(conn)} >= {"rows", "facets"}, (
            "the seal recomputes the stages from the corpus the applies produced"
        )
    finally:
        conn.close()


def test_an_unreadable_source_root_aborts_before_the_flip(tmp_path, repo):
    # Fail-closed: a capture that cannot see the whole tree must never be
    # allowed to look like "nothing changed".
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    try:
        (repo / "docs" / "a.md").write_text("changed\n", encoding="utf-8")

        def _explode(_configs, *, allow_missing_roots=False, previous=None):
            raise InventoryUnreadableError("source file is not readable: a.md")

        import daecore.retrieval.build.reconcile as reconcile_mod

        original = reconcile_mod.capture_current_inventory
        reconcile_mod.capture_current_inventory = _explode
        try:
            with pytest.raises(InventoryUnreadableError, match="a.md"):
                reconcile_before_flip(
                    conn,
                    [cfg],
                    generation=1,
                    session=_NullSession(),
                    apply_delta=_Recorder(),
                )
        finally:
            reconcile_mod.capture_current_inventory = original

        assert read_publication_state(conn) is None
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# A vanished root is fail-closed, not an authorized deletion
# ---------------------------------------------------------------------------

def test_a_root_that_vanishes_mid_reconcile_fails_closed_before_the_flip(
    tmp_path, repo,
):
    # THE partial-loss oracle at the loop level. A root that disappears after
    # the seal used to capture as empty, read as "everything was deleted", and
    # attest a pre-flip-complete candidate stripped of the workspace. The
    # capture now refuses, the abort happens BEFORE the flip, and no phase is
    # recorded.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    try:
        shutil.rmtree(repo)

        with pytest.raises(InventoryUnreadableError, match="repo"):
            reconcile_before_flip(
                conn,
                [cfg],
                generation=1,
                session=_NullSession(),
                apply_delta=_Recorder(),
            )

        assert read_publication_state(conn) is None
    finally:
        conn.close()


def test_the_override_lets_a_pre_flip_reconcile_reduce_past_a_vanished_root(
    tmp_path, repo,
):
    # The authorized twin, and the threading proof for the pre-flip path: the
    # same explicit destructive override that authorizes an empty publish
    # authorizes reducing past a vanished root — its files apply as deletions
    # and the survivor workspace is untouched.
    cfg_a = _config("ws-a", repo)
    other = tmp_path / "repo-b"
    _write(other, "b.md", "# Bravo\n\nSecond workspace body.\n")
    cfg_b = _config("ws-b", other)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg_a, cfg_b)
    apply_delta = _Recorder()
    try:
        shutil.rmtree(other)

        outcome = reconcile_before_flip(
            conn,
            [cfg_a, cfg_b],
            generation=1,
            session=_NullSession(),
            apply_delta=apply_delta,
            allow_empty=True,
        )

        assert outcome.quiescent is True
        assert outcome.applied_deleted == 1
        assert apply_delta.kinds == ["deleted"]
        assert apply_delta.calls[0][1].endswith("b.md")
    finally:
        conn.close()


def test_a_root_that_vanishes_after_the_flip_withholds_completion(
    tmp_path, repo,
):
    # Post-flip the same loss must follow the post-flip doctrine: withhold the
    # completion with the capture failure as the reason, keep serving, change
    # nothing.
    cfg = _config("ws-a", repo)
    conn = _post_flip_ready(tmp_path, cfg)
    try:
        shutil.rmtree(repo)

        outcome = reconcile_after_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=_Recorder(),
        )

        assert outcome.complete is False
        assert "could not be captured" in (outcome.reason or "")
        assert read_publication_state(conn).phase == "pre-flip-complete"
    finally:
        conn.close()


def test_the_override_lets_a_post_flip_reconcile_complete_past_a_vanished_root(
    tmp_path, repo,
):
    # With the authorization threaded through, the served generation reconciles
    # down to the surviving content and completes.
    cfg = _config("ws-a", repo)
    conn = _post_flip_ready(tmp_path, cfg)
    apply_delta = _Recorder()
    try:
        shutil.rmtree(repo)

        outcome = reconcile_after_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=apply_delta,
            allow_empty=True,
        )

        assert outcome.complete is True
        assert outcome.applied_deleted == 2, "both sealed files apply as deletions"
        assert read_publication_state(conn).phase == "complete"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Hints are evidence, never a gate
# ---------------------------------------------------------------------------

def test_hints_are_recorded_but_never_suppress_the_complete_capture(
    tmp_path, repo,
):
    # THE hint mutation oracle. The session reports a hint for one file while a
    # DIFFERENT file changed silently. Using hints to decide what to re-read
    # (or to skip capture when no hint names a file) drops the silent change.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    apply_delta = _Recorder()
    session = _HintingSession([("modified", "ws-a", "docs/b.md")])
    try:
        (repo / "docs" / "a.md").write_text(
            "# Alpha\n\nSilently rewritten, with no hint naming it.\n",
            encoding="utf-8",
        )

        outcome = reconcile_before_flip(
            conn, [cfg], generation=1, session=session, apply_delta=apply_delta,
        )

        assert outcome.quiescent is True
        assert apply_delta.kinds == ["changed"]
        assert apply_delta.calls[0][1].endswith("a.md"), (
            "the complete capture -- not the hint log -- decides what is applied"
        )
        # Counts and watcher health remain diagnostic evidence.
        assert outcome.hints_observed == 1
        assert outcome.hint_coverage is True
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='build_event_hints'").fetchone() is None
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# A delta's verdict gates the baseline: unapplied items never attest
# ---------------------------------------------------------------------------

def _post_flip_ready(tmp_path, cfg):
    """A candidate sealed and pre-flip settled: the post-flip loop's baseline."""
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    reconcile_before_flip(
        conn, [cfg], generation=1, session=_NullSession(), apply_delta=_Recorder(),
    )
    return conn


def test_a_no_index_delta_withholds_completion_instead_of_attesting(
    tmp_path, repo,
):
    # THE structural-failure oracle for the post-flip window. A delta that
    # answers `no_index` updated NOTHING — the workspace config resolved to a
    # different (or absent) index — yet a loop that ignores the verdict
    # advances its baseline and attests the served generation complete without
    # the change. Retrying cannot help, so the failure is immediate and the
    # completion is withheld (no rollback, no raise).
    cfg = _config("ws-a", repo)
    conn = _post_flip_ready(tmp_path, cfg)
    try:
        _write(repo, "late.md", "# Late\n\nLanded after the flip.\n")

        outcome = reconcile_after_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=lambda _item, _kind: DeltaApplication(action="no_index"),
        )

        assert outcome.complete is False
        assert "no_index" in (outcome.reason or "")
        state = read_publication_state(conn)
        assert state is not None
        assert state.phase == "pre-flip-complete", (
            "a generation whose deltas never landed must not be attested complete"
        )
    finally:
        conn.close()


def test_post_flip_delta_and_settled_boundaries_are_instrumented(
    tmp_path, repo, monkeypatch,
):
    """The recovery drills can stop after replay and before completion."""
    from daecore.testing import crashpoints

    cfg = _config("ws-a", repo)
    conn = _post_flip_ready(tmp_path, cfg)
    observed = []
    monkeypatch.setattr(crashpoints, "crashpoint", observed.append)
    try:
        _write(repo, "late.md", "# Late\n\nLanded after the flip.\n")

        outcome = reconcile_after_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=lambda item, _kind: DeltaApplication(
                action="created",
                content_sha256=item.content_sha256,
            ),
        )

        assert outcome.complete is True
        assert "post-flip-replay-applied" in observed
        assert "post-flip-reconcile-settled" in observed
    finally:
        conn.close()


def test_a_callback_result_that_is_not_a_delta_application_withholds_completion(
    tmp_path, repo,
):
    # An applier that returns nothing (the legacy shape) proves nothing about
    # what landed; treating it as applied re-opens the attest-without-applying
    # hole under any future wiring drift.
    cfg = _config("ws-a", repo)
    conn = _post_flip_ready(tmp_path, cfg)
    try:
        _write(repo, "late.md", "# Late\n\nLanded after the flip.\n")

        outcome = reconcile_after_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=lambda _item, _kind: None,
        )

        assert outcome.complete is False
        assert "DeltaApplication" in (outcome.reason or "")
        assert read_publication_state(conn).phase == "pre-flip-complete"
    finally:
        conn.close()


def test_a_pre_flip_structural_delta_failure_aborts_without_attesting(
    tmp_path, repo,
):
    # The pre-flip twin: before the pointer moves the correct response is the
    # fail-closed abort (candidate retained, pointer untouched, no phase
    # recorded) rather than a withheld completion.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    try:
        _write(repo, "late.md", "# Late\n\nLanded before the flip.\n")

        with pytest.raises(DeltaApplicationFailedError, match="no_index"):
            reconcile_before_flip(
                conn,
                [cfg],
                generation=1,
                session=_NullSession(),
                apply_delta=lambda _item, _kind: DeltaApplication(action="no_index"),
            )

        assert read_publication_state(conn) is None
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# The two-inventory proof requires the applied bytes to be the captured bytes
# ---------------------------------------------------------------------------

def test_an_a_b_a_content_race_is_never_attested_before_the_flip(tmp_path, repo):
    # THE A-B-A oracle. The capture reads bytes A, the delta engine reopens the
    # path and parses bytes B, and the file returns to A before the next
    # capture: the two inventories agree while the database holds B. The
    # engine reports the digest it actually parsed; when it never matches the
    # captured item, the baseline must never advance, and once the rounds run
    # out the attestation must leave the file out — agreement between captures
    # alone proves nothing about what was applied, so a later comparison
    # applies it again.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    try:
        (repo / "docs" / "a.md").write_text(
            "# Alpha\n\nRewritten after the seal.\n", encoding="utf-8",
        )
        divergent = hashlib.sha256(b"bytes B the engine really parsed").hexdigest()

        outcome = reconcile_before_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=lambda _item, _kind: DeltaApplication(
                action="modified", content_sha256=divergent,
            ),
            max_rounds=3,
        )

        assert outcome.quiescent is False and outcome.drift
        assert "docs/a.md" not in _attested_paths(conn), (
            "content no capture recorded must never be attested"
        )
    finally:
        conn.close()


def test_an_a_b_a_content_race_completes_without_attesting_the_file_after_the_flip(tmp_path, repo):
    # The post-flip twin: same race, but the pointer has already moved. Edits
    # never stop a build, so completion is recorded with drift, yet never over
    # content no inventory attests: the raced file stays out of the attestation.
    cfg = _config("ws-a", repo)
    conn = _post_flip_ready(tmp_path, cfg)
    try:
        _write(repo, "late.md", "# Late\n\nLanded after the flip.\n")
        divergent = hashlib.sha256(b"bytes B the engine really parsed").hexdigest()

        outcome = reconcile_after_flip(
            conn,
            [cfg],
            generation=1,
            session=_NullSession(),
            apply_delta=lambda _item, _kind: DeltaApplication(
                action="created", content_sha256=divergent,
            ),
            max_rounds=3,
        )

        assert outcome.complete is True and "across 3 catch-up rounds" in outcome.drift
        assert read_publication_state(conn).phase == "complete"
        assert "docs/late.md" not in _attested_paths(conn)
    finally:
        conn.close()


def test_a_raced_file_stays_unattested_after_a_later_round_settles(tmp_path, repo):
    # The raced file returns to its sealed bytes before the next capture while
    # another file arrives: that round settles without reapplying the raced
    # file, so the database still holds bytes no capture recorded and the
    # attestation must keep leaving it out.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    sealed_bytes = (repo / "docs" / "a.md").read_bytes()
    divergent = hashlib.sha256(b"bytes B the engine really parsed").hexdigest()

    def _apply(item, kind):
        if item.normalized_path != "docs/a.md":
            return DeltaApplication(action=_ACTION_FOR_KIND[kind], content_sha256=item.content_sha256)
        (repo / "docs" / "a.md").write_bytes(sealed_bytes)
        _write(repo, "c.md", "# Charlie\n\nArrived during the race.\n")
        return DeltaApplication(action="modified", content_sha256=divergent)

    try:
        (repo / "docs" / "a.md").write_text("# Alpha\n\nRewritten after the seal.\n", encoding="utf-8")

        outcome = reconcile_before_flip(
            conn, [cfg], generation=1, session=_NullSession(), apply_delta=_apply, max_rounds=3,
        )

        assert outcome.quiescent is True
        attested = _attested_paths(conn)
        assert "docs/c.md" in attested and "docs/a.md" not in attested
    finally:
        conn.close()


def test_a_raced_file_that_vanishes_is_withdrawn(tmp_path, repo):
    # A file created during the build is applied while still being written, so
    # the engine parses bytes the capture did not record, and it is deleted
    # before the next capture. Neither capture lists it, yet the index may hold
    # its rows: the next round withdraws it instead of settling around it.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    late = _write(repo, "late.md", "# Late\n\nWritten during the build.\n")
    torn = hashlib.sha256(b"torn bytes the engine parsed").hexdigest()
    applied = _Recorder()

    def _apply(item, kind):
        if kind == "created":
            applied.calls.append((kind, item.normalized_path))
            late.unlink()
            return DeltaApplication(action="created", content_sha256=torn)
        return applied(item, kind)

    try:
        outcome = reconcile_before_flip(conn, [cfg], generation=1, session=_NullSession(), apply_delta=_apply)

        assert applied.calls == [("created", "docs/late.md"), ("deleted", "docs/late.md")]
        assert outcome.quiescent is True and outcome.applied_deleted == 1
        assert "docs/late.md" not in _attested_paths(conn)
    finally:
        conn.close()


def test_a_transient_mismatch_settles_once_the_source_holds_still(tmp_path, repo):
    # Recovery, not refusal: one round parses bytes the capture did not record
    # (the source was mid-edit), the next round re-applies and matches, the
    # round after confirms. Killing mutation: treating any digest mismatch as
    # a terminal failure, which would turn every mid-edit save into a refused
    # publication.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    state = {"mismatched": False}

    def _apply(item, change_kind):
        if not state["mismatched"]:
            state["mismatched"] = True
            return DeltaApplication(
                action="modified",
                content_sha256=hashlib.sha256(b"torn mid-edit bytes").hexdigest(),
            )
        return DeltaApplication(
            action=_ACTION_FOR_KIND[change_kind],
            content_sha256=(
                None if change_kind == "deleted" else item.content_sha256
            ),
        )

    try:
        (repo / "docs" / "a.md").write_text(
            "# Alpha\n\nSettled rewrite.\n", encoding="utf-8",
        )

        outcome = reconcile_before_flip(
            conn, [cfg], generation=1, session=_NullSession(), apply_delta=_apply,
        )

        assert outcome.quiescent is True
        # Round 1 mismatches, round 2 re-applies cleanly, round 3 confirms.
        assert outcome.rounds == 3
        assert outcome.applied_changed == 1, (
            "only the verifiably-applied round counts as applied"
        )
    finally:
        conn.close()


def test_a_file_that_reappears_under_its_deletion_is_retried_not_settled(
    tmp_path, repo,
):
    # Kind/action disagreement is the membership half of the same proof: the
    # capture said "deleted" but the engine found the file back on disk and
    # created rows for it. The round must not settle on the deletion capture;
    # the next capture sees the file and converges honestly.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    state = {"reappeared": False}

    def _apply(item, change_kind):
        if change_kind == "deleted" and not state["reappeared"]:
            state["reappeared"] = True
            # Simulate the reappearance the engine observed.
            _write(repo, "b.md", "# Bravo\n\nBack from the dead.\n")
            return DeltaApplication(
                action="created",
                content_sha256=hashlib.sha256(
                    b"# Bravo\n\nBack from the dead.\n"
                ).hexdigest(),
            )
        return DeltaApplication(
            action=_ACTION_FOR_KIND[change_kind],
            content_sha256=(
                None if change_kind == "deleted" else item.content_sha256
            ),
        )

    try:
        (repo / "docs" / "b.md").unlink()

        outcome = reconcile_before_flip(
            conn, [cfg], generation=1, session=_NullSession(), apply_delta=_apply,
        )

        assert outcome.quiescent is True
        assert outcome.rounds >= 2
    finally:
        conn.close()


def test_a_watcher_absent_session_still_reconciles_completely(tmp_path, repo):
    # Watcher absence is NOT an abort: the inventory comparison is the proof.
    cfg = _config("ws-a", repo)
    conn = _seal(tmp_path / "index.db.gen-0001", cfg)
    apply_delta = _Recorder()
    session = _NullSession()
    try:
        _write(repo, "unwatched.md", "# Unwatched\n\nNo event ever fired.\n")

        outcome = reconcile_before_flip(
            conn, [cfg], generation=1, session=session, apply_delta=apply_delta,
        )

        assert outcome.quiescent is True
        assert outcome.applied_created == 1
        assert outcome.hints_observed == 0
        assert outcome.hint_coverage is False, (
            "liveness is recorded as evidence, never used as a gate"
        )
        assert session.drains >= 1
    finally:
        conn.close()
