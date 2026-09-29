"""Large-file classification stays bounded and resumes at committed sections."""
from __future__ import annotations

from contextlib import closing
from itertools import groupby

import pytest

from daecore import storage
from daecore.config import Config, SourceConfig
from daecore.retrieval import indexer
from daecore.retrieval.build import facets
from daecore.retrieval.build.contract import SourceRevision
from daecore.retrieval.build.rows import begin_row_staging, stage_chunk_batch
from daecore.retrieval.build.state import (
    WalCheckpointCadence,
    initialize_build_state,
    read_stage,
)
from daecore.retrieval.build.vectors import BuildCancelled
from tests._helpers.build_contract import make_build_semantic_contract
from tests._helpers.chunk_geometry import character_geometry
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.classification import FACETS, FakeClassifier


@pytest.fixture
def candidate(tmp_path):
    conn = storage.open_db(tmp_path / "candidate.db")
    storage.init_schema(conn, embed_dim=3)
    initialize_build_state(
        conn, contract=make_build_semantic_contract(),
        source_revision=SourceRevision.from_items([]), build_id="facet-batches",
        started_at="2026-09-29T12:00:00Z",
    )
    begin_row_staging(conn)
    try:
        yield conn
    finally:
        conn.close()


def _chunk(text, **kwargs):
    chunk = make_chunk(text, source="docs", source_path=kwargs.pop("source_path", "records.jsonl"),
                       section_path=kwargs.pop("section_path", None), **kwargs)
    chunk.pop("content_type")
    chunk.pop("content_types")
    return chunk


def _stage(conn, chunks, *, limit=1024):
    for _source, group in groupby(chunks, key=lambda c: (c["workspace_id"], c["source_path"])):
        project_chunks(list(group), source_name="docs")
    projected = character_geometry(limit).project(chunks)
    stage_chunk_batch(conn, projected.passages, overflow_parents=projected.overflow_parents,
                      now_epoch=1)
    return projected


class _Classifier(FakeClassifier):
    version = "clf-test"
    tau_version = "tau-test"
    tau = dict.fromkeys(FACETS, 0.5)

    def classify_batch(self, texts, *, on_progress=None):
        stamps = [self.classify(text) for text in texts]
        if on_progress:
            on_progress(len(texts), len(texts))
        return stamps


def _options(tmp_path, classifier):
    return dict(
        root_config=Config(repo_root=tmp_path, config_path=None,
                           index_path=tmp_path / "candidate.db",
                           embedder_model="test", reranker_model="test",
                           sources=(SourceConfig(name="docs", path="records.jsonl"),)),
        workspaces=(), contract=make_build_semantic_contract(), classifier=classifier,
        checkpoint_cadence=WalCheckpointCadence(batch_limit=1),
    )


def test_independent_records_do_not_expand_a_batch_to_the_whole_file(candidate):
    count = facets.FACET_BATCH_ROW_BUDGET * 3 + 1
    _stage(candidate, [_chunk(f"Independent record {i}") for i in range(count)])
    observed = []
    sizes = []
    cadence = WalCheckpointCadence(batch_limit=1)
    with closing(facets._iter_unprocessed_batches(candidate)) as batches:
        for batch in batches:
            sizes.append(len(batch))
            observed.extend(row["id"] for row in batch)
            candidate.executemany("UPDATE chunks SET content_type='observation' WHERE id=?",
                                  [(row["id"],) for row in batch])
            candidate.commit()
            assert cadence.after_batch(candidate)  # No live SELECT may block a checkpoint.
    assert sizes == [480, 480, 480, 1]
    assert len(observed) == len(set(observed)) == count
    assert facets.count_unprocessed_rows(candidate) == 0


def test_sections_and_parent_passages_remain_atomic(candidate, monkeypatch):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 2)
    chunks = [_chunk("last", section_path="Heading (part 3/3)"),
              _chunk("first", section_path="Heading (part 1/3)"),
              _chunk("middle", section_path="Heading (part 2/3)"),
              _chunk("long parent body that splits into several passages"),
              _chunk("solo"), _chunk("other", workspace_id="ws-other")]
    projected = _stage(candidate, chunks, limit=18)
    batches = list(facets._iter_unprocessed_batches(candidate))
    location = {(row["row_table"], row["id"]): i
                for i, batch in enumerate(batches) for row in batch}
    assert len(location) == len(projected.passages) + len(projected.overflow_parents)
    for parent in projected.overflow_parents:
        owning = location["chunk_parents", parent["id"]]
        children = [c for c in projected.passages if c["parent_id"] == parent["id"]]
        assert children
        assert all(location["chunks", c["id"]] == owning for c in children)
    parts = [row for batch in batches for row in batch
             if (row["section_path"] or "").startswith("Heading")]
    assert len({location[row["row_table"], row["id"]] for row in parts}) == 1
    assert indexer._section_text(indexer.group_logical_sections(parts)[0]) == "first\n\nmiddle\n\nlast"


def test_independent_records_keep_file_locality_and_workspace_groups(candidate, monkeypatch):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 4)
    chunks = [_chunk(f"{path} record {i}", source_path=f"{path}.jsonl")
              for path in range(12) for i in range(4)]
    _stage(candidate, chunks)
    batches = list(facets._iter_unprocessed_batches(candidate))
    assert len(batches) == 12
    assert all(len({row["source_path"] for row in batch}) == 1 for batch in batches)

    # The same heading in two workspaces is not one indivisible section.
    _stage(candidate, [_chunk(f"body {ws} {i}", workspace_id=ws, section_path="Same")
                       for ws in ("a", "b") for i in range(4)])
    batches = list(facets._iter_unprocessed_batches(candidate))
    assert all(len({row["workspace_id"] for row in batch}) == 1 for batch in batches)


def test_deferred_pass_then_cancel_and_resume_preserves_completed_work(candidate, tmp_path,
                                                                       monkeypatch):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 2)
    _stage(candidate, [_chunk(f"record {i}") for i in range(7)])
    classifier = _Classifier()
    options = _options(tmp_path, classifier)
    planned = facets.prepare_missing_facets(candidate, None, reuse_inference_artifacts=False,
                                            **options)
    assert planned.model_sections == 7  # Deferred NULLs are visited exactly once.
    assert classifier.calls == []
    assert facets.count_unprocessed_rows(candidate) == 7

    def run(plan):
        indexer._run_classify(classifier, [plan], show_progress=False)

    with pytest.raises(BuildCancelled, match="durable facet batch"):
        facets.classify_missing_facets(candidate, run_classify=run,
                                       cancel_requested=lambda: True, **options)
    completed = list(classifier.calls)
    assert len(completed) == 2
    assert facets.count_unprocessed_rows(candidate) == 5
    assert read_stage(candidate, "facets") is None
    assert facets.classify_missing_facets(candidate, run_classify=run, **options) == 5
    assert len(classifier.calls) == len(set(classifier.calls)) == 7
    assert classifier.calls[:2] == completed
    assert facets.count_unprocessed_rows(candidate) == 0
    assert read_stage(candidate, "facets") is not None


def test_children_reuse_an_already_stamped_parent(candidate, tmp_path, monkeypatch):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 2)
    _stage(candidate, [_chunk("An overflow parent's canonical text needs exactly one label")], limit=12)
    classifier = _Classifier()
    options = _options(tmp_path, classifier)
    facets.classify_missing_facets(
        candidate, run_classify=lambda plan: indexer._run_classify(classifier, [plan],
                                                                 show_progress=False), **options,
    )
    assert len(classifier.calls) == 1
    candidate.execute("DELETE FROM build_stages WHERE stage='facets'")
    candidate.execute("UPDATE chunks SET content_type=NULL")
    candidate.commit()
    facets.classify_missing_facets(candidate, run_classify=lambda _plan: pytest.fail(
        "A child must inherit its parent's stamp, never classify a slice"), **options)
    assert facets.count_unprocessed_rows(candidate) == 0
    assert {row[0] for row in candidate.execute("SELECT content_type FROM chunks")} == {"decision"}


def test_failed_batch_rolls_back_and_resumes_after_reopening(candidate, tmp_path, monkeypatch):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 2)
    _stage(candidate, [_chunk(f"record {i}") for i in range(7)])
    with closing(facets._iter_unprocessed_batches(candidate)) as batches:
        next(batches)
        fail_id = next(batches)[1]["id"]
    # A real database failure after one row in batch 2 has already been stamped.
    candidate.execute("CREATE TEMP TABLE rejected_stamp (id TEXT PRIMARY KEY)")
    candidate.execute("INSERT INTO rejected_stamp VALUES (?)", (fail_id,))
    candidate.execute("CREATE TEMP TRIGGER reject_stamp BEFORE UPDATE OF content_type ON chunks "
                      "WHEN NEW.id IN (SELECT id FROM rejected_stamp) "
                      "BEGIN SELECT RAISE(ABORT, 'rejected test stamp'); END")
    candidate.commit()
    classifier = _Classifier()
    options = _options(tmp_path, classifier)

    def run(plan):
        indexer._run_classify(classifier, [plan], show_progress=False)

    with pytest.raises(Exception, match="rejected test stamp"):
        facets.classify_missing_facets(candidate, run_classify=run, **options)
    assert not candidate.in_transaction
    assert facets.count_unprocessed_rows(candidate) == 5
    assert candidate.execute("SELECT name FROM sqlite_temp_master WHERE name='build_missing_facet_order'").fetchone() is None
    assert candidate.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()[0] == 0
    assert read_stage(candidate, "facets") is None
    assert len(classifier.calls) == 4
    candidate.close()
    with closing(storage.open_db(tmp_path / "candidate.db")) as reopened:
        assert facets.classify_missing_facets(reopened, run_classify=run, **options) == 5
        assert facets.count_unprocessed_rows(reopened) == 0
        assert read_stage(reopened, "facets") is not None
    assert len(classifier.calls) == 9  # Only the two rolled-back inputs repeat.
    assert len(set(classifier.calls)) == 7
