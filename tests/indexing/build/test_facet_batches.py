"""Large-file classification stays bounded and resumes at committed sections."""
from __future__ import annotations

from contextlib import closing
from itertools import groupby

import pytest

from daecore.classifier_inputs import section_input
from daecore.config import Config, SourceConfig
from daecore.retrieval.build import facets
from daecore.retrieval.build.contract import SourceRevision
from daecore.retrieval.build.rows import begin_row_staging, stage_chunk_batch
from daecore.retrieval.build.state import (
    WalCheckpointCadence,
    initialize_build_state,
    read_stage,
)
from daecore.retrieval.build.vectors import BuildCancelled
from daecore.storage.index import chunk_projection, connections
from tests._helpers.build_contract import make_build_semantic_contract
from tests._helpers.chunk_geometry import character_geometry
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.classification import FACETS, FakeClassifier


@pytest.fixture
def candidate(tmp_path):
    conn = connections.open_db(tmp_path / "candidate.db")
    chunk_projection.init_schema(conn, embed_dim=3)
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

    def run_plan(self, plan):
        # The public facet pass delegates model execution to its caller.
        # Keep that adapter local; grouping, stamping and transactions remain
        # the production pass's responsibility.
        indices = plan["clf_idx"]
        texts = [section_input(plan["groups"][i]) for i in indices]
        for index, stamp in zip(indices, self.classify_batch(texts), strict=True):
            plan["clf_stamps"][index] = stamp


class _CommittedBatches(WalCheckpointCadence):
    def __init__(self):
        super().__init__(batch_limit=1)
        self.seen = set()
        self.batches = []

    def after_batch(self, conn):
        assert not conn.in_transaction
        batch = []
        for table in ("chunks", "chunk_parents"):
            for row in conn.execute(
                f"SELECT id, source_path, section_path, workspace_id FROM {table} "
                "WHERE content_type IS NOT NULL"
            ).fetchall():
                identity = (table, row["id"])
                if identity not in self.seen:
                    self.seen.add(identity)
                    batch.append(dict(row) | {"row_table": table})
        self.batches.append(batch)
        # A held sweep cursor would prevent this checkpoint from succeeding.
        assert super().after_batch(conn)
        return True


def _options(tmp_path, classifier):
    return dict(
        root_config=Config(repo_root=tmp_path, config_path=None,
                           index_path=tmp_path / "candidate.db",
                           embedder_model="test", reranker_model="test",
                           sources=(SourceConfig(name="docs", path="records.jsonl"),)),
        workspaces=(), contract=make_build_semantic_contract(), classifier=classifier,
        checkpoint_cadence=WalCheckpointCadence(batch_limit=1),
    )


@pytest.mark.parametrize("section_path", [None, "Repeated heading"])
def test_independent_records_do_not_expand_a_batch_to_the_whole_file(candidate, tmp_path, section_path):
    count = facets.FACET_BATCH_ROW_BUDGET * 3 + 1
    _stage(candidate, [_chunk(f"Independent record {i}", section_path=section_path) for i in range(count)])
    options = _options(tmp_path, None)
    cadence = _CommittedBatches()
    options["checkpoint_cadence"] = cadence
    result = facets.prepare_missing_facets(
        candidate, None, reuse_inference_artifacts=False, **options,
    )
    observed = [row["id"] for batch in cadence.batches for row in batch]
    assert [len(batch) for batch in cadence.batches] == [480, 480, 480, 1]
    assert len(observed) == len(set(observed)) == count
    assert result.deterministic == count
    assert facets.count_unprocessed_rows(candidate) == 0


@pytest.mark.parametrize("workspace_id,reverse", [("workspace-a", False), ("workspace-b", True)])
def test_repeated_headings_classify_each_record_independently(candidate, tmp_path, monkeypatch,
                                                            workspace_id, reverse):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 2)
    texts = ["Keep rollback evidence.", "Run deployment checks.", "Retain the prior package."]
    chunks = [_chunk(text, section_path="Release :: Issue", workspace_id=workspace_id)
              for text in texts]
    _stage(candidate, chunks[::-1] if reverse else chunks)
    classifier = _Classifier()
    facets.classify_missing_facets(candidate, run_classify=classifier.run_plan,
                                   **_options(tmp_path, classifier))
    assert sorted(classifier.calls) == sorted(texts)
    assert facets.count_unprocessed_rows(candidate) == 0


def test_section_progress_moves_during_one_pass_but_finishes_only_with_results(tmp_path, monkeypatch):
    updates = []

    class Recording:
        def __init__(self, _label, total, **_options):
            self.total = total

        def __enter__(self):
            return self

        def update(self, done, **_options):
            updates.append((done, self.total))

        def close(self, status="ok"):
            pass

    class Stepped(_Classifier):
        def classify_batch(self, texts, *, on_progress=None):
            for done in range(1, 5):
                on_progress(done, 4)
            return [self.classify(text) for text in texts]

    monkeypatch.setattr(facets, "Progress", Recording)
    chunks = [_chunk(f"Independent record {index}") for index in range(4)]
    project_chunks(chunks, source_name="docs")
    facets.classify_and_stamp_facets(_options(tmp_path, None)["root_config"], chunks,
                                     classifier=Stepped(), workspace_id="ws-a")
    assert updates == [(1, 4), (2, 4), (3, 4), (3, 4), (4, 4)]


def test_sections_and_parent_passages_remain_atomic(candidate, tmp_path, monkeypatch):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 2)
    chunks = [_chunk("last", section_path="Heading (part 3/3)"),
              _chunk("first", section_path="Heading (part 1/3)"),
              _chunk("middle", section_path="Heading (part 2/3)"),
              _chunk("long parent body that splits into several passages"),
              _chunk("solo"), _chunk("other", workspace_id="ws-other")]
    for chunk in chunks[:3]:
        chunk['metadata'] = {'classification_group': 'generated-heading'}
    projected = _stage(candidate, chunks, limit=18)
    classifier = _Classifier()
    options = _options(tmp_path, classifier)
    cadence = _CommittedBatches()
    options["checkpoint_cadence"] = cadence
    facets.classify_missing_facets(candidate, run_classify=classifier.run_plan, **options)
    batches = cadence.batches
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
    assert classifier.calls.count("first\n\nmiddle\n\nlast") == 1


@pytest.mark.parametrize("cache_reader", ["window", "scoped", "resumed_candidate"])
def test_split_records_keep_identity_through_storage_and_partial_edits(candidate, tmp_path, cache_reader):
    from daecore.parsers.builtin import parse_dated_incidents
    from daecore.retrieval import freshness
    from daecore.storage.index import metadata

    path = tmp_path / 'records.md'
    body_a = 'First record retains the rollback evidence. ' * 240
    body_b = 'Second record checks the deployment settings. ' * 240
    text = f'## 2026-10-19 Release\n- **Issue:** {body_a}\n- **Issue:** {body_b}\n'
    path.write_text(text, encoding='utf-8')

    def parse():
        chunks = parse_dated_incidents(path, 'docs', {}, tmp_path)
        for chunk in chunks:
            chunk['workspace_id'] = 'ws-a'
        return chunks

    chunks = parse()
    starts = [i for i, c in enumerate(chunks) if '(part 1/' in c['section_path']]
    assert len(starts) == 2
    expected = ['\n\n'.join(c['content'] for c in group)
                for group in (chunks[:starts[1]], chunks[starts[1]:])]
    _stage(candidate, chunks)
    classifier = _Classifier()
    options = _options(tmp_path, classifier)
    facets.classify_missing_facets(candidate, run_classify=classifier.run_plan, **options)
    assert sorted(classifier.calls) == sorted(expected)
    metadata.set_meta(candidate, 'facet_contract_version',
                      freshness.build_contract_meta_values(character_geometry())['facet_contract_version'])
    metadata.set_meta(candidate, 'facet_semantic_sha256', options['contract'].facet_sha256)
    candidate.commit()

    def stamp(chunks):
        project_chunks(chunks, source_name='docs')
        cache = (freshness.read_existing_facets(candidate)
                 if cache_reader == 'scoped' else facets.facet_cache_for_window(
                     candidate, chunks, 'ws-a', options['contract'], reuse_inference_artifacts=True))
        classifier.calls.clear()
        facets.classify_and_stamp_facets(options['root_config'], chunks, classifier=classifier,
                                         facet_cache=cache, workspace_id='ws-a')
        return classifier.calls

    assert stamp(parse()) == []
    path.write_text(text.replace(body_a, body_a[:-80] + 'Changed ending.'), encoding='utf-8')
    changed = parse()
    assert changed[0]['content'] == chunks[0]['content']  # Its leading fragment did not change.
    if cache_reader == 'resumed_candidate':
        from daecore.retrieval.build.rows import finalize_row_staging
        from daecore.retrieval.build.state import rebase_source_revision

        rebase_source_revision(candidate, SourceRevision.from_items([]))
        candidate.commit()
        begin_row_staging(candidate)
        _stage(candidate, changed)
        finalize_row_staging(candidate)
        classifier.calls.clear()
        facets.classify_missing_facets(candidate, run_classify=classifier.run_plan, **options)
        expected_changed = '\n\n'.join(c['content'] for c in changed[:starts[1]])
        assert classifier.calls == [expected_changed]
        return
    calls = stamp(changed)
    assert len(calls) == 1 and 'Changed ending.' in calls[0]


def test_independent_records_keep_file_locality_and_workspace_groups(candidate, tmp_path, monkeypatch):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 4)
    chunks = [_chunk(f"{path} record {i}", source_path=f"{path}.jsonl")
              for path in range(12) for i in range(4)]
    _stage(candidate, chunks)
    options = _options(tmp_path, None)
    cadence = _CommittedBatches()
    options["checkpoint_cadence"] = cadence
    facets.prepare_missing_facets(candidate, None, reuse_inference_artifacts=False, **options)
    batches = cadence.batches
    assert len(batches) == 12
    assert all(len({row["source_path"] for row in batch}) == 1 for batch in batches)

    # The same heading in two workspaces is not one indivisible section.
    _stage(candidate, [_chunk(f"body {ws} {i}", workspace_id=ws, section_path="Same")
                       for ws in ("a", "b") for i in range(4)])
    cadence.batches.clear()
    facets.prepare_missing_facets(candidate, None, reuse_inference_artifacts=False, **options)
    batches = cadence.batches
    assert sum(map(len, batches)) == 8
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

    with pytest.raises(BuildCancelled, match="durable facet batch"):
        facets.classify_missing_facets(candidate, run_classify=classifier.run_plan,
                                       cancel_requested=lambda: True, **options)
    completed = list(classifier.calls)
    assert len(completed) == 2
    assert facets.count_unprocessed_rows(candidate) == 5
    assert read_stage(candidate, "facets") is None
    assert facets.classify_missing_facets(candidate, run_classify=classifier.run_plan, **options) == 5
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
        candidate, run_classify=classifier.run_plan, **options,
    )
    assert len(classifier.calls) == 1
    candidate.execute("DELETE FROM build_stages WHERE stage='facets'")
    candidate.execute("UPDATE chunks SET content_type=NULL")
    candidate.commit()
    facets.classify_missing_facets(candidate, run_classify=lambda _plan: pytest.fail(
        "A child must inherit its parent's stamp, never classify a slice"), **options)
    assert facets.count_unprocessed_rows(candidate) == 0
    assert {row[0] for row in candidate.execute("SELECT content_type FROM chunks")} == {"decision"}


def test_every_stamped_row_stores_its_documents_date_with_the_dates_basis(candidate, tmp_path, monkeypatch):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 2)
    (tmp_path / "records.jsonl").write_text("> **Date:** 2026-10-06\n", encoding="utf-8")
    _stage(candidate, [_chunk("An overflow parent's canonical text needs exactly one date")], limit=12)
    options = _options(tmp_path, None)

    def dated():
        return {(table, row[0]): (row[1], row[2]) for table in ("chunks", "chunk_parents")
                for row in candidate.execute(
                    f"SELECT id, corpus_date, json_extract(metadata, '$.corpus_date_basis') FROM {table}")}

    facets.prepare_missing_facets(candidate, None, reuse_inference_artifacts=False, **options)
    stamped = dated()
    assert {table for table, _id in stamped} == {"chunks", "chunk_parents"}
    assert set(stamped.values()) == {("2026-10-06", "dated_in_document")}

    # Passages stamped after their parent read its stored basis with its date.
    candidate.execute("UPDATE chunks SET content_type=NULL, "
                      "metadata=NULLIF(json_remove(metadata, '$.corpus_date_basis'), '{}')")
    candidate.commit()
    facets.prepare_missing_facets(candidate, None, reuse_inference_artifacts=False, **options)
    assert dated() == stamped


def test_failed_batch_rolls_back_and_resumes_after_reopening(candidate, tmp_path, monkeypatch):
    monkeypatch.setattr(facets, "FACET_BATCH_ROW_BUDGET", 2)
    _stage(candidate, [_chunk(f"record {i}") for i in range(7)])
    # A real database failure after one row in batch 2 has already been stamped.
    candidate.execute("CREATE TEMP TABLE stamp_attempts (id TEXT)")
    candidate.execute("CREATE TEMP TRIGGER reject_stamp BEFORE UPDATE OF content_type ON chunks "
                      "WHEN NEW.content_type IS NOT NULL BEGIN "
                      "INSERT INTO stamp_attempts VALUES (NEW.id); "
                      "SELECT CASE WHEN (SELECT COUNT(*) FROM stamp_attempts)=4 "
                      "THEN RAISE(ABORT, 'rejected test stamp') END; END")
    candidate.commit()
    classifier = _Classifier()
    options = _options(tmp_path, classifier)

    with pytest.raises(Exception, match="rejected test stamp"):
        facets.classify_missing_facets(candidate, run_classify=classifier.run_plan, **options)
    assert not candidate.in_transaction
    assert facets.count_unprocessed_rows(candidate) == 5
    assert candidate.execute("SELECT name FROM sqlite_temp_master WHERE name='build_missing_facet_order'").fetchone() is None
    assert candidate.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()[0] == 0
    assert read_stage(candidate, "facets") is None
    assert len(classifier.calls) == 4
    candidate.close()
    with closing(connections.open_db(tmp_path / "candidate.db")) as reopened:
        assert facets.classify_missing_facets(reopened, run_classify=classifier.run_plan, **options) == 5
        assert facets.count_unprocessed_rows(reopened) == 0
        assert read_stage(reopened, "facets") is not None
    assert len(classifier.calls) == 9  # Only the two rolled-back inputs repeat.
    assert len(set(classifier.calls)) == 7
