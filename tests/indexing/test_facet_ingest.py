"""Current ingest-time facet stamping contracts.

The global-build suite owns end-to-end publication. These tests stay focused on
the one stamping boundary: deterministic labels, classifier output, residual
observations, and warm-cache invalidation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from daecore.config import Config, SourceConfig
from daecore.inference.roles.classifier import FacetStamps
from daecore.retrieval.build import facets
from daecore.retrieval.build import ingest as build_ingest
from daecore.storage.index import chunk_projection, connections


def _config(root: Path, *, source: SourceConfig | None = None) -> Config:
    return Config(
        repo_root=root,
        config_path=None,
        index_path=root / "index.db",
        embedder_model="BAAI/bge-base-en-v1.5",
        reranker_model="jinaai/jina-reranker-v1-turbo-en",
        sources=(source or SourceConfig(name="docs", path_glob="docs/**/*.md"),),
    )


def _chunk(source: str, source_path: str, content: str) -> dict:
    return {
        "source": source,
        "source_path": source_path,
        "section_path": "## Section",
        "content": content,
    }


def test_frontmatter_reads_a_bounded_head_of_a_large_file(tmp_path):
    import tracemalloc

    path = tmp_path / "large.md"
    content = "---\ntype: decision\n---\n" + "é" * (4 * 1024 * 1024)
    path.write_text(content, encoding="utf-8")
    config = _config(tmp_path)
    build_ingest.doc_frontmatter(config, "missing.md", {})  # Exclude first-import allocations.
    tracemalloc.start()
    try:
        frontmatter, head = build_ingest.doc_frontmatter(config, "large.md", {})
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert frontmatter == {"type": "decision"}
    assert head == content[:4096]
    assert peak < 2 * 1024 * 1024  # Reading the whole 8 MiB file exceeds this.


FACETS = ("trap", "decision", "constraint", "mechanism", "procedure")


@pytest.mark.parametrize('fail', [False, True])
def test_classification_counts_only_completed_sections(tmp_path, monkeypatch, fail):
    import io

    from daecore.term import Progress

    updates = []

    class ObservedProgress(Progress):
        def update(self, done, **kwargs):
            updates.append(done)
            return super().update(done, **kwargs)

    progress = ObservedProgress('Classifying sections', 1, stream=io.StringIO())
    monkeypatch.setattr(facets, 'Progress', lambda *_args, **_kwargs: progress)

    class Classifier(_Classifier):
        def classify_batch(self, texts, on_progress):
            assert len(texts) == 1
            for forward_pass in range(1, 6):
                on_progress(forward_pass, 5)
                assert updates[-1] == 0
                if fail and forward_pass == 4:
                    raise RuntimeError('fourth pass failed')
            return [_stamps('decision')]

    chunk = _chunk('docs', 'guide.md', 'A complete section.')
    classifier = Classifier(_stamps('decision'))
    if fail:
        with pytest.raises(RuntimeError, match='fourth pass failed'):
            facets.classify_and_stamp_facets(_config(tmp_path), [chunk], classifier=classifier)
        assert not chunk.get('classifier_version')
        assert max(updates) == 0
    else:
        facets.classify_and_stamp_facets(_config(tmp_path), [chunk], classifier=classifier)
        assert chunk['content_types'] == ['decision']
        assert updates[-1] == 1


def _stamps(*labels: str, version: str = "classifier-current") -> FacetStamps:
    """A complete stamp: every facet scored, the named ones above threshold."""
    return FacetStamps(
        content_types=labels or ("observation",),
        posteriors={facet: (0.9 if facet in labels else 0.1) for facet in FACETS},
        classifier_version=version,
        tau_version="tau-current",
    )


class _Classifier:
    version = "classifier-current"
    tau_version = "tau-current"
    tau = dict.fromkeys(FACETS, 0.5)

    def __init__(self, stamps: FacetStamps) -> None:
        self.stamps = stamps
        self.calls = 0
        self.texts: list[str] = []

    def classify_batch(self, texts, *, on_progress=None):
        self.calls += len(texts)
        self.texts.extend(texts)
        return [self.stamps for _ in texts]


def test_retired_frontmatter_label_is_not_reinterpreted(tmp_path) -> None:
    path = tmp_path / "docs" / "rule.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\ntype: rule\n---\n\n# Rule\n\nAlways validate input.\n", encoding="utf-8")
    chunk = _chunk("docs", "docs/rule.md", "Always validate input.")

    facets.classify_and_stamp_facets(_config(tmp_path), [chunk])

    assert chunk["content_types"] == ["observation"]
    assert chunk["content_type"] == "observation"
    assert chunk["facet_posteriors"] is None
    assert chunk["classifier_version"] is None


def test_unclassified_content_gets_observation_residual(tmp_path) -> None:
    source = SourceConfig(name="notes", path_glob="notes/**/*.md")
    chunk = _chunk("notes", "notes/freeform.md", "Lunch notes by the river.")

    facets.classify_and_stamp_facets(_config(tmp_path, source=source), [chunk])

    assert chunk["content_types"] == ["observation"]
    assert chunk["content_type"] == "observation"
    assert chunk["facet_confidence"] is None


def test_classifier_stamp_sets_primary_facet_and_its_confidence(tmp_path) -> None:
    source = SourceConfig(name="notes", path_glob="notes/**/*.md")
    classifier = _Classifier(FacetStamps(
        content_types=("decision", "constraint"),
        posteriors={
            "trap": 0.10,
            "decision": 0.91,
            "constraint": 0.97,
            "mechanism": 0.12,
            "procedure": 0.09,
        },
        classifier_version="classifier-current",
        tau_version="tau-current",
    ))
    chunk = _chunk("notes", "notes/choice.md", "Use one image manifest per Mossleaf theme.")

    facets.classify_and_stamp_facets(
        _config(tmp_path, source=source), [chunk], classifier=classifier,
    )

    assert classifier.calls == 1
    assert chunk["content_types"] == ["decision", "constraint"]
    assert chunk["content_type"] == "constraint"
    assert chunk["facet_confidence"] == pytest.approx(0.97)
    assert chunk["classifier_version"] == "classifier-current"
    assert chunk["tau_version"] == "tau-current"


def test_complete_observation_stamp_has_no_facet_confidence(tmp_path) -> None:
    source = SourceConfig(name="notes", path_glob="notes/**/*.md")
    classifier = _Classifier(FacetStamps(
        content_types=("observation",),
        posteriors={
            "trap": 0.10,
            "decision": 0.20,
            "constraint": 0.30,
            "mechanism": 0.40,
            "procedure": 0.49,
        },
        classifier_version="classifier-current",
        tau_version="tau-current",
    ))
    chunk = _chunk("notes", "notes/status.md", "A neutral status note.")

    facets.classify_and_stamp_facets(
        _config(tmp_path, source=source), [chunk], classifier=classifier,
    )

    assert chunk["content_type"] == "observation"
    assert chunk["facet_posteriors"] == classifier.stamps.posteriors
    assert chunk["facet_confidence"] is None


@pytest.mark.parametrize(
    ("cached_version", "expected_type", "expected_calls"),
    [
        ("classifier-current", "mechanism", 0),
        ("classifier-retired", "decision", 1),
    ],
)
def test_warm_cache_reuse_requires_current_classifier_identity(
    tmp_path,
    cached_version: str,
    expected_type: str,
    expected_calls: int,
) -> None:
    source = SourceConfig(name="notes", path_glob="notes/**/*.md")
    cfg = _config(tmp_path, source=source)
    chunk = _chunk("notes", "notes/cache.md", "We selected the current path.")
    chunk_id = chunk_projection.chunk_id(
        chunk["content"], chunk["source_path"], chunk["section_path"],
    )
    cached = _stamps("mechanism", version=cached_version)
    classifier = _Classifier(_stamps("decision"))

    facets.classify_and_stamp_facets(
        cfg,
        [chunk],
        classifier=classifier,
        facet_cache={chunk_id: cached},
    )

    assert classifier.calls == expected_calls
    assert chunk["content_type"] == expected_type


def test_corpus_date_is_resolved_once_per_multisection_document(tmp_path, monkeypatch) -> None:
    source = SourceConfig(name="notes", path_glob="notes/**/*.md")
    chunks = [
        _chunk("notes", "notes/multi.md", f"Section content {index}")
        for index in range(3)
    ]
    for index, chunk in enumerate(chunks):
        chunk["section_path"] = f"## Section {index}"
    calls = 0

    from daecore.retrieval import corpus_date

    def counting_date(*args, **kwargs):
        nonlocal calls
        calls += 1
        return None, None

    monkeypatch.setattr(corpus_date, "resolve_corpus_date", counting_date)
    facets.classify_and_stamp_facets(_config(tmp_path, source=source), chunks)

    assert calls == 1
    assert all(chunk["corpus_date"] is None for chunk in chunks)
    assert all("corpus_date_basis" not in (chunk.get("metadata") or {}) for chunk in chunks)


def test_a_document_date_is_stored_with_its_basis(tmp_path) -> None:
    from contextlib import closing

    from tests._helpers.chunks import make_chunk, project_chunks

    path = tmp_path / "docs" / "plan.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Plan\n\n> **Status:** Active\n> **Date:** 2026-10-06\n\nThe plan body.\n", encoding="utf-8")
    (chunk,) = project_chunks([make_chunk("The plan body.", source="docs", source_path="docs/plan.md",
                                          metadata={"parser_trace": {"shape": "x"}})], source_name="docs")

    facets.classify_and_stamp_facets(_config(tmp_path), [chunk])

    with closing(connections.open_db(tmp_path / "index.db")) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.25] * 3, now_epoch=0)
        corpus_date, metadata = conn.execute(
            "SELECT corpus_date, metadata FROM chunks WHERE rowid=?", (rowid,)).fetchone()
    assert corpus_date == "2026-10-06"
    assert json.loads(metadata) == {"parser_trace": {"shape": "x"}, "corpus_date_basis": "dated_in_document"}


def _declared_file(root: Path, relative: str, declared: str | None) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    head = f"---\ntype: {declared}\n---\n\n" if declared else ""
    path.write_text(head + "# Choice\n\nThe cache is rebuilt nightly.\n", encoding="utf-8")


def test_a_declared_type_is_provenance_and_the_classifier_still_labels_the_section(tmp_path) -> None:
    """The reproduced shortcut: `type: decision` used to queue nothing and stamp
    ['decision'] with no classifier identity. The classifier now owns the labels."""
    _declared_file(tmp_path, "docs/choice.md", "decision")
    classifier = _Classifier(_stamps("mechanism"))
    chunk = _chunk("docs", "docs/choice.md", "The cache is rebuilt nightly.")

    facets.classify_and_stamp_facets(_config(tmp_path), [chunk], classifier=classifier)

    assert classifier.calls == 1
    assert chunk["content_types"] == ["mechanism"] and chunk["classifier_version"] == "classifier-current"
    assert chunk["facet_posteriors"] == classifier.stamps.posteriors
    assert (chunk["declared_types"], chunk["declared_by"]) == (["decision"], "frontmatter")


def test_a_source_named_for_a_facet_declares_it_without_labelling(tmp_path) -> None:
    source = SourceConfig(name="decisions", path_glob="decisions/**/*.md")
    classifier = _Classifier(_stamps("constraint"))
    chunk = _chunk("decisions", "decisions/images.md", "Use one image manifest per Mossleaf theme.")

    facets.classify_and_stamp_facets(_config(tmp_path, source=source), [chunk], classifier=classifier)

    assert classifier.calls == 1 and chunk["content_types"] == ["constraint"]
    assert (chunk["declared_types"], chunk["declared_by"]) == (["decision"], "source_name")


def test_a_dated_log_shape_is_classified_like_any_other_section(tmp_path) -> None:
    source = SourceConfig(name="history", path_glob="history/**/*.md")
    chunk = _chunk("history", "history/incidents.md", "2037-08-19: Mossleaf omitted a caption in the preview.")
    chunk["metadata"] = {"parser_trace": {"base_shape": "dated_incidents"}}

    facets.classify_and_stamp_facets(_config(tmp_path, source=source), [chunk])
    # With no classifier the shape alone labels nothing.
    assert chunk["content_types"] == ["observation"] and chunk["classifier_version"] is None
    assert chunk["declared_types"] is None

    classifier = _Classifier(_stamps("trap"))
    facets.classify_and_stamp_facets(_config(tmp_path, source=source), [chunk], classifier=classifier)
    assert classifier.calls == 1 and chunk["content_types"] == ["trap"]
    assert chunk["metadata"] == {"parser_trace": {"base_shape": "dated_incidents"}}


def test_without_a_classifier_a_declared_section_stays_unclassified(tmp_path) -> None:
    _declared_file(tmp_path, "docs/choice.md", "decision")
    chunk = _chunk("docs", "docs/choice.md", "The cache is rebuilt nightly.")

    facets.classify_and_stamp_facets(_config(tmp_path), [chunk], classifier=None)

    assert chunk["content_types"] == ["observation"] and chunk["content_type"] == "observation"
    assert (chunk["facet_posteriors"], chunk["classifier_version"], chunk["facet_confidence"]) == (None, None, None)
    assert (chunk["declared_types"], chunk["declared_by"]) == (["decision"], "frontmatter")


def test_a_failed_classifier_pass_stamps_nothing(tmp_path) -> None:
    _declared_file(tmp_path, "docs/choice.md", "decision")

    class _Failing(_Classifier):
        def classify_batch(self, texts, *, on_progress=None):
            raise RuntimeError("the classifier session failed")

    chunk = _chunk("docs", "docs/choice.md", "The cache is rebuilt nightly.")
    with pytest.raises(RuntimeError, match="session failed"):
        facets.classify_and_stamp_facets(_config(tmp_path), [chunk], classifier=_Failing(_stamps()))
    assert not {"content_type", "content_types", "classifier_version", "declared_types"} & chunk.keys()


@pytest.mark.parametrize("damage", ["missing_facet", "not_finite", "no_labels", "stored_boolean", "stored_string"])
def test_a_damaged_cached_stamp_is_classified_again(tmp_path, damage) -> None:
    source = SourceConfig(name="notes", path_glob="notes/**/*.md")
    chunk = _chunk("notes", "notes/cache.md", "We selected the current path.")
    chunk_id = chunk_projection.chunk_id(chunk["content"], chunk["source_path"], chunk["section_path"])
    cached = _stamps("mechanism")
    if damage == "missing_facet":
        cached.posteriors.pop("trap")
    elif damage == "not_finite":
        cached.posteriors["trap"] = float("nan")
    elif damage.startswith("stored_"):
        cached.posteriors["trap"] = True if damage == "stored_boolean" else "0.9"
        cached = FacetStamps(cached.content_types, chunk_projection.decode_posteriors(json.dumps(cached.posteriors)),
                            cached.classifier_version, cached.tau_version)
    else:
        cached = FacetStamps((), cached.posteriors, cached.classifier_version, cached.tau_version)
    classifier = _Classifier(_stamps("decision"))

    facets.classify_and_stamp_facets(_config(tmp_path, source=source), [chunk], classifier=classifier,
                                       facet_cache={chunk_id: cached})

    assert classifier.calls == 1 and chunk["content_types"] == ["decision"]


def test_a_declared_section_reuses_its_current_warm_stamp(tmp_path) -> None:
    _declared_file(tmp_path, "docs/choice.md", "decision")
    chunk = _chunk("docs", "docs/choice.md", "The cache is rebuilt nightly.")
    chunk_id = chunk_projection.chunk_id(chunk["content"], chunk["source_path"], chunk["section_path"])
    classifier = _Classifier(_stamps("decision"))

    facets.classify_and_stamp_facets(_config(tmp_path), [chunk], classifier=classifier,
                                       facet_cache={chunk_id: _stamps("mechanism")})

    assert classifier.calls == 0 and chunk["content_types"] == ["mechanism"]
    assert chunk["declared_types"] == ["decision"]


def test_one_section_in_parts_is_classified_once_and_every_part_shares_it(tmp_path) -> None:
    _declared_file(tmp_path, "docs/choice.md", "decision")
    parts = [_chunk("docs", "docs/choice.md", f"Part {number} of the long choice.") for number in (1, 2)]
    for number, part in enumerate(parts, 1):
        part["section_path"] = f"## Section (part {number}/2)"
        part["metadata"] = {"classification_group": "generated-section"}
    classifier = _Classifier(_stamps("procedure"))

    facets.classify_and_stamp_facets(_config(tmp_path), list(reversed(parts)), classifier=classifier)

    assert classifier.calls == 1
    assert classifier.texts == ["Part 1 of the long choice.\n\nPart 2 of the long choice."]
    assert [part["content_types"] for part in parts] == [["procedure"]] * 2
    assert [part["declared_types"] for part in parts] == [["decision"]] * 2


def test_a_stored_declaration_is_kept_beside_the_stamp_and_shown_by_inspection(tmp_path) -> None:
    from contextlib import closing

    from daecore.memory.evidence_inspection import inspect_evidence
    from tests._helpers.chunks import make_chunk, project_chunks

    _declared_file(tmp_path, "docs/choice.md", "decision")
    (chunk,) = project_chunks([make_chunk("The cache is rebuilt nightly.", source="docs",
                                          source_path="docs/choice.md", metadata={"parser_trace": {"shape": "x"}})],
                              source_name="docs")
    facets.classify_and_stamp_facets(_config(tmp_path), [chunk], classifier=_Classifier(_stamps("mechanism")))
    with closing(connections.open_db(tmp_path / "index.db")) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.25] * 3, now_epoch=0)
        stored_id = conn.execute("SELECT id FROM chunks WHERE rowid=?", (rowid,)).fetchone()[0]

        def occurrence():
            return inspect_evidence(stored_id, index_conn=conn)["occurrence"]

        shown = occurrence()
        assert shown["content_types"] == ["mechanism"]
        assert (shown["declared_types"], shown["declared_by"]) == (["decision"], "frontmatter")
        # A restamp that does not name a declaration keeps the recorded one.
        chunk_projection.update_chunk_classifier_stamp(
            conn, stored_id, content_type="trap", content_types=["trap"], facet_confidence=None,
            corpus_date=None, corpus_date_basis=None, facet_posteriors=_stamps("trap").posteriors,
            classifier_version="classifier-current",
            tau_version="tau-current", now_epoch=1,
        )
        assert (occurrence()["content_types"], occurrence()["declared_types"]) == (["trap"], ["decision"])
        # A build stamp records what the source declares now, and removes a withdrawn one.
        chunk_projection.update_chunk_classifier_stamp(
            conn, stored_id, content_type="trap", content_types=["trap"], facet_confidence=None,
            corpus_date=None, corpus_date_basis=None, facet_posteriors=_stamps("trap").posteriors,
            classifier_version="classifier-current",
            tau_version="tau-current", now_epoch=2, declaration=(None, None),
        )
        assert (occurrence()["declared_types"], occurrence()["declared_by"]) == (None, None)
        metadata = conn.execute("SELECT metadata FROM chunks WHERE id=?", (stored_id,)).fetchone()[0]
        assert json.loads(metadata) == {"parser_trace": {"shape": "x"}}
