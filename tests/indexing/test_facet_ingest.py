"""Current ingest-time facet stamping contracts.

The global-build suite owns end-to-end publication. These tests stay focused on
the one stamping boundary: deterministic labels, classifier output, residual
observations, and warm-cache invalidation.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore import storage
from daecore.config import Config, FusionConfig, SourceConfig
from daecore.inference.comprehension_classifier import FacetStamps
from daecore.retrieval import indexer


def _config(root: Path, *, source: SourceConfig | None = None) -> Config:
    return Config(
        repo_root=root,
        config_path=None,
        index_path=root / "index.db",
        embedder_model="BAAI/bge-base-en-v1.5",
        reranker_model="jinaai/jina-reranker-v1-turbo-en",
        fusion=FusionConfig(),
        sources=(source or SourceConfig(name="docs", path_glob="docs/**/*.md"),),
    )


def _chunk(source: str, source_path: str, content: str) -> dict:
    return {
        "source": source,
        "source_path": source_path,
        "section_path": "## Section",
        "content": content,
    }


class _Classifier:
    version = "classifier-current"
    tau_version = "tau-current"

    def __init__(self, stamps: FacetStamps) -> None:
        self.stamps = stamps
        self.calls = 0

    def classify_batch(self, texts, *, on_progress=None):
        self.calls += len(texts)
        return [self.stamps for _ in texts]


def test_retired_frontmatter_label_is_not_reinterpreted(tmp_path) -> None:
    path = tmp_path / "docs" / "rule.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\ntype: rule\n---\n\n# Rule\n\nAlways validate input.\n", encoding="utf-8")
    chunk = _chunk("docs", "docs/rule.md", "Always validate input.")

    indexer._classify_and_stamp_facets(_config(tmp_path), [chunk])

    assert chunk["content_types"] == ["observation"]
    assert chunk["content_type"] == "observation"
    assert chunk["facet_posteriors"] is None
    assert chunk["classifier_version"] is None


def test_unclassified_content_gets_observation_residual(tmp_path) -> None:
    source = SourceConfig(
        name="notes",
        path_glob="notes/**/*.md",
        embedding_eligible=False,
    )
    chunk = _chunk("notes", "notes/freeform.md", "Lunch notes by the river.")

    indexer._classify_and_stamp_facets(_config(tmp_path, source=source), [chunk])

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
    chunk = _chunk("notes", "notes/choice.md", "The ledger must use Postgres.")

    indexer._classify_and_stamp_facets(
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

    indexer._classify_and_stamp_facets(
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
    chunk_id = storage.chunk_id(
        chunk["content"], chunk["source_path"], chunk["section_path"],
    )
    cached = FacetStamps(
        content_types=("mechanism",),
        posteriors={"mechanism": 0.88},
        classifier_version=cached_version,
        tau_version="tau-current",
    )
    classifier = _Classifier(FacetStamps(
        content_types=("decision",),
        posteriors={"decision": 0.93},
        classifier_version="classifier-current",
        tau_version="tau-current",
    ))

    indexer._classify_and_stamp_facets(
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

    def _counting_git_date(source_path, repo_root):
        nonlocal calls
        calls += 1
        return None

    monkeypatch.setattr(corpus_date, "_git_commit_date", _counting_git_date)
    indexer._classify_and_stamp_facets(_config(tmp_path, source=source), chunks)

    assert calls == 1
    assert all(chunk["corpus_date"] is None for chunk in chunks)
