from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import align_commands, exit_codes
from daecore.cli import retrieval_commands as retrieval


def _enable_test_index_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", "1")


def _config(index_path):
    return SimpleNamespace(
        index_path=index_path,
        embedder_model="test/embedder",
        reranker_model="test/reranker",
        fusion=SimpleNamespace(mode="rrf", alpha=0.5),
    )


def _search_args(**overrides):
    values = {
        "query": "where is the design canon?",
        "pipeline": "dense",
        "source": None,
        "threshold": 0.3,
        "top_k": 5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_install_cold_child_refuses_config_fingerprint_mismatch(
    monkeypatch,
    capsys,
):
    from daecore.setup import config_guard

    monkeypatch.setenv(
        "DAECORE_INSTALL_CONFIG_FINGERPRINT",
        "approved-fingerprint",
    )
    monkeypatch.setattr(
        config_guard,
        "runtime_config_fingerprint",
        lambda _config: "changed-fingerprint",
    )

    assert retrieval._approved_install_config_matches(object()) is False
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "install config guard refused" in captured.err
    assert "approved-fin" in captured.err
    assert "changed-fing" in captured.err


def test_search_zero_state_is_a_precondition_with_exact_refresh_fix(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setattr(
        retrieval,
        "_load_config",
        lambda _args: _config(tmp_path / "missing-index.db"),
    )

    code = retrieval.cmd_search(_search_args())

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "\u2717 no index" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "ERROR:" not in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.usefixtures("generation_publication_authority")
def test_search_accepts_a_generational_index_without_a_legacy_base_file(
    monkeypatch, tmp_path, capsys,
):
    from daecore import storage
    from daecore.retrieval import indexer, searcher
    from daecore.storage.index_generations import begin_generation, commit_generation

    _enable_test_index_key(monkeypatch)
    index_base = tmp_path / "index.db"
    generation = begin_generation(index_base)
    conn = storage.open_db(generation)
    try:
        storage.init_schema(conn)
        conn.commit()
    finally:
        conn.close()
    commit_generation(index_base, generation)
    assert not index_base.exists()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: _config(index_base))
    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: False)

    class _Model:
        def embed(self, _texts):
            return [[0.0]]

    class _Searcher:
        def __init__(self, *_args, **_kwargs):
            pass

        def search(self, *_args, **_kwargs):
            return []

        def close(self):
            pass

    monkeypatch.setattr(indexer, "make_embedder", lambda **_kwargs: _Model())
    monkeypatch.setattr(searcher, "SemanticSearcher", _Searcher)

    code = retrieval.cmd_search(_search_args())

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "no index" not in captured.err


def test_search_dense_truncation_warns_without_the_drift_exit(
    monkeypatch, tmp_path, capsys,
):
    """A corpus-size ceiling is not reconcile-clearable drift.

    Mapping the truncation to exit 3 (DRIFT) gave every large-corpus search a
    permanently non-zero exit that `daecore reconcile` could never clear; it
    must warn on stderr and exit 0.
    """
    from daecore.retrieval import indexer
    from daecore.retrieval import searcher as searcher_mod

    index_path = tmp_path / "index.db"
    index_path.touch()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: _config(index_path))
    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: False)

    degradation = searcher_mod.DenseDegradation(
        code=searcher_mod.DENSE_POOL_TRUNCATED,
        reason="exact scan declined: corpus exceeds the configured bound",
        requested=50_000,
        served=4096,
        corpus=50_000,
    )

    class _Model:
        def embed(self, _texts):
            return [[0.0]]

    class _Searcher:
        dense_degradation = degradation

        def __init__(self, *_args, **_kwargs):
            pass

        def search(self, *_args, **_kwargs):
            return []

        def close(self):
            pass

    monkeypatch.setattr(indexer, "make_embedder", lambda **_kwargs: _Model())
    monkeypatch.setattr(searcher_mod, "SemanticSearcher", _Searcher)

    code = retrieval.cmd_search(_search_args())

    captured = capsys.readouterr()
    assert "dense recall truncated" in captured.err
    assert code == exit_codes.OK


def test_search_auto_refresh_refuses_resource_escalation_without_a_crash(
    monkeypatch, tmp_path, capsys,
):
    from daecore.inference.residency import ResidencyEscalationRequired
    from daecore.retrieval import indexer

    index_path = tmp_path / "index.db"
    index_path.touch()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: _config(index_path))
    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: True)
    monkeypatch.setattr(retrieval.envconf, "get", lambda name: name == "DAECORE_AUTO_REFRESH_ON_STALE")
    monkeypatch.setattr(
        indexer,
        "build_index",
        lambda _config: (_ for _ in ()).throw(
            ResidencyEscalationRequired(
                SimpleNamespace(reason="the rebuild requires exclusive maintenance")
            )
        ),
    )

    code = retrieval.cmd_search(_search_args())

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "refresh requires exclusive maintenance" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "Traceback" not in captured.err


def test_report_stats_zero_state_is_a_precondition_with_exact_refresh_fix(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setattr(
        retrieval,
        "_load_config",
        lambda _args: _config(tmp_path / "missing-index.db"),
    )

    code = retrieval.cmd_stats(SimpleNamespace())

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "\u2717 no index" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "ERROR:" not in captured.err
    assert "Traceback" not in captured.err


def test_search_hit_remains_plain_pipe_safe_data(monkeypatch, tmp_path, capsys):
    index_path = tmp_path / "index.db"
    index_path.touch()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: _config(index_path))

    from daecore.retrieval import indexer, searcher

    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: False)

    class _Model:
        def embed(self, _texts):
            return [[0.0]]

    monkeypatch.setattr(indexer, "make_embedder", lambda **_kwargs: _Model())
    hit = {
        "score": 0.875,
        "date": "2026-07-12",
        "source": "design",
        "title": "CLI",
        "section_path": "Output contract",
        "source_path": "docs/specs/cli.md",
        "text": "Plain record body.",
    }

    class _Searcher:
        def __init__(self, *_args, **_kwargs):
            pass

        def search(self, *_args, **_kwargs):
            return [hit]

        def close(self):
            pass

    monkeypatch.setattr(searcher, "SemanticSearcher", _Searcher)

    code = retrieval.cmd_search(_search_args())

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.out == retrieval._format_search_hit(hit) + "\n"
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_search_serves_degraded_results_with_drift_exit_and_refresh_hint(
    monkeypatch, tmp_path, capsys,
):
    index_path = tmp_path / "index.db"
    index_path.touch()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: _config(index_path))

    from daecore.retrieval import indexer, searcher

    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: False)

    class _Model:
        def embed(self, _texts):
            return [[0.0]]

    hit = {
        "score": 0.875,
        "date": None,
        "source": "design",
        "title": "CLI",
        "section_path": "Output contract",
        "source_path": "docs/specs/cli.md",
        "text": "Best-effort result.",
    }

    class _Searcher:
        drift_report = SimpleNamespace(
            degraded=True,
            message="schema version is stale",
        )

        def __init__(self, *_args, **_kwargs):
            assert _kwargs["announce_drift"] is False

        def search(self, *_args, **_kwargs):
            return [hit]

        def close(self):
            pass

    monkeypatch.setattr(indexer, "make_embedder", lambda **_kwargs: _Model())
    monkeypatch.setattr(searcher, "SemanticSearcher", _Searcher)

    code = retrieval.cmd_search(_search_args())

    captured = capsys.readouterr()
    assert code == exit_codes.DRIFT
    assert captured.out == retrieval._format_search_hit(hit) + "\n"
    assert "\u25b2 index degraded" in captured.err
    assert "fix: daecore refresh --all" in captured.err


def test_search_empty_result_uses_designed_chrome(monkeypatch, tmp_path, capsys):
    index_path = tmp_path / "index.db"
    index_path.touch()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: _config(index_path))

    from daecore.retrieval import indexer, searcher

    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: False)

    class _Model:
        def embed(self, _texts):
            return [[0.0]]

    class _Searcher:
        def __init__(self, *_args, **_kwargs):
            pass

        def search(self, *_args, **_kwargs):
            return []

        def close(self):
            pass

    monkeypatch.setattr(indexer, "make_embedder", lambda **_kwargs: _Model())
    monkeypatch.setattr(searcher, "SemanticSearcher", _Searcher)

    code = retrieval.cmd_search(_search_args())

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "\u00b7 no matches above threshold" in captured.out
    assert "--threshold 0.20" in captured.out
    assert "--pipeline dense" in captured.out
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_search_stale_index_warns_with_exact_refresh_fix(
    monkeypatch, tmp_path, capsys,
):
    index_path = tmp_path / "index.db"
    index_path.touch()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: _config(index_path))

    from daecore.retrieval import indexer, searcher

    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: True)
    monkeypatch.setattr(retrieval.envconf, "get", lambda _name: False)

    class _Model:
        def embed(self, _texts):
            return [[0.0]]

    class _Searcher:
        def __init__(self, *_args, **_kwargs):
            pass

        def search(self, *_args, **_kwargs):
            return []

        def close(self):
            pass

    monkeypatch.setattr(indexer, "make_embedder", lambda **_kwargs: _Model())
    monkeypatch.setattr(searcher, "SemanticSearcher", _Searcher)

    code = retrieval.cmd_search(_search_args())

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "\u25b2 index is stale" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "WARNING:" not in captured.err


def test_report_stats_existing_empty_index_is_a_designed_state(
    monkeypatch, tmp_path, capsys,
):
    from daecore import storage

    _enable_test_index_key(monkeypatch)
    index_path = tmp_path / "index.db"
    conn = storage.open_db(index_path)
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, "embedder_model", "test/embedder")
        storage.set_meta(conn, "embedder_dim", "768")
        storage.set_meta(conn, "config_hash", "build-config-abc123")
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: _config(index_path))

    code = retrieval.cmd_stats(SimpleNamespace())

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "Index statistics" in captured.out
    assert "0 chunks indexed" in captured.out
    assert "ERROR:" not in captured.err


def test_report_stats_and_doctor_surface_unvalidated_scale(
    monkeypatch, tmp_path, capsys,
):
    from daecore import storage
    from daecore.doctor.checks.index import _check_index
    from daecore.retrieval import strategy

    _enable_test_index_key(monkeypatch)
    index_path = tmp_path / "index.db"
    conn = storage.open_db(index_path)
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, "embedder_model", "test/embedder")
        storage.set_meta(conn, "embedder_dim", "768")
        conn.commit()
    finally:
        conn.close()
    config = _config(index_path)
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: config)
    monkeypatch.setattr(strategy, "TIER1_SCALE_PROBE_CHUNKS", 0)

    code = retrieval.cmd_stats(SimpleNamespace())
    finding = _check_index(config)

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "scale evidence required" in captured.out
    assert "Exact scan latency and space are not validated" in captured.out
    assert finding.status == "WARN"
    assert finding.payload["scale_status"] == "evidence_required"
    assert "not validated" in finding.message


@pytest.mark.usefixtures('generation_publication_authority')
def test_report_stats_reads_the_same_active_generation_as_doctor_and_storage(
    monkeypatch, tmp_path, capsys,
):
    from daecore import storage
    from daecore.doctor.checks.index import _check_index
    from daecore.storage.index_generations import begin_generation, commit_generation

    _enable_test_index_key(monkeypatch)
    index_base = tmp_path / "index.db"
    generation = begin_generation(index_base)
    conn = storage.open_db(generation)
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, "embedder_model", "test/embedder")
        storage.set_meta(conn, "embedder_dim", "768")
        storage.set_meta(conn, "config_hash", "build-config-abc123")
        conn.commit()
    finally:
        conn.close()
    commit_generation(index_base, generation)
    assert not index_base.exists()

    config = _config(index_base)
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: config)

    code = retrieval.cmd_stats(SimpleNamespace())
    doctor_finding = _check_index(config)
    serving_conn = storage.open_db(index_base)
    try:
        serving_model = storage.get_meta(serving_conn, "embedder_model")
    finally:
        serving_conn.close()

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert str(generation) in captured.out
    assert "index config hash" in captured.out
    assert "build-config-abc123" in captured.out
    assert str(generation) in doctor_finding.message
    assert doctor_finding.payload["generation"] == 1
    assert doctor_finding.payload["index_config_hash"] == "build-config-abc123"
    assert serving_model == "test/embedder"


def test_report_stats_renders_stale_schema_as_an_untruncated_action(
    monkeypatch, tmp_path, capsys,
):
    from daecore import storage

    profile = SimpleNamespace(
        resolved_index_path=tmp_path / 'index.db.gen-0017',
        exists=True,
        chunk_count=14317,
        embedder_model='test/embedder',
        embedder_dim='768',
        schema_version='14',
        index_config_hash='abc123',
        indexed_at=None,
        last_index_duration_ms=None,
        source_counts={},
        generation=17,
    )
    monkeypatch.setattr(storage, 'read_index_profile', lambda _path: profile)
    monkeypatch.setattr(
        retrieval,
        '_load_config',
        lambda _args: _config(tmp_path / 'index.db'),
    )

    code = retrieval.cmd_stats(SimpleNamespace(verbose=False))

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert '14 (expected 17)' in captured.out
    assert 'index migration required' in captured.out
    assert 'daecore refresh --all' in captured.out
    assert 'refresh …' not in captured.out


def test_runtime_warm_download_failure_keeps_detail_and_exact_retry(
    monkeypatch, capsys,
):
    monkeypatch.setattr(
        retrieval,
        "_load_config",
        lambda _args: SimpleNamespace(
            embedder_model="test/embedder", reranker_model="test/reranker"
        ),
    )
    monkeypatch.setattr("daecore.storage._check_model_allowed", lambda *_args: None)
    monkeypatch.setattr(
        "daecore.inference.warm.models_already_warm", lambda *_args: False
    )
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier._classifier_staged_ok",
        lambda *_args: False,
    )
    monkeypatch.setattr(
        "daecore.inference.warm.warm_embedder",
        lambda _model: (_ for _ in ()).throw(RuntimeError("network down")),
    )

    code = retrieval.cmd_warm(SimpleNamespace())

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "\u2717 embedder" in captured.out
    assert "download failed: network down" in captured.out
    assert "fix: daecore runtime warm" in captured.out
    assert captured.err == ""


def test_report_explain_body_remains_plain_pipe_safe_data(monkeypatch, capsys):
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: SimpleNamespace())
    monkeypatch.setattr("daecore.memory.MemoryStore", lambda _config: SimpleNamespace(get=lambda _q: None))
    monkeypatch.setattr(
        "daecore.agentic.explain_query",
        lambda *_args, **_kwargs: {
            "query": "why?",
            "pipeline": "hybrid",
            "index_path": "test-index.db",
            "index_stale": False,
            "results": [],
        },
    )

    code = retrieval.cmd_explain(
        SimpleNamespace(
            query="why?", source=None, top_k=5, threshold=0.3,
            pipeline="hybrid", format="markdown",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "# Daecore explain: why?" in captured.out
    assert "No results." in captured.out
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_report_explain_real_missing_index_is_a_precondition(
    monkeypatch, tmp_path, capsys,
):
    config = SimpleNamespace(
        index_path=tmp_path / "missing-index.db",
        index_signature=lambda: "test-signature",
    )
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: config)

    code = retrieval.cmd_explain(
        SimpleNamespace(
            query="why?", source=None, top_k=5, threshold=0.3,
            pipeline="hybrid", format="markdown",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.out == ""
    assert "\u2717 no index" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "ERROR:" not in captured.err
    assert "Traceback" not in captured.err


def test_report_explain_real_missing_index_json_remains_structured_data(
    monkeypatch, tmp_path, capsys,
):
    config = SimpleNamespace(
        index_path=tmp_path / "missing-index.db",
        index_signature=lambda: "test-signature",
    )
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: config)

    code = retrieval.cmd_explain(
        SimpleNamespace(
            query="why?", source=None, top_k=5, threshold=0.3,
            pipeline="hybrid", format="json",
        )
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == exit_codes.FAILED
    assert payload["error"] == "index_missing"
    assert payload["index_exists"] is False
    assert captured.err == ""


def test_report_explain_real_schema_mismatch_is_degraded(
    monkeypatch, tmp_path, capsys,
):
    from daecore import storage
    from daecore.retrieval import indexer, searcher

    index_path = tmp_path / "index.db"
    index_path.touch()
    config = SimpleNamespace(
        index_path=index_path,
        index_signature=lambda: "test-signature",
        embedder_model="test/embedder",
        reranker_model="test/reranker",
    )
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: config)
    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: False)

    class _SchemaMismatchSearcher:
        def __init__(self, *_args, **_kwargs):
            raise storage.SchemaMismatchError(
                "index schema is stale; run `daecore refresh`"
            )

    monkeypatch.setattr(searcher, "SemanticSearcher", _SchemaMismatchSearcher)

    code = retrieval.cmd_explain(
        SimpleNamespace(
            query="why?", source=None, top_k=5, threshold=0.3,
            pipeline="hybrid", format="markdown",
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DRIFT
    assert captured.out == ""
    assert "\u25b2 index schema mismatch" in captured.err
    assert "index schema is stale" in captured.err
    assert "fix: daecore refresh" in captured.err


def test_report_explain_schema_mismatch_json_keeps_data_and_drift_exit(
    monkeypatch, tmp_path, capsys,
):
    from daecore import storage
    from daecore.retrieval import indexer, searcher

    index_path = tmp_path / "index.db"
    index_path.touch()
    config = SimpleNamespace(
        index_path=index_path,
        index_signature=lambda: "test-signature",
        embedder_model="test/embedder",
        reranker_model="test/reranker",
    )
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: config)
    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: False)

    class _SchemaMismatchSearcher:
        def __init__(self, *_args, **_kwargs):
            raise storage.SchemaMismatchError(
                "index schema is stale; run `daecore refresh`"
            )

    monkeypatch.setattr(searcher, "SemanticSearcher", _SchemaMismatchSearcher)

    code = retrieval.cmd_explain(
        SimpleNamespace(
            query="why?", source=None, top_k=5, threshold=0.3,
            pipeline="hybrid", format="json",
        )
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == exit_codes.DRIFT
    assert payload["error"] == "index_schema_mismatch"
    assert payload["detail"] == "index schema is stale; run `daecore refresh`"
    assert captured.err == ""


def test_search_schema_mismatch_is_degraded_with_refresh_fix(
    monkeypatch, tmp_path, capsys,
):
    from daecore import storage
    from daecore.retrieval import indexer, searcher

    index_path = tmp_path / "index.db"
    index_path.touch()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: _config(index_path))
    monkeypatch.setattr(indexer, "_index_is_stale", lambda _config: False)

    class _SchemaMismatchSearcher:
        def __init__(self, *_args, **_kwargs):
            raise storage.SchemaMismatchError(
                "index schema is stale; run `daecore refresh`"
            )

    monkeypatch.setattr(searcher, "SemanticSearcher", _SchemaMismatchSearcher)

    code = retrieval.cmd_search(_search_args())

    captured = capsys.readouterr()
    assert code == exit_codes.DRIFT
    assert captured.out == ""
    assert "\u25b2 index schema mismatch" in captured.err
    assert "index schema is stale" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "daecore reconcile" not in captured.err


def test_oci_report_body_remains_plain_pipe_safe_data(monkeypatch, capsys):
    monkeypatch.setattr(
        "daecore.observability.query_log.read_entries", lambda **_kwargs: ([], 0)
    )
    monkeypatch.setattr(
        "daecore.observability.oci_report.analyze_entries",
        lambda _entries: {"with_layers": 0},
    )
    monkeypatch.setattr(
        "daecore.observability.oci_report.render_report",
        lambda _stats, **_kwargs: "oci body",
    )

    code = retrieval.cmd_oci_report(SimpleNamespace(days=7, tool=None))

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.out == "oci body\n"
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_routing_report_body_remains_plain_pipe_safe_data(monkeypatch, capsys):
    monkeypatch.setattr(
        "daecore.observability.query_log.read_entries", lambda **_kwargs: ([], 0)
    )
    monkeypatch.setattr(
        "daecore.observability.routing_report.build_routing_report",
        lambda _entries: {},
    )
    monkeypatch.setattr(
        "daecore.observability.routing_report.render_routing_report",
        lambda _report, **_kwargs: "routing body",
    )

    code = retrieval.cmd_routing_report(SimpleNamespace(days=0))

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.out == "routing body\n"
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_runtime_hosts_json_remains_plain_pipe_safe_data(monkeypatch, capsys):
    report = SimpleNamespace(
        to_dict=lambda: {"checked": 0, "hosts": []},
        changed=0,
        drifted=0,
    )
    monkeypatch.setattr(align_commands, "default_host_config_paths", lambda _cwd: [])
    monkeypatch.setattr(
        align_commands, "align_hosts", lambda _paths, apply: report
    )

    code = align_commands.cmd_hosts(
        argparse.Namespace(host_configs=[], apply=False, format="json")
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert json.loads(captured.out) == {"checked": 0, "hosts": []}
    assert "\x1b[" not in captured.out
    assert captured.err == ""


def test_batch_owned_modules_have_no_direct_output_calls():
    repo_root = Path(__file__).resolve().parents[2]
    owned = (
        "retrieval_commands",
        "explain_commands.py",
        "inspect_commands.py",
        "discover_commands.py",
        "info_commands.py",
        "align_commands.py",
        "use_commands.py",
    )
    offenders = []
    for name in owned:
        path = repo_root / "src" / "daecore" / "cli" / name
        targets = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        assert targets, f"{name} matched no source files"
        for target in targets:
            label = (
                f"{name}/{target.relative_to(path).as_posix()}"
                if path.is_dir()
                else name
            )
            tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Name) and node.func.id == "print":
                    offenders.append(f"{label}:{node.lineno}:print")
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "write":
                    owner = node.func.value
                    if (
                        isinstance(owner, ast.Attribute)
                        and isinstance(owner.value, ast.Name)
                        and owner.value.id == "sys"
                        and owner.attr in {"stdout", "stderr"}
                    ):
                        offenders.append(f"{label}:{node.lineno}:sys.{owner.attr}.write")
    assert not offenders, "direct output calls require classification:\n" + "\n".join(
        offenders
    )
