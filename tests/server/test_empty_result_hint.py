from __future__ import annotations

from unittest import mock


def test_empty_result_metadata_includes_suggested_next_tool():
    from daecore.server.tools.recall import empty_result_metadata

    metadata = empty_result_metadata(
        query="How should the integration retry failures?",
        corpus_size_in_zone=0,
        warmup=True,
    )

    assert metadata["warmup"] is True
    assert metadata["corpus_size_in_zone"] == 0
    # Knowledge-shaped query ("how ... failures") routes to the learnings facet
    # recall; the dangling `recall_expertise` suggestion was removed.
    assert metadata["suggested_next_tool"] == "recall_learnings"


def test_empty_result_metadata_non_knowledge_query_suggests_brief():
    from daecore.server.tools.recall import empty_result_metadata

    metadata = empty_result_metadata(
        query="quarterly revenue numbers",
        corpus_size_in_zone=0,
        warmup=True,
    )
    assert metadata["suggested_next_tool"] == "brief"


def test_empty_result_metadata_never_suggests_recall_expertise():
    from daecore.server.tools.recall import empty_result_metadata

    for q in ("how do retries work", "what is the rule", "plain lookup"):
        md = empty_result_metadata(query=q, corpus_size_in_zone=0, warmup=False)
        assert md["suggested_next_tool"] != "recall_expertise"


def test_empty_result_metadata_flags_index_building():
    # During the cold first build the index is an empty placeholder; a zero
    # result must read as "still indexing", not "no corpus" (F1).
    from daecore.server.tools.recall import empty_result_metadata

    with mock.patch("daecore.server.index_build_in_progress", return_value=True):
        md = empty_result_metadata(query="anything", corpus_size_in_zone=0, warmup=False)
    assert md["index_status"] == "building"
    assert md["reason"] == "index_build_in_progress"


def test_empty_result_metadata_ready_when_not_building():
    from daecore.server.tools.recall import empty_result_metadata
    from daecore.workspace.registry import Registry, WorkspaceEntry

    # Simulate a registry with one absorbed workspace so the
    # 'no_workspaces_absorbed' reason is bypassed and 'empty_source_zone' fires.
    fake_reg = Registry(workspaces=(
        WorkspaceEntry(workspace_id="ws-x", display_name="x", root_path="/x"),
    ))
    with mock.patch("daecore.server.index_build_in_progress", return_value=False), \
         mock.patch("daecore.server.tools.recall.load_registry", return_value=fake_reg):
        md = empty_result_metadata(query="x", corpus_size_in_zone=0, warmup=False)
    assert md["index_status"] == "ready"
    assert md["reason"] == "empty_source_zone"


def test_retrieval_summary_surfaces_index_building():
    # Every retrieval response (recall_<source>, recall_memory,
    # brief) flows through the summary, so the building notice
    # reaches all of them, not just `health`.
    from daecore.server.banner import _format_retrieval_summary

    with mock.patch("daecore.server.lifecycle.index_build_in_progress", return_value=True):
        summary = _format_retrieval_summary(sources_searched=1, found=0, retrieved=0)
    assert "index build in progress" in summary


def test_retrieval_summary_clean_when_not_building():
    from daecore.server.banner import _format_retrieval_summary

    with mock.patch("daecore.server.lifecycle.index_build_in_progress", return_value=False):
        summary = _format_retrieval_summary(sources_searched=1, found=2, retrieved=2)
    assert "index build in progress" not in summary
