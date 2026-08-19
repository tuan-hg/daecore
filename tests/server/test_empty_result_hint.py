"""A zero-result reply must diagnose the absence, not merely report it.

With one relevance operation there is no sibling tool to route to, so the
metadata answers the question a caller actually has: is this corpus empty, is
it still indexing, or did nothing clear the threshold? Reading "0 results" as
"nothing exists" is the failure this metadata exists to prevent.
"""
from __future__ import annotations

from unittest import mock


def test_empty_result_metadata_reports_the_query_conditions():
    from daecore.server.tools.recall import empty_result_metadata

    metadata = empty_result_metadata(
        query="How should the integration retry failures?",
        corpus_size_in_zone=0,
        warmup=True,
    )

    assert metadata["warmup"] is True
    assert metadata["corpus_size_in_zone"] == 0
    assert metadata["reason"] == "warmup_mode_active"


def test_empty_result_metadata_routes_to_no_sibling_tool():
    # The fixed surface is one relevance operation; a "try X instead"
    # suggestion would name a tool that no longer exists.
    from daecore.server.tools.recall import empty_result_metadata

    for query in ("how do retries work", "what is the rule", "plain lookup"):
        metadata = empty_result_metadata(
            query=query, corpus_size_in_zone=0, warmup=False,
        )
        assert "suggested_next_tool" not in metadata


def test_empty_result_metadata_flags_index_building():
    # During the cold first build the index is an empty placeholder; a zero
    # result must read as "still indexing", not "no corpus".
    from daecore.server.tools.recall import empty_result_metadata

    with mock.patch("daecore.server.index_build_in_progress", return_value=True):
        md = empty_result_metadata(query="anything", corpus_size_in_zone=0, warmup=False)
    assert md["index_status"] == "building"
    assert md["reason"] == "index_build_in_progress"


def test_empty_result_metadata_names_an_unabsorbed_installation():
    from daecore.server.tools.recall import empty_result_metadata
    from daecore.workspace.registry import Registry

    with mock.patch("daecore.server.index_build_in_progress", return_value=False), \
         mock.patch("daecore.server.tools.recall.load_registry",
                    return_value=Registry(workspaces=())):
        md = empty_result_metadata(query="x", corpus_size_in_zone=0, warmup=False)
    assert md["reason"] == "no_workspaces_absorbed"
    assert "daecore absorb" in md["hint"]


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
    # Every retrieval response (recall, recall_timeline, recall_history) flows
    # through the summary, so the building notice reaches all of them, not
    # just `health`.
    from daecore.server.banner import _format_retrieval_summary

    with mock.patch("daecore.server.lifecycle.index_build_in_progress", return_value=True):
        summary = _format_retrieval_summary(sources_searched=1, found=0, retrieved=0)
    assert "index build in progress" in summary


def test_retrieval_summary_clean_when_not_building():
    from daecore.server.banner import _format_retrieval_summary

    with mock.patch("daecore.server.lifecycle.index_build_in_progress", return_value=False):
        summary = _format_retrieval_summary(sources_searched=1, found=2, retrieved=2)
    assert "index build in progress" not in summary
