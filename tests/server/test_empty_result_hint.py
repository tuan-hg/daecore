from __future__ import annotations


def test_empty_result_metadata_includes_suggested_next_tool():
    from daecore.server.tools.recall import empty_result_metadata

    metadata = empty_result_metadata(
        query="How should the integration retry failures?",
        corpus_size_in_zone=0,
        warmup=True,
    )

    assert metadata["warmup"] is True
    assert metadata["corpus_size_in_zone"] == 0
    assert metadata["suggested_next_tool"] in {"prepare_agent_context", "recall_expertise"}
