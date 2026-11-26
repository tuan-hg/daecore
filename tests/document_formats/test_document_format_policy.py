from __future__ import annotations

import pytest

from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES
from daecore.eligibility import DiscoveredFile, ExcludedPath, consider_discovered, walk_discovered
from daecore.ignore_policy import WorkspaceIgnore
from daecore.parsers.auto import detect_shape


@pytest.mark.parametrize("suffix", [".adoc", ".markdown", ".mdx", ".org", ".rst"])
def test_document_formats_are_discoverable_and_parseable(tmp_path, suffix):
    path = tmp_path / "docs" / f"guide{suffix}"
    path.parent.mkdir(parents=True)
    path.write_text("# Guide\n\nUseful operating guidance.\n", encoding="utf-8")

    decision = consider_discovered(tmp_path, path, ignore_rules=WorkspaceIgnore(tmp_path))

    assert isinstance(decision, DiscoveredFile)
    assert suffix in PARSER_DOCUMENT_SUFFIXES


@pytest.mark.parametrize("suffix", [".jsonl", ".JSONL", ".ndjson", ".json", ".csv", ".html", ".HTM",
                                    ".txt", ".TXT", ".log"])
@pytest.mark.parametrize("folder", ["docs", "eval/reports"])
def test_declaration_only_formats_are_never_discovered(tmp_path, suffix, folder):
    path = tmp_path / folder / f"records{suffix}"
    path.parent.mkdir(parents=True)
    content = ('<html><body><h1>Release</h1><p>Retain the rollback package.</p></body></html>'
               if suffix.lower() in {".html", ".htm"}
               else '{"decision": "Retain the rollback package."}\n')
    path.write_text(content, encoding="utf-8")

    decision = consider_discovered(tmp_path, path, ignore_rules=WorkspaceIgnore(tmp_path))

    assert isinstance(decision, ExcludedPath)
    assert decision.reason == f"unsupported discovery suffix {suffix.lower()!r}"
    assert suffix.lower() in PARSER_DOCUMENT_SUFFIXES

    selected, _, coverage = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path))
    assert coverage.complete and selected == []


@pytest.mark.parametrize("suffix", [".adoc", ".org", ".rst"])
def test_non_markdown_markup_uses_plaintext_dispatch(tmp_path, suffix):
    path = tmp_path / f"guide{suffix}"

    verdict = detect_shape(path, "Guide\n=====\n\nUseful prose.\n")

    assert verdict.shape == "plaintext_blocks"
    assert verdict.band == "CONFIDENT"
