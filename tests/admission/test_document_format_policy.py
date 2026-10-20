from __future__ import annotations

import pytest

from daecore.admission.discovery import consider_discovery_file
from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES
from daecore.parsers.auto import detect_shape


@pytest.mark.parametrize("suffix", [".adoc", ".markdown", ".mdx", ".org", ".rst"])
def test_document_formats_are_discoverable_and_parseable(tmp_path, suffix):
    path = tmp_path / "docs" / f"guide{suffix}"
    path.parent.mkdir(parents=True)
    path.write_text("# Guide\n\nUseful operating guidance.\n", encoding="utf-8")

    candidate, exclusion = consider_discovery_file(tmp_path, path)

    assert exclusion is None
    assert candidate is not None
    assert suffix in PARSER_DOCUMENT_SUFFIXES


@pytest.mark.parametrize("suffix", [".jsonl", ".JSONL", ".ndjson", ".json", ".csv", ".html", ".HTM"])
@pytest.mark.parametrize("folder", ["docs", "eval/reports"])
def test_declaration_only_formats_never_reach_discovery_admission(tmp_path, suffix, folder):
    from daecore.admission.cascade import classify_workspace
    from daecore.admission.prototypes import RELEASE_BANDS

    path = tmp_path / folder / f"records{suffix}"
    path.parent.mkdir(parents=True)
    content = ('<html><body><h1>Release</h1><p>Retain the rollback package.</p></body></html>'
               if suffix.lower() in {".html", ".htm"}
               else '{"decision": "Retain the rollback package."}\n')
    path.write_text(content, encoding="utf-8")

    candidate, exclusion = consider_discovery_file(tmp_path, path)

    assert candidate is None
    scope = "evaluation report" if folder.startswith("eval/") else "discovery"
    assert exclusion.reason == f"unsupported {scope} suffix {suffix.lower()!r}"
    assert suffix.lower() in PARSER_DOCUMENT_SUFFIXES

    def unexpected_embed(_texts):
        pytest.fail("declaration-only records must not reach admission inference")

    report = classify_workspace(tmp_path, embed_fn=unexpected_embed, bands=RELEASE_BANDS)
    assert report.admitted == ()
    assert report.discovery_inventory.candidates == ()


@pytest.mark.parametrize("suffix", [".adoc", ".org", ".rst"])
def test_non_markdown_markup_uses_plaintext_dispatch(tmp_path, suffix):
    path = tmp_path / f"guide{suffix}"

    verdict = detect_shape(path, "Guide\n=====\n\nUseful prose.\n")

    assert verdict.shape == "plaintext_blocks"
    assert verdict.band == "CONFIDENT"
