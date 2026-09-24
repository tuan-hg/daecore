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


@pytest.mark.parametrize("suffix", [".adoc", ".org", ".rst"])
def test_non_markdown_markup_uses_plaintext_dispatch(tmp_path, suffix):
    path = tmp_path / f"guide{suffix}"

    verdict = detect_shape(path, "Guide\n=====\n\nUseful prose.\n")

    assert verdict.shape == "plaintext_blocks"
    assert verdict.band == "CONFIDENT"
