"""JSON-shaped content in eligible document formats still needs semantic review."""
from __future__ import annotations

import json

import pytest

from daecore.admission.cascade import classify_workspace
from daecore.admission.prototypes import RELEASE_BANDS
from tests.admission._support import (
    _JUNK,
    _KNOW,
    _AbstainingStudent,
    _inject_stub_prototypes,
    _MarkerEmbedder,
    _write,
)


@pytest.mark.parametrize("suffix", ["txt", "md", "rst", "adoc", "org"])
@pytest.mark.parametrize("label", ["knowledge", "junk"])
def test_json_record_meaning_is_reviewed_in_every_eligible_text_format(tmp_path, monkeypatch, suffix, label):
    _inject_stub_prototypes(monkeypatch)
    body = "\n".join(
        json.dumps({"record": i, "statement": (
            "KNOWLEDGE_RECORD Keep inspection records for three years."
            if label == "knowledge" else "JUNK_RECORD telemetry tick"
        )})
        for i in range(40)
    )
    path = f"records.{suffix}"
    _write(tmp_path, path, body)
    embedder = _MarkerEmbedder(
        {"KNOWMARK": _KNOW, "JUNKMARK": _JUNK,
         "KNOWLEDGE_RECORD": _KNOW, "JUNK_RECORD": _JUNK}, default=_JUNK,
    )
    report = classify_workspace(tmp_path, embed_fn=embedder,
        student_model=_AbstainingStudent(), bands=RELEASE_BANDS)
    verdict = {item.rel_path: item for item in (*report.admitted, *report.rejected)}[path]
    assert verdict.stage == "stage3"
    assert verdict.verdict == ("admit" if label == "knowledge" else "reject")
