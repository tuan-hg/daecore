"""JSONL admission routing and bounded semantic sampling."""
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


def test_jsonl_telemetry_requires_semantic_stage2_evidence(tmp_path, monkeypatch):
    _inject_stub_prototypes(monkeypatch)
    body = "\n".join(
        json.dumps({
            "ts": i,
            "event": "JUNK_JSONL click",
            "user": f"u{i}",
        })
        for i in range(40)
    )
    _write(tmp_path, "docs/events.jsonl", body)
    embedder = _MarkerEmbedder(
        {"KNOWMARK": _KNOW, "JUNKMARK": _JUNK, "JUNK_JSONL": _JUNK},
        default=_KNOW,
    )

    report = classify_workspace(
        tmp_path, embed_fn=embedder, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )

    rejected = {verdict.rel_path: verdict for verdict in report.rejected}
    assert rejected["docs/events.jsonl"].stage == "stage3"
    assert any(
        "event: JUNK_JSONL click" in sample
        for call in embedder.calls
        for sample in call
    ), "Stage 2 must receive semantic field/value text, not raw JSON syntax"


def test_valid_knowledge_jsonl_density_routes_to_stage2(tmp_path, monkeypatch):
    _inject_stub_prototypes(monkeypatch)
    body = "\n".join(
        json.dumps({
            "question": f"How should retry policy {i} behave?",
            "answer": "KNOWLEDGE_JSONL use bounded backoff with jitter",
        })
        for i in range(40)
    )
    _write(tmp_path, "docs/retry_knowledge.jsonl", body)
    embedder = _MarkerEmbedder(
        {"KNOWMARK": _KNOW, "JUNKMARK": _JUNK, "KNOWLEDGE_JSONL": _KNOW},
        default=_JUNK,
    )

    report = classify_workspace(
        tmp_path, embed_fn=embedder, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )

    verdict = {item.rel_path: item for item in report.admitted}[
        "docs/retry_knowledge.jsonl"
    ]
    assert verdict.stage == "stage3"
    assert verdict.verdict == "admit"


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


def test_ignore_policy_precedes_dense_jsonl_stage2_routing(tmp_path):
    from daecore.admission.ignore_policy import compile_pattern_layers

    _write(
        tmp_path,
        "docs/ignored.jsonl",
        "\n".join(
            json.dumps({"question": f"q{i}", "answer": "operator excluded"})
            for i in range(20)
        ),
    )

    def unexpected_embed(_texts):
        pytest.fail("an ignored file must never reach Stage 2")

    report = classify_workspace(
        tmp_path, embed_fn=unexpected_embed,
        ignore_rules=compile_pattern_layers(("docs/ignored.jsonl",)), bands=RELEASE_BANDS,
    )

    verdict = {item.rel_path: item for item in report.rejected}[
        "docs/ignored.jsonl"
    ]
    assert verdict.stage == "stage1"
    assert "ignore policy" in verdict.reason


def test_jsonl_admission_sample_uses_complete_records_from_three_regions(tmp_path):
    from daecore.admission.cascade import (
        ADMISSION_SAMPLE_MAX_CHARS,
        _JsonlAdmissionSampler,
        _read_admission_sample,
        _snapshot_candidate,
    )
    from daecore.admission.discovery import Candidate

    records = [
        {
            "marker": f"RECORD_{i:02d}",
            "payload": f"VALUE_{i:02d}_" + ("x" * (260 + (i % 5) * 137)),
            "guidance": "Keep the complete record boundary for admission.",
        }
        for i in range(16)
    ]
    path = _write(
        tmp_path,
        "records.jsonl",
        "\n".join(json.dumps(record) for record in records) + "\n",
    )
    raw = path.read_bytes()
    raw_lines = raw.splitlines(keepends=True)
    targets = (0, len(raw) // 2, (len(raw) * 3) // 4)
    expected_markers: list[str] = []
    for target in targets:
        cursor = 0
        for raw_line in raw_lines:
            cursor += len(raw_line)
            if target < cursor:
                expected_markers.append(json.loads(raw_line)["marker"])
                break

    fallback_sample = _read_admission_sample(path)
    chunked_sampler = _JsonlAdmissionSampler(len(raw), ADMISSION_SAMPLE_MAX_CHARS)
    for offset in range(0, len(raw), 37):
        chunked_sampler.feed(raw[offset:offset + 37])
    snapshot = _snapshot_candidate(
        Candidate(path, path.name, len(raw)),
        destination=None,
    )

    assert fallback_sample is not None
    assert chunked_sampler.finish() == fallback_sample
    assert snapshot.snapshot_admission_sample == fallback_sample
    assert len(set(expected_markers)) == 3
    assert len(fallback_sample) <= ADMISSION_SAMPLE_MAX_CHARS
    for marker in expected_markers:
        assert f"marker: {marker}" in fallback_sample
    assert '{"marker"' not in fallback_sample


def test_jsonl_admission_sample_skips_oversized_record_without_fragmenting(tmp_path):
    from daecore.admission.cascade import (
        JSONL_ADMISSION_RECORD_MAX_BYTES,
        _read_admission_sample,
    )

    oversized = json.dumps({
        "marker": "OVERSIZED_RECORD",
        "payload": "x" * (JSONL_ADMISSION_RECORD_MAX_BYTES + 100),
    })
    recovery = json.dumps({
        "marker": "RECOVERY_RECORD",
        "answer": "Use a later complete record instead of a byte fragment.",
    })
    path = _write(tmp_path, "oversized.jsonl", f"{oversized}\n{recovery}\n")

    sample = _read_admission_sample(path)

    assert sample is not None
    assert "marker: RECOVERY_RECORD" in sample
    assert "OVERSIZED_RECORD" not in sample
