"""Typed parser outcomes and bounded structured-input contracts."""
from __future__ import annotations

import gc
import hashlib
import json
import tracemalloc
from pathlib import Path

import pytest

from daecore.parsers import auto, builtin


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8", newline="")
    return path


def _outcome(path: Path):
    return auto.parse_auto_outcome(path, "fixtures", {}, path.parent)


def _peak_bytes(call) -> tuple[object, int]:
    gc.collect()
    tracemalloc.start()
    try:
        result = call()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


def test_parse_auto_preserves_list_compatibility_and_deterministic_outcome(tmp_path):
    path = _write(
        tmp_path / "guide.md",
        "# Guide\n\n## Retries\n\n3\n\n"
        "## Recovery\n\nRestart after checking the durable job status and recording the failure.\n",
    )

    first = _outcome(path)
    second = _outcome(path)

    assert first == second
    assert first.chunks == auto.parse_auto(path, "fixtures", {}, tmp_path)
    assert first.disposition == "parsed"
    assert first.reason == "chunks_emitted"
    assert first.input_content_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    assert first.input_bytes == len(path.read_bytes())
    assert first.verdict.shape == "sections"
    assert [(chunk["section_path"], chunk["content"]) for chunk in first.chunks] == [
        ("## Retries", "Guide\n\n## Retries\n\n3"),
        (
            "## Recovery",
            "Guide\n\n## Recovery\n\n"
            "Restart after checking the durable job status and recording the failure.",
        ),
    ]


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("limits.txt", "Retries: 3.\n", "Retries: 3."),
        ("events.log", "Exit: 0\n", "Exit: 0"),
        ("notes.texinfo", "Retries: 3.\n", "notes\n\nRetries: 3.\n"),
        (
            "lessons.md",
            "## 2026-01-01\n\n- TRAP: retry 3\n- \n",
            "TRAP: retry 3",
        ),
        (
            "2026-01-01-limit.md",
            "# Limits\n\n## Retries\n\n3\n",
            "Limits\n\n## Retries\n\n3",
        ),
    ],
)
def test_short_payload_survives_auto_dispatch(tmp_path, name, content, expected):
    outcome = _outcome(_write(tmp_path / name, content))

    assert outcome.disposition == "parsed"
    assert [chunk["content"] for chunk in outcome.chunks] == [expected]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Ready.\n\n## Retries\n\n3\n", "limits\n\nReady."),
        ("---\nretries: 3\n---\n\n## Status\n\nReady.\n", "limits\n\n---\nretries: 3\n---"),
    ],
)
def test_short_preamble_and_frontmatter_facts_are_not_title_frames(tmp_path, content, expected):
    outcome = _outcome(_write(tmp_path / "limits.md", content))

    assert len(outcome.chunks) == 2
    assert outcome.chunks[0]["content"] == expected


@pytest.mark.parametrize(
    ("name", "content"),
    [("blank.txt", " \n\t"), ("heading.md", "# Heading only\n"), ("empty.md", "## Empty\n\n")],
)
def test_empty_bodies_do_not_become_searchable_frames(tmp_path, name, content):
    assert _outcome(_write(tmp_path / name, content)).chunks == []


def test_existing_larger_preamble_keeps_its_content_identity(tmp_path):
    title = "Previously indexed operational recovery reference"
    outcome = _outcome(_write(
        tmp_path / "guide.md",
        f"# {title}\n\n## Recovery\n\n"
        "Restart after checking the durable job status and recording the failure.\n",
    ))

    assert len(outcome.chunks) == 2
    assert outcome.chunks[0].get("section_path") is None
    assert outcome.chunks[0]["content"] == f"{title}\n\n# {title}"


@pytest.mark.parametrize(
    ("name", "content", "disposition", "reason"),
    [
        ("empty.txt", "", "empty", "empty_input"),
        ("bad.json", "{not-json", "malformed", "json_malformed"),
        ("scalar.json", '"one scalar"', "unsupported", "json_scalar_root"),
    ],
)
def test_zero_chunk_outcomes_are_explained(
    tmp_path,
    name,
    content,
    disposition,
    reason,
):
    outcome = _outcome(_write(tmp_path / name, content))

    assert outcome.chunks == []
    assert outcome.disposition == disposition
    assert outcome.reason == reason
    assert outcome.input_content_hash
    assert outcome.verdict is not None


def test_declared_nonfixed_suffix_keeps_the_safe_superset_fallback(tmp_path):
    # A suffix in no fixed dispatch table (unlike .rst/.txt/.adoc/.org, which
    # route to plaintext_blocks by extension): shape detection must abstain
    # and the safe-superset extractor must still emit indexable chunks.
    path = _write(
        tmp_path / "notes.texinfo",
        "Declared prose with enough useful content to remain indexable.\n",
    )

    outcome = _outcome(path)

    assert outcome.disposition == "parsed"
    assert outcome.reason == "chunks_emitted"
    assert outcome.verdict.shape == "unknown"
    assert outcome.verdict.band == "ABSTAIN"
    assert len(outcome.chunks) == 1


def test_unreadable_path_has_typed_reason_and_no_fabricated_hash(tmp_path):
    missing = tmp_path / "missing.md"

    outcome = _outcome(missing)

    assert outcome.chunks == []
    assert outcome.disposition == "unreadable"
    assert outcome.reason == "input_unreadable"
    assert outcome.input_content_hash is None
    assert outcome.input_bytes is None
    assert outcome.verdict.shape == "unknown"


@pytest.mark.parametrize(
    ("header", "reason"),
    [
        ("id,id\n", "csv_duplicate_header"),
        ("id,\n", "csv_blank_header"),
        (",".join(f"column_{i}" for i in range(129)) + "\n", "csv_header_too_wide"),
    ],
)
def test_csv_header_failures_are_typed(tmp_path, header, reason):
    values = ",".join("value" for _ in header.rstrip("\n").split(","))
    outcome = _outcome(_write(tmp_path / "bad.csv", header + values + "\n"))

    assert outcome.chunks == []
    assert outcome.disposition == "malformed"
    assert outcome.reason == reason


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ('id,detail\n1,"unterminated\n', "csv_malformed"),
        ("id,detail\n1,valid\n2\n", "csv_inconsistent_row_width"),
    ],
)
def test_csv_record_failures_are_typed(tmp_path, content, reason):
    outcome = _outcome(_write(tmp_path / "bad.csv", content))

    assert outcome.chunks == []
    assert outcome.disposition == "malformed"
    assert outcome.reason == reason


def test_giant_quoted_csv_cell_repeats_row_and_column_identity(tmp_path):
    value = "HEAD-SENTINEL " + ("descriptive payload " * 900) + " TAIL-SENTINEL"
    path = _write(
        tmp_path / "giant.csv",
        'id,detail,status\nA-17,"' + value + '",open\n',
    )

    outcome = _outcome(path)

    assert outcome.disposition == "parsed"
    assert len(outcome.chunks) > 1
    assert all(len(chunk["content"]) <= builtin.MAX_SECTION_CHARS for chunk in outcome.chunks)
    assert all("row: 1" in chunk["content"] for chunk in outcome.chunks)
    assert all("detail" in chunk["content"] for chunk in outcome.chunks)
    rendered = "\n".join(chunk["content"] for chunk in outcome.chunks)
    assert "HEAD-SENTINEL" in rendered
    assert "TAIL-SENTINEL" in rendered
    assert all(chunk["section_path"].startswith("row_1") for chunk in outcome.chunks)


def test_csv_quoted_commas_escaped_quotes_and_multiline_text_keep_their_values(tmp_path):
    import csv
    import io

    value = ('commas,' * 200) + '"quoted"\nsecond line'
    content = io.StringIO(newline='')
    writer = csv.writer(content)
    writer.writerow(['id', 'detail'])
    writer.writerow(['A-17', value])
    outcome = _outcome(_write(tmp_path / 'quoted.csv', content.getvalue()))

    assert outcome.disposition == 'parsed'
    assert outcome.records_seen == outcome.records_emitted == 1
    assert len(outcome.chunks) == 1
    assert 'id: A-17' in outcome.chunks[0]['content']
    assert f'detail: {value}' in outcome.chunks[0]['content']


def test_large_csv_peak_memory_excludes_full_row_materialization(tmp_path):
    path = tmp_path / "large.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("id,summary,status\n")
        for index in range(50_000):
            handle.write(
                f"{index},record {index} carries bounded descriptive content,active\n"
            )
    input_bytes = path.stat().st_size

    outcome, peak = _peak_bytes(lambda: _outcome(path))

    assert outcome.disposition == "parsed"
    assert outcome.records_seen == 50_000
    assert outcome.records_emitted == 50_000
    assert peak < input_bytes * 6


@pytest.mark.parametrize("content", ["{}", "[]"])
def test_empty_json_collections_are_empty_not_malformed(tmp_path, content):
    outcome = _outcome(_write(tmp_path / "empty.json", content))

    assert outcome.chunks == []
    assert outcome.disposition == "empty"
    assert outcome.reason == "json_empty_document"


def test_deep_json_uses_full_rfc6901_pointer_without_recursive_render_loss(tmp_path):
    value: object = "deep-leaf-sentinel"
    keys = [f"level/{index}~" for index in range(48)]
    for key in reversed(keys):
        value = {key: value}
    path = _write(tmp_path / "deep.json", json.dumps(value))
    expected_pointer = "".join(
        "/" + key.replace("~", "~0").replace("/", "~1") for key in keys
    )

    outcome = _outcome(path)

    assert outcome.disposition == "parsed"
    assert len(outcome.chunks) == 1
    assert f"{expected_pointer}: deep-leaf-sentinel" in outcome.chunks[0]["content"]


def test_short_top_level_array_records_remain_independent(tmp_path):
    path = _write(tmp_path / "short.json", '[{"x":1},{"x":2},{"x":3}]')

    outcome = _outcome(path)

    assert outcome.disposition == "parsed"
    assert [chunk["section_path"] for chunk in outcome.chunks] == [
        "json /0",
        "json /1",
        "json /2",
    ]
    assert [chunk["content"] for chunk in outcome.chunks] == [
        "/0/x: 1",
        "/1/x: 2",
        "/2/x: 3",
    ]


def test_tiny_object_scalar_siblings_group_only_under_their_parent(tmp_path):
    path = _write(tmp_path / "siblings.json", '{"a":1,"b":2,"c":3}')

    outcome = _outcome(path)

    assert len(outcome.chunks) == 1
    assert outcome.chunks[0]["section_path"] == "json /"
    assert outcome.chunks[0]["content"].splitlines() == ["/a: 1", "/b: 2", "/c: 3"]


def test_long_json_scalar_repeats_exact_pointer_in_every_continuation(tmp_path):
    value = "HEAD-SENTINEL " + ("payload " * 2_000) + "TAIL-SENTINEL"
    path = _write(tmp_path / "long.json", json.dumps({"record": {"detail": value}}))

    outcome = _outcome(path)

    assert outcome.disposition == "parsed"
    assert len(outcome.chunks) > 1
    assert all(len(chunk["content"]) <= builtin.MAX_SECTION_CHARS for chunk in outcome.chunks)
    assert all("/record/detail:" in chunk["content"] for chunk in outcome.chunks)
    rendered = "\n".join(chunk["content"] for chunk in outcome.chunks)
    assert "HEAD-SENTINEL" in rendered
    assert "TAIL-SENTINEL" in rendered


def test_oversized_json_is_refused_before_capture_or_decode(tmp_path):
    from daecore.input_budget import InputBudgetExceeded
    max_bytes = 16 * 1024 * 1024
    path = tmp_path / "oversized.json"
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write('{"payload":"')
        remaining = max_bytes + 1
        block = "x" * (64 * 1024)
        while remaining:
            piece = block[: min(len(block), remaining)]
            handle.write(piece)
            remaining -= len(piece)
        handle.write('"}')

    def refused():
        with pytest.raises(InputBudgetExceeded, match='format input byte budget'):
            _outcome(path)

    _, peak = _peak_bytes(refused)
    assert peak < 4 * 1024 * 1024


def test_jsonl_outcome_keeps_record_identity_and_reports_partial_failures(tmp_path):
    path = _write(
        tmp_path / "mixed.jsonl",
        '{"x":1}\n'
        '{not-json}\n'
        '"valid but not an object"\n'
        '{"summary":"final valid record"}\n',
    )

    outcome = _outcome(path)

    assert outcome.disposition == "parsed"
    assert outcome.reason == "jsonl_parsed_with_issues"
    assert outcome.records_seen == 4
    assert outcome.records_emitted == 2
    assert outcome.malformed_records == 1
    assert outcome.skipped_records == 1
    assert [chunk["section_path"] for chunk in outcome.chunks] == ["record_1", "record_4"]
    assert outcome.chunks[0]["content"] == "x: 1"


def test_jsonl_with_no_valid_records_is_malformed_with_counts(tmp_path):
    path = _write(tmp_path / "bad.jsonl", "{bad}\n{still-bad}\n")

    outcome = _outcome(path)

    assert outcome.chunks == []
    assert outcome.disposition == "malformed"
    assert outcome.reason == "jsonl_no_valid_records"
    assert outcome.records_seen == 2
    assert outcome.malformed_records == 2
