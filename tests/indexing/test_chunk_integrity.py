"""Adversarial final-envelope contracts for the canonical text chunker."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from daecore.chunking.structural import MAX_SECTION_CHARS
from daecore.parsers import builtin


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8", newline="")
    return path


def _parse_markdown(tmp_path: Path, content: str, name: str = "fixture.md"):
    path = _write(tmp_path / name, content)
    return builtin.parse_sections(path, "fixtures", {}, tmp_path)


def _assert_bounded(chunks) -> None:
    assert chunks
    assert all(
        len(chunk["content"]) <= MAX_SECTION_CHARS for chunk in chunks
    )


def _table_data_rows(content: str) -> list[str]:
    return [
        line
        for line in content.splitlines()
        if line.startswith("| row-")
    ]


def _ordered_segment_payload(
    chunks,
    pattern: str,
    *,
    index_group: int = 1,
    total_group: int = 2,
    payload_group: int = 3,
) -> str:
    matches = [
        match
        for chunk in chunks
        for match in re.finditer(pattern, chunk["content"])
    ]
    assert matches
    totals = {int(match.group(total_group)) for match in matches}
    assert len(totals) == 1
    total = totals.pop()
    by_index = {
        int(match.group(index_group)): match.group(payload_group)
        for match in matches
    }
    assert len(by_index) == len(matches) == total
    assert sorted(by_index) == list(range(1, total + 1))
    return "".join(by_index[index] for index in range(1, total + 1))


def test_eof_table_continuations_repeat_header_without_orphan_rows(tmp_path):
    header = "| key | detail |"
    separator = "| --- | --- |"
    rows = [f"| row-{index:03d} | {'value ' * 22}{index:03d} |" for index in range(90)]
    source = "# Table Guide\n\n## Inventory\n\n" + "\n".join(
        [header, separator, *rows]
    )

    first = _parse_markdown(tmp_path, source)
    second = _parse_markdown(tmp_path, source)

    assert first == second
    _assert_bounded(first)
    table_chunks = [chunk for chunk in first if header in chunk["content"]]
    assert len(table_chunks) > 1
    assert all(separator in chunk["content"] for chunk in table_chunks)
    assert all(
        chunk["content"].index(header) < chunk["content"].index(separator)
        for chunk in table_chunks
    )
    emitted_rows = [row for chunk in table_chunks for row in _table_data_rows(chunk["content"])]
    assert emitted_rows == rows


def test_table_followed_by_prose_is_bounded_and_preserves_the_suffix(tmp_path):
    header = "| key | detail |"
    separator = "| --- | --- |"
    rows = [f"| row-{index:03d} | {'payload ' * 28}{index:03d} |" for index in range(70)]
    source = (
        "# Table Guide\n\n## Inventory\n\n"
        + "\n".join([header, separator, *rows])
        + "\n\nThe prose suffix remains reachable after the table."
    )

    chunks = _parse_markdown(tmp_path, source)

    _assert_bounded(chunks)
    assert sum("The prose suffix remains reachable" in c["content"] for c in chunks) == 1
    table_chunks = [chunk for chunk in chunks if header in chunk["content"]]
    assert len(table_chunks) > 1
    assert all(separator in chunk["content"] for chunk in table_chunks)


def test_single_giant_table_row_has_local_segment_identity(tmp_path):
    value = "HEAD-CELL " + ("dense-value " * 1_200) + "TAIL-CELL"
    source = (
        "# Table Guide\n\n## Inventory\n\n"
        "| key | detail |\n"
        "| --- | --- |\n"
        f"| row-001 | {value} |"
    )

    chunks = _parse_markdown(tmp_path, source)

    _assert_bounded(chunks)
    table_chunks = [chunk for chunk in chunks if "| key | detail |" in chunk["content"]]
    assert len(table_chunks) > 1
    assert all(
        re.search(r"table row 1 cell \d+ segment \d+/\d+", chunk["content"])
        for chunk in table_chunks
    )
    assert sum("HEAD-CELL" in chunk["content"] for chunk in table_chunks) == 1
    assert sum("TAIL-CELL" in chunk["content"] for chunk in table_chunks) == 1
    detail_matches = [
        match
        for chunk in table_chunks
        for match in re.finditer(
            r"<!-- table row 1 cell 2 segment (\d+)/(\d+) -->\n([^\n]+)",
            chunk["content"],
        )
    ]
    assert detail_matches
    total = int(detail_matches[0].group(2))
    # The value holds no pipe or code span, so each rendered row is exactly
    # `| key | segment |`; continuation rows leave the key cell empty.
    detail_parts = {
        int(match.group(1)): re.fullmatch(r"\|[^|]*\| (.*) \|", match.group(3)).group(1)
        for match in detail_matches
    }
    assert len(detail_parts) == len(detail_matches) == total
    assert "".join(detail_parts[index] for index in range(1, total + 1)) == value


@pytest.mark.parametrize("marker", ["```", "~~~~"])
def test_giant_fence_continuations_reopen_and_close_original_marker(tmp_path, marker):
    lines = [f"operation_{index}({'payload ' * 18})" for index in range(110)]
    source = (
        "# Fence Guide\n\n## Example\n\n"
        f"{marker}python\n"
        + "\n".join(lines)
        + f"\n{marker}\n"
    )

    chunks = _parse_markdown(tmp_path, source)

    _assert_bounded(chunks)
    fence_chunks = [chunk for chunk in chunks if f"{marker}python" in chunk["content"]]
    assert len(fence_chunks) > 1
    assert all(chunk["content"].count(marker) == 2 for chunk in fence_chunks)
    assert all("fence segment" in chunk["content"] for chunk in fence_chunks)
    rendered = "\n".join(chunk["content"] for chunk in fence_chunks)
    positions = [rendered.index(line) for line in lines]
    assert positions == sorted(positions)
    assert all(rendered.count(line) == 1 for line in lines)


def test_single_giant_fence_line_preserves_every_source_character(tmp_path):
    payload = "HEAD-FENCE-LINE " + ("x" * 20_000) + " TAIL-FENCE-LINE"
    source = f"# Fence Guide\n\n## Example\n\n```text\n{payload}\n```\n"

    chunks = _parse_markdown(tmp_path, source)

    _assert_bounded(chunks)
    fence_chunks = [chunk for chunk in chunks if "```text" in chunk["content"]]
    assert len(fence_chunks) > 1
    restored = _ordered_segment_payload(
        fence_chunks,
        r"fence line 1 segment (\d+)/(\d+)\n([^\n]*)",
    )
    assert restored == payload


def test_unterminated_fence_recovers_after_one_bounded_balanced_span(tmp_path):
    payload_lines = [f"line_{index} = {'x' * 100}" for index in range(220)]
    payload_lines.append("## Recovered Heading")
    payload_lines.append("Recovered body remains searchable.")
    source = "# Fence Guide\n\n## Example\n\n```python\n" + "\n".join(
        payload_lines
    )

    chunks = _parse_markdown(tmp_path, source)

    _assert_bounded(chunks)
    assert len(chunks) > 1
    fence_counts = [chunk["content"].count("```") for chunk in chunks]
    assert 2 in fence_counts
    assert all(count in (0, 2) for count in fence_counts)
    assert "## Recovered Heading" in {
        chunk.get("section_path") for chunk in chunks
    }
    rendered = "\n".join(chunk["content"] for chunk in chunks)
    assert all(line in rendered for line in payload_lines)


def test_single_hundred_thousand_character_line_has_segment_identity(tmp_path):
    source = "HEAD-LINE-" + ("payload " * 14_000) + "TAIL-LINE"
    path = _write(tmp_path / "huge.txt", source)

    first = builtin.parse_plaintext_blocks(path, "fixtures", {}, tmp_path)
    second = builtin.parse_plaintext_blocks(path, "fixtures", {}, tmp_path)

    assert first == second
    _assert_bounded(first)
    assert len(first) > 10
    assert all(re.search(r"line 1 segment \d+/\d+", c["content"]) for c in first)
    assert sum("HEAD-LINE" in c["content"] for c in first) == 1
    assert sum("TAIL-LINE" in c["content"] for c in first) == 1
    restored = _ordered_segment_payload(
        first,
        r"line 1 segment (\d+)/(\d+)\n([^\n]*)",
    )
    assert restored == source


def test_multiple_giant_lines_keep_distinct_source_line_identity(tmp_path):
    first_line = "HEAD-FIRST " + ("alpha " * 2_000) + "TAIL-FIRST"
    second_line = "HEAD-SECOND " + ("beta " * 2_000) + "TAIL-SECOND"
    source = f"{first_line}\n{second_line}"
    path = _write(tmp_path / "two-lines.txt", source)

    chunks = builtin.parse_plaintext_blocks(path, "fixtures", {}, tmp_path)

    _assert_bounded(chunks)
    assert _ordered_segment_payload(
        chunks,
        r"line 1 segment (\d+)/(\d+)\n([^\n]*)",
    ) == first_line
    assert _ordered_segment_payload(
        chunks,
        r"line 2 segment (\d+)/(\d+)\n([^\n]*)",
    ) == second_line


def test_title_and_breadcrumb_are_counted_before_body_split(tmp_path):
    title = "T" * 240
    heading = "H" * 240
    body = "HEAD-BODY " + ("body sentence. " * 390) + "TAIL-BODY"
    assert len(body) < MAX_SECTION_CHARS
    source = f"# {title}\n\n## {heading}\n\n{body}\n"

    chunks = _parse_markdown(tmp_path, source)

    _assert_bounded(chunks)
    section_chunks = [
        chunk for chunk in chunks
        if (chunk.get("section_path") or "").startswith(f"## {heading}")
    ]
    assert len(section_chunks) > 1
    assert all(title in chunk["content"] for chunk in section_chunks)
    assert all(f"## {heading}" in chunk["content"] for chunk in section_chunks)
    rendered = "\n".join(chunk["content"] for chunk in section_chunks)
    assert "HEAD-BODY" in rendered
    assert "TAIL-BODY" in rendered


def test_structured_continuations_expose_record_pointer_and_segment_identity(tmp_path):
    giant = "HEAD-STRUCTURED " + ("payload " * 2_000) + "TAIL-STRUCTURED"
    csv_path = _write(
        tmp_path / "giant.csv",
        f'id,detail,status\nA-17,"{giant}",open\n',
    )
    json_path = _write(
        tmp_path / "giant.json",
        json.dumps({"record": {"detail": giant}}),
    )
    jsonl_path = _write(
        tmp_path / "giant.jsonl",
        json.dumps({"id": "A-17", "detail": giant}) + "\n",
    )

    csv_chunks = builtin.parse_csv_records_outcome(csv_path, "fixtures", {}, tmp_path).chunks
    json_chunks = builtin.parse_json_document_outcome(json_path, "fixtures", {}, tmp_path).chunks
    jsonl_chunks = builtin.parse_jsonl_records_outcome(jsonl_path, "fixtures", {}, tmp_path).chunks

    for chunks in (csv_chunks, json_chunks, jsonl_chunks):
        _assert_bounded(chunks)
        assert len(chunks) > 1
        assert all(re.search(r"segment[: ]+\d+/\d+", c["content"]) for c in chunks)
    assert all("row: 1" in chunk["content"] for chunk in csv_chunks)
    assert all("detail" in chunk["content"] for chunk in csv_chunks)
    assert all("/record/detail:" in chunk["content"] for chunk in json_chunks)
    assert all("record: 1" in chunk["content"] for chunk in jsonl_chunks)
    assert _ordered_segment_payload(
        csv_chunks,
        r"field detail segment (\d+)/(\d+)\ndetail: ([^\n]*)",
    ) == giant
    assert _ordered_segment_payload(
        json_chunks,
        r"/record/detail: ([^\n]*)\nsegment: (\d+)/(\d+)",
        index_group=2,
        total_group=3,
        payload_group=1,
    ) == giant
    assert _ordered_segment_payload(
        jsonl_chunks,
        r"field detail segment (\d+)/(\d+)\ndetail: ([^\n]*)",
    ) == giant


def test_jsonl_multiple_giant_fields_keep_distinct_field_identity(tmp_path):
    alpha = "HEAD-ALPHA " + ("alpha " * 1_500) + "TAIL-ALPHA"
    beta = "HEAD-BETA " + ("beta " * 1_700) + "TAIL-BETA"
    path = _write(
        tmp_path / "multi-giant.jsonl",
        json.dumps({"id": "A-17", "alpha": alpha, "beta": beta}) + "\n",
    )

    chunks = builtin.parse_jsonl_records_outcome(path, "fixtures", {}, tmp_path).chunks

    _assert_bounded(chunks)
    assert all("record: 1" in chunk["content"] for chunk in chunks)
    assert _ordered_segment_payload(
        chunks,
        r"field alpha segment (\d+)/(\d+)\nalpha: ([^\n]*)",
    ) == alpha
    assert _ordered_segment_payload(
        chunks,
        r"field beta segment (\d+)/(\d+)\nbeta: ([^\n]*)",
    ) == beta


def test_jsonl_giant_key_preserves_the_complete_record(tmp_path):
    key = "HEAD-KEY-" + ("k" * 8_000) + "-TAIL-KEY"
    flattened = f"{key}: retained-value"
    path = _write(
        tmp_path / "giant-key.jsonl",
        json.dumps({key: "retained-value"}) + "\n",
    )

    chunks = builtin.parse_jsonl_records_outcome(path, "fixtures", {}, tmp_path).chunks

    _assert_bounded(chunks)
    assert all("record: 1" in chunk["content"] for chunk in chunks)
    assert _ordered_segment_payload(
        chunks,
        r"field 1 segment (\d+)/(\d+)\n([^\n]*)",
    ) == flattened
