from __future__ import annotations

from dataclasses import dataclass

import pytest

from daecore.chunking.counter import CompositeTotalTokenCounter
from daecore.chunking.geometry import HybridChunkGeometry, split_structured_text_to_token_limit
from daecore.chunking.structural import split_long_body


@dataclass(frozen=True)
class _CharacterCounter:
    identity: str = "character-counter-v1"

    def count_total(self, text: str) -> int:
        return len(text)


def _projected_chunk(*, content: str, source_path: str) -> dict[str, object]:
    return {
        "atom_identity": "a" * 64,
        "content": content,
        "content_blob_id": "b" * 64,
        "content_revision_id": "c" * 64,
        "content_type": "mechanism",
        "content_types": ["mechanism"],
        "updated_at": "2026-08-05T00:00:00Z",
        "origin": "discovered",
        "origin_subtype": "convention",
        "passage_content_hash": "d" * 64,
        "qrel_target_id": "e" * 64,
        "revision_occurrence_id": "f" * 64,
        "source": "docs",
        "source_path": source_path,
        "source_uid": "1" * 64,
        "workspace_id": "workspace-a",
    }


def test_canonical_geometry_bounds_structured_shapes_but_preserves_markdown() -> None:
    """A global token split would destroy the selected Markdown-parent contract."""

    geometry = HybridChunkGeometry(
        counter=_CharacterCounter(),
        max_total_tokens=8,
    )

    structured = geometry.canonicalize([{"content": "abcdefghijk", "source_path": "data/rows.txt"}])
    markdown = geometry.canonicalize([{"content": "abcdefghijk", "source_path": "docs/guide.md"}])

    assert [row["content"] for row in structured] == ["abcdefgh", "ijk"]
    assert [row["content"] for row in markdown] == ["abcdefghijk"]


@pytest.mark.parametrize('stage', ['canonicalize', 'project'])
@pytest.mark.parametrize('offset', [None, False, True, '', '3', 0.0, 1.5, [], {}, -1, 100])
def test_geometry_rejects_invalid_header_boundaries_before_splitting(stage, offset):
    geometry = HybridChunkGeometry(counter=_CharacterCounter(), max_total_tokens=8)
    chunk = _projected_chunk(content='Header\n\nBody words.', source_path='guide.txt')
    chunk['header_length'] = offset
    with pytest.raises(ValueError, match='header length'):
        getattr(geometry, stage)([chunk])


@pytest.mark.parametrize('stage', ['canonicalize', 'project'])
@pytest.mark.parametrize(('content', 'header_length', 'limit', 'expected_bodies'), [
    ('HEADsameHEADbody', 4, 8, ['same', 'HEADbody']),
    ('LONGHEADERbody', 10, 8, ['', 'body']),
    # A cut ends between words when the cut word fits in a piece of its own.
    ('🧭Title\n\n🧭Title is body', 8, 8, ['', '🧭Title ', 'is body']),
])
def test_exact_cuts_keep_partial_headers_and_never_hide_repeated_body_words(
    stage, content, header_length, limit, expected_bodies,
):
    geometry = HybridChunkGeometry(counter=_CharacterCounter(), max_total_tokens=limit)
    chunk = _projected_chunk(content=content, source_path='guide.txt')
    chunk['header_length'] = header_length
    result = getattr(geometry, stage)([chunk])
    rows = result if stage == 'canonicalize' else result.passages
    assert [row['content'][row['header_length']:] for row in rows] == expected_bodies
    assert ''.join(row['content'] for row in rows) == content


_WORDS = [f'w{index:05d}' for index in range(3000)]


def _fragments(pieces, words=frozenset(_WORDS)):
    """The parts of ``pieces`` that are not whole source words: a piece began or ended inside one."""
    return sorted({token for piece in pieces for token in piece.split() if token not in words})


@pytest.mark.parametrize('shape', ['no sentence end', 'one long line'])
def test_no_piece_starts_or_ends_inside_a_word(shape):
    from daecore.chunking.structural import TextPart, split_body_parts

    if shape == 'one long line':
        # Longer than a section: cut into labeled segments, each ending after a space.
        body = ' '.join(_WORDS)
    else:
        # Lines shorter than a section, but no sentence end or line break near any cut.
        body = '\n'.join(' '.join(_WORDS[start:start + 700]) for start in range(0, len(_WORDS), 700))
    pieces = [part.text.split('\n', 1)[1] if part.text.startswith('line ') else part.text
              for part in split_body_parts(TextPart(body))]

    assert len(pieces) > 1
    assert _fragments(pieces) == []
    assert set(' '.join(pieces).split()) == set(_WORDS), 'every word kept'


def test_the_last_resort_cut_ends_between_words():
    geometry = HybridChunkGeometry(counter=_CharacterCounter(), max_total_tokens=40)
    chunk = _projected_chunk(content=' '.join(_WORDS[:40]), source_path='notes.txt')

    pieces = [str(row['content']) for row in geometry.project([chunk]).passages]

    assert len(pieces) > 1
    assert _fragments(pieces) == []
    assert ''.join(pieces) == chunk['content'], 'the pieces still make up the text'


def test_a_word_longer_than_a_piece_is_cut_where_the_piece_ends():
    geometry = HybridChunkGeometry(counter=_CharacterCounter(), max_total_tokens=40)
    content = 'short ' + 'x' * 100
    chunk = _projected_chunk(content=content, source_path='notes.txt')

    pieces = [str(row['content']) for row in geometry.project([chunk]).passages]

    # Ending before the long word would only add a piece without it.
    assert pieces[0].startswith('short x') and ''.join(pieces) == content


def test_words_joined_by_any_unicode_space_are_never_cut():
    from daecore.chunking.structural import TextPart, split_body_parts

    body = '\u00a0'.join(_WORDS[:1000]) + '\u2003' + '\u202f'.join(_WORDS[1000:2000])
    pieces = [part.text.split('\n', 1)[1] for part in split_body_parts(TextPart(body))]

    assert len(pieces) > 1 and _fragments(pieces) == []


def test_a_long_line_cut_between_words_settles_on_a_segment_count():
    from daecore.chunking.structural import TextPart, split_body_parts

    # Cut between words, these lengths make the count of segments alternate as the label's width changes.
    body = ' '.join('x' * size for size in (11965, 5981, 6011, 5972, 5993, 5987))
    parts = split_body_parts(TextPart(body))

    assert ''.join(part.text.split('\n', 1)[1] for part in parts) == body
    assert all(len(part.text) <= 6000 for part in parts)


@pytest.mark.parametrize('shape', ['header', 'spaces'])
def test_a_cut_never_leaves_a_piece_only_its_header_or_spaces(shape):
    from daecore.chunking.structural import TextPart, split_body_parts

    if shape == 'header':
        geometry = HybridChunkGeometry(counter=_CharacterCounter(), max_total_tokens=40)
        chunk = _projected_chunk(content='Title\n\n' + 'x' * 35, source_path='notes.txt')
        chunk['header_length'] = 7
        bodies = [str(row['content'])[int(row['header_length']):] for row in geometry.project([chunk]).passages]
    else:
        bodies = [part.text.split('\n', 1)[1] for part in split_body_parts(TextPart(' ' * 200 + 'x' * 5900))]

    assert len(bodies) > 1 and all(body.strip() for body in bodies), bodies


def test_cutting_a_long_line_between_words_is_charged_to_the_parse_budget():
    from daecore import input_budget
    from daecore.chunking.structural import TextPart, split_body_parts

    with input_budget.parsing_budget('notes.md') as budget, pytest.raises(input_budget.DocumentLimitExceeded):
        # Enough work for the scan that finds the line, not for cutting it too.
        budget.work = 5000
        split_body_parts(TextPart('word ' * 1000), max_chars=600)


class _MergingCounter:
    """A tokenizer that reads `one tw` as one token, so a shorter prefix can count more."""

    identity = 'merging'

    def count_total(self, text: str) -> int:
        return 1 + len(text) - 6 if text.startswith('one tw') else len(text)


def test_a_cut_moved_back_to_a_space_still_fits_the_token_limit():
    counter = _MergingCounter()

    pieces = split_structured_text_to_token_limit('one twox abc', counter=counter, max_total_tokens=1)

    assert ''.join(pieces) == 'one twox abc'
    assert all(counter.count_total(piece) <= 1 for piece in pieces), pieces


def test_overlapping_structural_cuts_track_even_header_only_fragments():
    frame = 'Guide\n\n## Heading\n\n'
    body = 'Actual body sentence with real facts.\n' * 10
    geometry = HybridChunkGeometry(counter=_CharacterCounter(), max_total_tokens=128)
    chunk = _projected_chunk(content=frame + body, source_path='guide.md')
    chunk['header_length'] = len(frame)
    result = geometry.project([chunk])
    assert len(result.passages) > 3
    assert [row['content'][row['header_length']:] for row in result.passages[:3]] == ['', '', '']
    bodies = [row['content'][row['header_length']:] for row in result.passages]
    assert any('Actual body sentence' in part for part in bodies)
    assert all('Heading' not in part and 'Guide' not in part for part in bodies)
    assert result.overflow_parents[0]['header_length'] == len(frame)


@pytest.mark.parametrize('shape', ['line', 'fence', 'table'])
def test_structural_rendering_transports_header_coordinates(shape):
    from daecore.chunking.structural import TextPart, split_body_parts

    prefix = 'HEADER ' * 20
    body = '§BODY has real words. ' * 20
    if shape == 'fence':
        prefix = '```text\n' + prefix + '\n'
        text = prefix + body + '\n```'
    elif shape == 'table':
        prefix = '| name | value |\n| --- | --- |\n| ' + prefix
        text = prefix + body + ' | end |\n'
    else:
        text = prefix + body
    parts = split_body_parts(TextPart(text, len(prefix)), max_chars=180)
    assert len(parts) > 1
    assert all(0 <= part.header_length <= len(part.text) <= 180 for part in parts)
    assert ''.join(part.text[part.header_length:] for part in parts).count('§') == 20
    assert all('§' not in part.text[:part.header_length] for part in parts)
    assert any(part.header_length for part in parts)


@pytest.mark.parametrize("suffix", ["json", "jsonl", "ndjson", "csv"])
def test_canonical_geometry_drops_detached_parser_frames(suffix: str) -> None:
    """Generated record labels must not become standalone searchable rows."""

    geometry = HybridChunkGeometry(
        counter=_CharacterCounter(),
        max_total_tokens=80,
    )
    if suffix == "json":
        content = "/payload: " + ("x" * 180) + "\nsegment: 1/2"
    else:
        content = (
            "record: 1\nsegment: 1/2\nfield payload segment 1/2\n"
            + "payload: "
            + ("x" * 180)
        )

    rows = geometry.canonicalize(
        [{"content": content, "source_path": f"data/rows.{suffix}"}]
    )

    assert rows
    assert all("x" in str(row["content"]) for row in rows)
    assert sum(str(row["content"]).count("x") for row in rows) == 180
    assert all(len(str(row["content"])) <= 80 for row in rows)


def test_overflow_parent_projects_to_lossless_bounded_children() -> None:
    """Dropping the tail or storing only an oversized parent would break model parity."""

    geometry = HybridChunkGeometry(
        counter=_CharacterCounter(),
        max_total_tokens=8,
    )
    parent = _projected_chunk(
        content="abcdefghijk",
        source_path="docs/guide.md",
    )

    projected = geometry.project([parent])

    assert len(projected.overflow_parents) == 1
    assert projected.overflow_parents[0]["content"] == "abcdefghijk"
    assert [row["content"] for row in projected.passages] == ["abcdefgh", "ijk"]
    assert "".join(str(row["content"]) for row in projected.passages) == parent["content"]
    assert {row["passage_count"] for row in projected.passages} == {2}
    assert [row["passage_ordinal"] for row in projected.passages] == [0, 1]
    assert len({row["parent_id"] for row in projected.passages}) == 1
    assert all(geometry.counter.count_total(str(row["content"])) <= 8 for row in projected.passages)


def test_fitting_parent_remains_one_searchable_row_without_duplicate_storage() -> None:
    """Writing a second parent row for every fitting chunk would double corpus storage."""

    geometry = HybridChunkGeometry(
        counter=_CharacterCounter(),
        max_total_tokens=8,
    )
    parent = _projected_chunk(content="short", source_path="docs/guide.md")

    projected = geometry.project([parent])

    assert projected.overflow_parents == []
    assert len(projected.passages) == 1
    assert projected.passages[0]["content"] == "short"
    assert projected.passages[0]["parent_id"] == projected.passages[0]["id"]
    assert projected.passages[0]["parent_qrel_target_id"] == "e" * 64


def test_projection_rejects_a_counter_that_cannot_fit_one_character() -> None:
    """An impossible tokenizer envelope must fail instead of looping or losing bytes."""

    class _ImpossibleCounter:
        identity = "impossible"

        @staticmethod
        def count_total(_text: str) -> int:
            return 2

    geometry = HybridChunkGeometry(counter=_ImpossibleCounter(), max_total_tokens=1)

    with pytest.raises(ValueError, match="one character"):
        geometry.project([_projected_chunk(content="x", source_path="docs/guide.md")])


def test_small_structural_budget_keeps_overlap_bounded() -> None:
    text = "x" * 6000

    parts = split_long_body(text, max_chars=64)

    assert len(parts) < 150
    assert all(len(part) <= 64 for part in parts)
    assert sum(map(len, parts)) < len(text) * 1.6


@pytest.mark.parametrize(
    ("body", "label"),
    [
        ("| " + ("heading | " * 20) + "\n| " + ("--- | " * 20), "table"),
        ("```" + ("language" * 20) + "\nbody\n```", "fence frame"),
    ],
)
def test_structural_frame_that_cannot_repeat_falls_back_to_bounded_text(
    body: str,
    label: str,
) -> None:
    parts = split_long_body(body, max_chars=80)

    assert len(parts) > 1
    assert all(len(part) <= 80 for part in parts)
    assert all(part.startswith(f"{label} segment ") for part in parts)
    assert "".join(part.split("\n", 1)[1] for part in parts) == body


def test_structural_convergence_uses_real_tokenizer_counts(tmp_path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    tokenizer = Tokenizer(
        WordLevel(
            vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "value": 3},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    counter = CompositeTotalTokenCounter.from_files({"retrieval": path})
    table = "| value |\n| --- |\n" + "\n".join("| value value |" for _ in range(40))

    parts = split_structured_text_to_token_limit(
        table,
        counter=counter,
        max_total_tokens=32,
    )

    assert len(parts) > 1
    assert all(counter.count_total(part) <= 32 for part in parts)
    assert all("| value |" in part and "| --- |" in part for part in parts)


def test_unpiped_gfm_table_repeats_header_and_separator() -> None:
    table = "name | value\n---- | -----\n" + "\n".join(
        f"item-{index} | {'x' * 24}" for index in range(8)
    )

    parts = split_long_body(table, max_chars=170)

    assert len(parts) > 1
    assert all(len(part) <= 170 for part in parts)
    assert all("name | value" in part and "---- | -----" in part for part in parts)


def test_blockquoted_fence_children_keep_the_quote_and_balanced_fence() -> None:
    body = "> ```python\n" + "\n".join(
        f"> value_{index} = '{'x' * 20}'" for index in range(8)
    ) + "\n> ```"

    parts = split_long_body(body, max_chars=170)

    assert len(parts) > 1
    assert all(len(part) <= 170 for part in parts)
    assert all("> ```python" in part and part.endswith("> ```") for part in parts)
    assert all(
        line.startswith("> ")
        for part in parts
        for line in part.splitlines()
        if not line.startswith("<!--")
    )


def test_fenced_parent_children_each_keep_a_balanced_local_frame() -> None:
    """A raw token cut through a fence would index corrupt code fragments."""

    geometry = HybridChunkGeometry(
        counter=_CharacterCounter(),
        max_total_tokens=170,
    )
    parent = _projected_chunk(
        content="```text\n" + ("x" * 180) + "\n```",
        source_path="docs/guide.md",
    )

    projected = geometry.project([parent])

    assert len(projected.passages) > 1
    assert all("```text\n" in str(row["content"]) for row in projected.passages)
    assert all(str(row["content"]).endswith("```") for row in projected.passages)
    assert all("fence segment" in str(row["content"]) for row in projected.passages)
    assert all(
        geometry.counter.count_total(str(row["content"])) <= 170
        for row in projected.passages
    )
    assert (
        sum(str(row["content"]).count("x") for row in projected.passages)
        - len(projected.passages)
        == 180
    )


def test_duplicate_overflow_atoms_keep_distinct_parent_and_child_ids() -> None:
    geometry = HybridChunkGeometry(
        counter=_CharacterCounter(),
        max_total_tokens=80,
    )
    first = _projected_chunk(content="same " * 80, source_path="docs/guide.md")
    second = dict(first, atom_identity="2" * 64, qrel_target_id="3" * 64)

    projected = geometry.project([first, second])

    assert len(projected.overflow_parents) == 2
    assert len({row["id"] for row in projected.overflow_parents}) == 2
    assert len({row["id"] for row in projected.passages}) == len(projected.passages)


def test_duplicate_fitting_atoms_keep_distinct_parent_ids() -> None:
    geometry = HybridChunkGeometry(
        counter=_CharacterCounter(),
        max_total_tokens=80,
    )
    first = _projected_chunk(content="same", source_path="docs/guide.md")
    second = dict(first, atom_identity="2" * 64, qrel_target_id="3" * 64)

    projected = geometry.project([first, second])

    assert projected.overflow_parents == []
    assert len(projected.passages) == 2
    assert len({row["parent_id"] for row in projected.passages}) == 2
    assert all(row["parent_id"] == row["id"] for row in projected.passages)
