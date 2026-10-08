"""Persisted hash recipes shared by chunk geometry and index projection."""
from __future__ import annotations

import pytest

from daecore.chunk_identity import (
    canonical_json,
    normalize_content,
    passage_content_hash,
    sha256_text,
    stable_qrel_target_id,
)


def test_content_normalization_and_hash_recipe_preserve_written_bytes():
    assert normalize_content("  \ufeffA\r\nB\r  ") == "\ufeffA\nB"
    assert passage_content_hash("  abc\r\n ") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert passage_content_hash("  \ufeffCafé\r\n雪\r  ") == (
        "35d70fbdc80a9011ca675d5f418ef4696ed0b4b9ecbeed224593114ca092b1ca"
    )
    assert sha256_text("abc") == passage_content_hash("abc")
    assert canonical_json({"z": "é", "a": [1, None]}) == '{"a":[1,null],"z":"é"}'


@pytest.mark.parametrize(("extra", "expected"), [
    ({}, "732ac846936a6d7ae0c7940d6188984d73313f43fc6750240576a5503bb872f2"),
    ({"passage_ordinal": 0}, "655f9c9642e44391f224b3be0e94b3a4fd03d6ccfb20c8704edcfca034fabf3c"),
    ({"memory_id": "mem-1", "correction_revision_identity": "e" * 64},
     "2906d39437cca945d317bffda632be3177a8cd69aa4c28951e01d68ab7eacb25"),
])
def test_judgment_identities_keep_the_persisted_corpus_passage_and_memory_recipes(extra, expected):
    assert stable_qrel_target_id(
        source_uid="a" * 64, revision_occurrence_id="b" * 64,
        atom_identity="c" * 64, passage_hash="d" * 64, **extra,
    ) == expected


@pytest.mark.parametrize(("changed", "message"), [
    ({"source_uid": "z" * 64}, "source_uid must be a SHA-256 hex digest"),
    ({"revision_occurrence_id": ""}, "revision_occurrence_id must be a SHA-256 hex digest"),
    ({"atom_identity": "A" * 64}, "atom_identity must be a SHA-256 hex digest"),
    ({"passage_hash": "a" * 63}, "passage_hash must be a SHA-256 hex digest"),
    ({"correction_revision_identity": "e" * 64}, "corpus identity cannot carry a correction identity"),
    ({"passage_ordinal": -1}, "passage_ordinal must be non-negative"),
    ({"memory_id": "mem-1", "passage_ordinal": 0}, "memory identity cannot carry a passage ordinal"),
    ({"memory_id": "mem-1"}, "memory identity requires memory and correction identities"),
    ({"memory_id": " ", "correction_revision_identity": "e" * 64},
     "memory identity requires memory and correction identities"),
])
def test_judgment_identity_refusals_preserve_the_existing_errors(changed, message):
    arguments = dict(source_uid="a" * 64, revision_occurrence_id="b" * 64,
                     atom_identity="c" * 64, passage_hash="d" * 64)
    with pytest.raises(ValueError) as caught:
        stable_qrel_target_id(**(arguments | changed))
    assert str(caught.value) == message
