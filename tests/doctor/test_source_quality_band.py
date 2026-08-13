"""Doctor source-quality shape-detection band arm.

`_check_source_quality` surfaces sources whose chunks carry a low-confidence
detection verdict (`parser_trace.band` in LOW/ABSTAIN) as a WARN — the durable
operator-facing mirror of the index-time loud log.
"""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from daecore.parsers.builtin import MAX_SECTION_CHARS

_LONG = "sufficiently long chunk content that clears the fifty character short floor easily"
_OVERSIZED = "x" * (MAX_SECTION_CHARS + 1)  # one char past the body-split threshold


def _make_index(tmp_path, rows):
    """rows: (source, source_path, content, metadata_dict | None[, content_types[, section_path]]).

    `content_types` (optional 5th element) is a JSON-string facet set (the facet
    routing authority) or None for an unstamped chunk. `section_path` (optional
    6th element) carries the parser's `_split_long_body` suffix when present.
    Returns db path.
    """
    from daecore import storage

    db = tmp_path / "index.db"
    conn = storage.open_db(str(db))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "id TEXT PRIMARY KEY, source TEXT, source_path TEXT, "
            "content TEXT, metadata TEXT, content_types TEXT, "
            "section_path TEXT, workspace_id TEXT)"
        )
        for i, row in enumerate(rows):
            source, sp, content, meta = row[:4]
            content_types = row[4] if len(row) > 4 else None
            section_path = row[5] if len(row) > 5 else None
            conn.execute(
                "INSERT INTO chunks "
                "(id, source, source_path, content, metadata, content_types, section_path) "
                "VALUES (?,?,?,?,?,?,?)",
                (f"c{i}", source, sp, content,
                 json.dumps(meta) if meta else None, content_types, section_path),
            )
        conn.commit()
    finally:
        conn.close()
    return db


def _cfg(db, *names):
    # config_path is non-None so the declared-source arms treat this
    # fabricated config as an explicitly loaded toml (the check's fallback
    # target when no registered workspace declares its own daecore.toml).
    src = lambda n: type("Src", (), {"name": n})()  # noqa: E731
    return type("Cfg", (), {
        "index_path": str(db),
        "sources": [src(n) for n in names],
        "config_path": str(db.parent / "daecore.toml"),
    })()


def _check_with_declared_sources(config):
    """Run the declared-source arms through the authority-resolution seam."""
    from daecore.doctor import checks

    with patch(
        'daecore.doctor.checks.index._declared_workspace_configs',
        return_value=[(None, None, config)],
    ):
        return checks._check_source_quality(config)


def _abstain(shape="unknown"):
    return {"parser_trace": {"band": "ABSTAIN", "base_shape": shape}}


def test_abstain_band_warns(tmp_path):
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("docs", "docs/a.md", _LONG, None),
        ("docs", "docs/b.md", _LONG, None),
        ("mystery", "mystery/x.md", _LONG, _abstain()),
        ("mystery", "mystery/x.md", _LONG, _abstain()),
    ])
    f = checks._check_source_quality(_cfg(db, "docs", "mystery"))
    assert f.status == "WARN"
    assert "low-confidence shape detection" in f.message
    assert "mystery" in f.message  # a short list stays inline
    # one distinct source_path abstained, even though it has 2 chunks
    assert "mystery (1 file)" in f.message


def test_many_abstaining_sources_summarize_to_counts(tmp_path):
    # A long flagged-source list collapses to counts on the default screen —
    # the full enumeration rides on `detail` for --verbose / --json. Without
    # this, one broad workspace turns the finding into a wall of names that
    # buries every other doctor row.
    from daecore.doctor import checks

    names = [f"stray{i:02d}" for i in range(8)]
    rows = [("docs", "docs/a.md", _LONG, None)]
    for n in names:
        rows.append((n, f"{n}/x.md", _LONG, _abstain()))
    db = _make_index(tmp_path, rows)
    f = checks._check_source_quality(_cfg(db, "docs", *names))
    assert f.status == "WARN"
    assert "low-confidence shape detection in 8 source(s) / 8 file(s)" in f.message
    assert "stray00" not in f.message
    assert f.detail is not None
    assert "stray00 (1 file)" in f.detail
    assert "stray07 (1 file)" in f.detail


def test_low_band_also_warns(tmp_path):
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("docs", "docs/a.md", _LONG, None),
        ("docs", "docs/b.md", _LONG, None),
        ("weird", "weird/p.md", _LONG, {"parser_trace": {"band": "LOW", "base_shape": "sections"}}),
        ("weird", "weird/q.md", _LONG, {"parser_trace": {"band": "LOW", "base_shape": "sections"}}),
    ])
    f = checks._check_source_quality(_cfg(db, "docs", "weird"))
    assert f.status == "WARN"
    assert "low-confidence shape detection" in f.message
    assert "weird (2 files)" in f.message  # two distinct paths


def test_confident_only_is_ok(tmp_path):
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("docs", "docs/a.md", _LONG, {"parser_trace": {"band": "CONFIDENT", "base_shape": "sections"}}),
        ("docs", "docs/b.md", _LONG, {"parser_trace": {"band": "CONFIDENT", "base_shape": "sections"}}),
    ])
    f = checks._check_source_quality(_cfg(db, "docs"))
    assert f.status == "OK"
    assert "low-confidence" not in f.message


def test_pinned_parser_chunks_without_metadata_dont_trip_arm(tmp_path):
    # NULL metadata (named-parser chunks) → json_extract NULL → excluded.
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("legacy", "legacy/a.md", _LONG, None),
        ("legacy", "legacy/b.md", _LONG, None),
    ])
    f = checks._check_source_quality(_cfg(db, "legacy"))
    assert f.status == "OK"


def test_facet_suppressed_source_with_unstamped_chunks_warns(tmp_path):
    # 'decisions' is facet-suppressed (its source tool is dropped in favor of
    # recall_decisions). Chunks with NULL content_types are unreachable via the
    # facet tool — surface them.
    db = _make_index(tmp_path, [
        ("decisions", "decisions/adr-1.md", _LONG, None, None),
        ("decisions", "decisions/adr-2.md", _LONG, None, None),
    ])
    f = _check_with_declared_sources(_cfg(db, "decisions"))
    assert f.status == "WARN"
    assert "facet-suppressed" in f.message
    assert "decisions" in f.message


def test_facet_suppressed_source_stamped_is_ok(tmp_path):
    # Same facet-suppressed source, but chunks carry a content_types facet set →
    # reachable via recall_decisions → not flagged.
    db = _make_index(tmp_path, [
        ("decisions", "decisions/adr-1.md", _LONG, None, '["decision"]'),
        ("decisions", "decisions/adr-2.md", _LONG, None, '["decision"]'),
    ])
    f = _check_with_declared_sources(_cfg(db, "decisions"))
    assert f.status == "OK"
    assert "facet-suppressed" not in f.message


def test_non_suppressed_source_with_null_content_types_not_flagged(tmp_path):
    # A normal source keeps its own recall_<name> tool, so NULL content_types is
    # NOT stranding — it must NOT be flagged by the facet-suppression arm.
    db = _make_index(tmp_path, [
        ("docs", "docs/a.md", _LONG, None, None),
        ("docs", "docs/b.md", _LONG, None, None),
    ])
    f = _check_with_declared_sources(_cfg(db, "docs"))
    assert f.status == "OK"
    assert "facet-suppressed" not in f.message


def test_oversized_unsplit_blob_warns(tmp_path):
    # A bullet longer than MAX_SECTION_CHARS whose section_path carries no
    # split-suffix is an unsplit blob (the bullet/jsonl paths don't run through
    # `_split_long_body`); it truncates at the embedder window.
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("ops_log", "ops_log/a.md", _OVERSIZED, None, None, "## 2026-01-01 — Outage :: Issue"),
        ("ops_log", "ops_log/a.md", _LONG, None, None, "## 2026-01-01 — Outage :: Fix"),
    ])
    f = checks._check_source_quality(_cfg(db, "ops_log"))
    assert f.status == "WARN"
    assert "oversized-unsplit" in f.message
    assert "ops_log" in f.message


@pytest.mark.parametrize("suffix", ["part 1/2", "passage 1/2", "token geometry 1/2"])
def test_split_chunk_is_not_flagged_as_blob(tmp_path, suffix):
    # Geometry-stamped oversized chunks are known bounded continuations.
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("docs", "docs/a.md", _OVERSIZED, None, None, f"## Big section ({suffix})"),
        ("docs", "docs/a.md", _OVERSIZED, None, None, f"## Big section ({suffix})"),
    ])
    f = checks._check_source_quality(_cfg(db, "docs"))
    assert f.status == "OK"
    assert "oversized" not in f.message


def test_under_threshold_oversized_is_ok(tmp_path):
    # 1 oversized chunk out of 20 (5%) is below the 10% WARN threshold.
    from daecore.doctor import checks

    rows = [("bulk", "bulk/a.md", _LONG, None, None, f"## entry {i}") for i in range(19)]
    rows.append(("bulk", "bulk/a.md", _OVERSIZED, None, None, "## giant entry"))
    db = _make_index(tmp_path, rows)
    f = checks._check_source_quality(_cfg(db, "bulk"))
    assert f.status == "OK"
    assert "oversized" not in f.message


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Run every test in this module under the registered doctor-fix
    capability; direct check/remediation calls reach guarded writers that
    refuse without an admitted operation."""
    yield
