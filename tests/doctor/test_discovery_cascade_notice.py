"""Doctor discovery-cascade notice.

`_check_discovery_cascade_notice` surfaces a non-blocking, self-silencing
INFO when `[discovery] cascade` is defaulting AND has broadened a
workspace's indexed corpus beyond its declared `[[sources]]`. See the
check's own docstring in `daecore.doctor.checks` for the full detection
rationale (why `discovered_by` can't be queried back out of `chunks`, why
`memory_class = 'corpus'` is required in the WHERE clause, etc.).
"""
from __future__ import annotations


def _make_index(tmp_path, rows):
    """rows: (source, source_path, memory_class) tuples.

    Minimal ad-hoc `chunks` table carrying only the columns
    `_check_discovery_cascade_notice`'s query touches -- mirrors
    `test_source_quality_band.py`'s `_make_index` idiom for its sibling
    check. Returns the db path.
    """
    from daecore import storage

    db = tmp_path / "index.db"
    conn = storage.open_db(str(db))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "id TEXT PRIMARY KEY, source TEXT, source_path TEXT, memory_class TEXT)"
        )
        for i, (source, source_path, memory_class) in enumerate(rows):
            conn.execute(
                "INSERT INTO chunks (id, source, source_path, memory_class) "
                "VALUES (?, ?, ?, ?)",
                (f"c{i}", source, source_path, memory_class),
            )
        conn.commit()
    finally:
        conn.close()
    return db


def _cfg(db, *names, cascade_explicit=False):
    src = lambda n: type("Src", (), {"name": n})()  # noqa: E731
    discovery = type("Discovery", (), {"cascade_explicit": cascade_explicit})()
    return type("Cfg", (), {
        "index_path": str(db),
        "sources": [src(n) for n in names],
        "discovery": discovery,
    })()


def test_no_sources_declared_skips(tmp_path):
    # Toml-less / no-[[sources]] workspaces have nothing "deliberately
    # declared" to broaden beyond -- not applicable.
    from daecore.doctor import checks

    db = _make_index(tmp_path, [])
    f = checks._check_discovery_cascade_notice(_cfg(db))
    assert f.status == "SKIP"
    assert "no [[sources]] declared" in f.message


def test_no_index_skips(tmp_path):
    from daecore.doctor import checks

    missing_db = tmp_path / "index.db"  # never created -- p.exists() is False
    f = checks._check_discovery_cascade_notice(_cfg(missing_db, "docs"))
    assert f.status == "SKIP"
    assert "no index" in f.message


def test_cascade_explicit_silences_even_if_broadened(tmp_path):
    # The operator has already made an explicit [discovery] cascade choice
    # (either value) -- the notice must self-silence regardless of whether
    # the corpus was, in fact, broadened.
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("docs", "docs/a.md", "corpus"),
        ("scratch", "scratch/x.md", "corpus"),
    ])
    f = checks._check_discovery_cascade_notice(_cfg(db, "docs", cascade_explicit=True))
    assert f.status == "OK"
    assert "silenced" in f.message


def test_nothing_broadened_is_ok(tmp_path):
    # Every indexed chunk's source is a declared name -- cascade has not, in
    # fact, broadened anything, even though it is defaulting (not explicit).
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("docs", "docs/a.md", "corpus"),
        ("docs", "docs/b.md", "corpus"),
    ])
    f = checks._check_discovery_cascade_notice(_cfg(db, "docs"))
    assert f.status == "OK"
    assert "has not broadened" in f.message


def test_broadened_beyond_declared_fires_info(tmp_path):
    # Declared-sources-present + cascade-not-explicit + a non-declared
    # 'scratch' source with real corpus chunks -- all three firing
    # conditions hold. The message carries COUNTS only; the source names
    # ride on `detail` (a broad workspace can cascade into hundreds of
    # sources, and a name dump on the default screen buries every other
    # finding).
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("docs", "docs/a.md", "corpus"),
        ("scratch", "scratch/x.md", "corpus"),
        ("scratch", "scratch/y.md", "corpus"),
    ])
    f = checks._check_discovery_cascade_notice(_cfg(db, "docs"))
    assert f.status == "INFO"
    assert "Discovery cascade is on by default" in f.message
    assert "2 file" in f.message  # 2 distinct source_paths under 'scratch'
    assert "across 1 source" in f.message
    assert "scratch" not in f.message
    assert "[discovery] cascade = false" in f.message
    assert "[discovery] cascade = true" in f.message
    assert ".daecoreignore" in f.message
    assert f.detail is not None
    assert "scratch (2 files)" in f.detail


def test_broadened_many_sources_stays_one_line(tmp_path):
    # 40 cascade sources: the message must stay a counts-only line — never
    # an inline enumeration — while detail names every source with its
    # file count.
    from daecore.doctor import checks

    rows = [("docs", "docs/a.md", "corpus")]
    for i in range(40):
        rows.append((f"stray_{i:02d}", f"stray_{i:02d}/f.md", "corpus"))
    db = _make_index(tmp_path, rows)
    f = checks._check_discovery_cascade_notice(_cfg(db, "docs"))
    assert f.status == "INFO"
    assert "40 file" in f.message
    assert "across 40 sources" in f.message
    assert "stray_00" not in f.message
    assert f.detail is not None
    assert "stray_00 (1 file)" in f.detail
    assert "stray_39 (1 file)" in f.detail


def test_memory_rows_excluded_from_broadening(tmp_path):
    # A generated-memory row's `source` defaults to the literal 'memory'
    # (storage.upsert_memory_chunk) and its memory_class is never 'corpus' --
    # it must never be mistaken for a cascade-discovered corpus source, or
    # this notice would misfire for nearly every workspace with any
    # generated memory at all.
    from daecore.doctor import checks

    db = _make_index(tmp_path, [
        ("docs", "docs/a.md", "corpus"),
        ("memory", "memory://mem-1", "written"),
    ])
    f = checks._check_discovery_cascade_notice(_cfg(db, "docs"))
    assert f.status == "OK"
    assert "has not broadened" in f.message
