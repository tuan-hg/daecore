"""Doctor discovery-cascade notice for authority workspace stanzas."""
from __future__ import annotations


def _make_index(tmp_path, rows, *, with_memory_row=False):
    """rows: (source, source_path) corpus tuples.

    Builds a real current-schema index (`init_schema` + fully projected
    corpus rows) so the check's live query — which scopes on `memory_id`,
    `served_to`, and `invalid_at` — sees the columns it reads in
    production. `with_memory_row=True` also projects one store-owned
    memory record the way the outbox does. Returns the db path.
    """
    from daecore import storage
    from daecore.memory.index_projection import record_to_chunk
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.records import make_record

    dim = 4
    db = tmp_path / "index.db"
    conn = storage.open_db(str(db))
    try:
        storage.init_schema(conn, embed_dim=dim)
        for i, (source, source_path) in enumerate(rows):
            chunk = make_chunk(
                f"Indexed body number {i} for the cascade notice fixture.",
                source=source,
                source_path=source_path,
            )
            project_chunks([chunk], source_name=source)
            storage.insert_chunk(
                conn, chunk=chunk, embedding=[0.1] * dim, now_epoch=1000,
            )
        if with_memory_row:
            record = make_record("a durable observation for the cascade notice")
            storage.upsert_memory_chunk(
                conn,
                chunk=record_to_chunk(record),
                embedding=[0.1] * dim,
                now_epoch=1000,
            )
        conn.commit()
    finally:
        conn.close()
    return db


def _cfg(db, *names, cascade_explicit=False, convention_only=False):
    src = lambda n: type("Src", (), {"name": n})()  # noqa: E731
    discovery = type("Discovery", (), {"cascade_explicit": cascade_explicit})()
    return type("Cfg", (), {
        "index_path": str(db),
        "config_path": None if convention_only else db.parent / "daecore.toml",
        "workspace_id": "ws-test",
        "sources": [src(n) for n in names],
        "discovery": discovery,
    })()


def _check(monkeypatch, global_config, *workspace_configs):
    from daecore.doctor import checks

    targets = [
        (cfg.workspace_id, 'test workspace', cfg)
        for cfg in workspace_configs
    ]
    monkeypatch.setattr(
        'daecore.doctor.checks.index._declared_workspace_configs',
        lambda: targets,
    )
    return checks._check_discovery_cascade_notice(global_config)


def test_global_check_reads_declared_authority_stanzas(
    tmp_path, monkeypatch,
):
    """The installation Config has no sources; stanza configs own the check."""
    db = _make_index(tmp_path, [
        ("docs", "docs/a.md"),
        ("scratch", "scratch/x.md"),
    ])
    workspace_config = _cfg(db, "docs")
    global_config = _cfg(db)

    finding = _check(monkeypatch, global_config, workspace_config)

    assert finding.status == 'INFO'
    assert 'test workspace' in (finding.detail or '')


def test_no_sources_declared_skips(tmp_path, monkeypatch):
    db = _make_index(tmp_path, [])
    f = _check(monkeypatch, _cfg(db))
    assert f.status == "SKIP"
    assert "no authority workspace stanza" in f.message


def test_convention_only_workspace_has_no_declared_boundary_to_broaden(
    tmp_path, monkeypatch,
):
    """Convention discovery is not an operator-declared boundary."""
    db = _make_index(tmp_path, [
        ("top_level_md", "README.md"),
        ("docs", "docs/guide.md"),
    ])
    f = _check(monkeypatch, _cfg(db))

    assert f.status == "SKIP"
    assert "no authority workspace stanza" in f.message


def test_no_index_skips(tmp_path, monkeypatch):
    missing_db = tmp_path / "index.db"  # never created -- p.exists() is False
    workspace_config = _cfg(missing_db, "docs")
    f = _check(monkeypatch, _cfg(missing_db), workspace_config)
    assert f.status == "SKIP"
    assert "no index" in f.message


def test_cascade_explicit_silences_even_if_broadened(tmp_path, monkeypatch):
    # The operator has already made an explicit [discovery] cascade choice
    # (either value) -- the notice must self-silence regardless of whether
    # the corpus was, in fact, broadened.
    db = _make_index(tmp_path, [
        ("docs", "docs/a.md"),
        ("scratch", "scratch/x.md"),
    ])
    workspace_config = _cfg(db, "docs", cascade_explicit=True)
    f = _check(monkeypatch, _cfg(db), workspace_config)
    assert f.status == "OK"
    assert "silenced" in f.message


def test_nothing_broadened_is_ok(tmp_path, monkeypatch):
    # Every indexed chunk's source is a declared name -- cascade has not, in
    # fact, broadened anything, even though it is defaulting (not explicit).
    db = _make_index(tmp_path, [
        ("docs", "docs/a.md"),
        ("docs", "docs/b.md"),
    ])
    f = _check(monkeypatch, _cfg(db), _cfg(db, "docs"))
    assert f.status == "OK"
    assert "has not broadened" in f.message


def test_broadened_beyond_declared_fires_info(tmp_path, monkeypatch):
    # Declared-sources-present + cascade-not-explicit + a non-declared
    # 'scratch' source with real corpus chunks -- all three firing
    # conditions hold. The message carries COUNTS only; the source names
    # ride on `detail` (a broad workspace can cascade into hundreds of
    # sources, and a name dump on the default screen buries every other
    # finding).
    db = _make_index(tmp_path, [
        ("docs", "docs/a.md"),
        ("scratch", "scratch/x.md"),
        ("scratch", "scratch/y.md"),
    ])
    f = _check(monkeypatch, _cfg(db), _cfg(db, "docs"))
    assert f.status == "INFO"
    assert "Discovery cascade is on by default" in f.message
    assert "2 file" in f.message  # 2 distinct source_paths under 'scratch'
    assert "across 1 source" in f.message
    assert "scratch" not in f.message
    assert "discovery.cascade = false" in f.message
    assert "discovery.cascade = true" in f.message
    assert "ignore.patterns" in f.message
    assert ".daecoreignore" not in f.message
    assert f.detail is not None
    assert "scratch (2 files)" in f.detail


def test_broadened_many_sources_stays_one_line(tmp_path, monkeypatch):
    # 40 cascade sources: the message must stay a counts-only line — never
    # an inline enumeration — while detail names every source with its
    # file count.
    rows = [("docs", "docs/a.md")]
    for i in range(40):
        rows.append((f"stray_{i:02d}", f"stray_{i:02d}/f.md"))
    db = _make_index(tmp_path, rows)
    f = _check(monkeypatch, _cfg(db), _cfg(db, "docs"))
    assert f.status == "INFO"
    assert "40 file" in f.message
    assert "across 40 sources" in f.message
    assert "stray_00" not in f.message
    assert f.detail is not None
    assert "stray_00 (1 file)" in f.detail
    assert "stray_39 (1 file)" in f.detail


def test_memory_rows_excluded_from_broadening(tmp_path, monkeypatch):
    # A generated-memory row's `source` is the literal 'memory'
    # (memory.index_projection.record_to_chunk) and it carries a non-NULL
    # memory_id -- it must never be mistaken for a cascade-discovered corpus
    # source, or this notice would misfire for nearly every workspace with
    # any generated memory at all.
    db = _make_index(tmp_path, [("docs", "docs/a.md")], with_memory_row=True)
    f = _check(monkeypatch, _cfg(db), _cfg(db, "docs"))
    assert f.status == "OK"
    assert "has not broadened" in f.message
