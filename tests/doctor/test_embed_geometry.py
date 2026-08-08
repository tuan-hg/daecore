"""Doctor coverage for the `embed-geometry` check.

The check surfaces a stale index config signature (which folds the dense
sequence budget) and points at `daecore refresh --reembed-only` -- the only
command that actually re-embeds an existing corpus at the current clamp.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import storage  # noqa: E402
from daecore.doctor import checks  # noqa: E402
from daecore.doctor.checks import _check_embed_geometry  # noqa: E402


def _make_index(path: Path, *, config_hash: str | None) -> None:
    conn = storage.open_db(str(path))
    try:
        storage.init_schema(conn)
        if config_hash is not None:
            storage.set_meta(conn, 'config_hash', config_hash)
        conn.commit()
    finally:
        conn.close()


def _cfg(index_path, *, sig='SIG', is_global=False, registry_signature=None):
    return SimpleNamespace(
        index_path=str(index_path),
        embedder_model='some-model',
        is_global=is_global,
        registry_signature=registry_signature,
        index_signature=lambda: sig,
    )


def test_skip_when_no_index(tmp_path):
    finding = _check_embed_geometry(_cfg(tmp_path / 'nope.db'))
    assert finding.name == 'embed-geometry'
    assert finding.status == 'SKIP'
    assert 'no index yet' in finding.message


def test_skip_when_no_config_hash_meta(tmp_path):
    db = tmp_path / 'index.db'
    _make_index(db, config_hash=None)
    finding = _check_embed_geometry(_cfg(db))
    assert finding.status == 'SKIP'
    assert 'no config_hash' in finding.message


def test_ok_when_signature_matches(tmp_path):
    db = tmp_path / 'index.db'
    _make_index(db, config_hash='SIG')
    finding = _check_embed_geometry(_cfg(db, sig='SIG'))
    assert finding.status == 'OK'
    assert 'current' in finding.message


def test_warn_when_signature_stale(tmp_path):
    db = tmp_path / 'index.db'
    _make_index(db, config_hash='OLD-GEOMETRY')
    finding = _check_embed_geometry(_cfg(db, sig='NEW-GEOMETRY'))
    assert finding.status == 'WARN'
    # The remediation must name the reembed-only path (a plain refresh reuses
    # the old-geometry vectors), which is the whole point of the check.
    assert 'reembed-only' in finding.message
    assert 'OLD-GEOMETRY' in finding.message


def test_non_current_schema_suppresses_conflicting_reembed_advice(tmp_path):
    db = tmp_path / 'index.db'
    _make_index(db, config_hash='OLD-GEOMETRY')
    conn = storage.open_db(str(db))
    try:
        storage.set_meta(conn, 'schema_version', '14')
        conn.commit()
    finally:
        conn.close()

    finding = _check_embed_geometry(_cfg(db, sig='NEW-GEOMETRY'))

    assert finding.status == 'SKIP'
    assert 'schema migration' in finding.message
    assert 'daecore refresh --all' in finding.message
    assert 'reembed-only' not in finding.message


def test_global_mode_compares_against_registry_signature(tmp_path):
    db = tmp_path / 'index.db'
    _make_index(db, config_hash='REG-SIG')
    # In global mode the stored config_hash is the registry signature; the
    # per-repo index_signature() must NOT be used, so pin them to differ.
    cfg = _cfg(db, sig='PER-REPO-SIG', is_global=True, registry_signature='REG-SIG')
    finding = _check_embed_geometry(cfg)
    assert finding.status == 'OK'


def test_registered_in_check_registry():
    # Compare within the single `checks` module object (registry + find_check),
    # not against the top-level import: under pytest's sys.path insertion the
    # module can carry two identities, so a cross-import `is` is a harness
    # artifact. The product invariant is "find_check resolves the name to the
    # registered callable".
    registry = {n: fn for n, fn, _arg in checks.CHECK_REGISTRY}
    assert 'embed-geometry' in registry
    resolved = checks.find_check('embed-geometry')
    assert resolved is registry['embed-geometry']
    assert resolved.__name__ == '_check_embed_geometry'
