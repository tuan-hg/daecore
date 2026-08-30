"""Native-memory fast-path and cooperative admission checkpoints."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from tests._helpers.native_import import _grant_consent

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _wire_home(monkeypatch, tmp_path: Path) -> Path:
    fake_home = tmp_path / 'home'
    fake_home.mkdir()
    daecore_home = fake_home / '.daecore'
    monkeypatch.setenv('HOME', str(fake_home))
    monkeypatch.setenv('USERPROFILE', str(fake_home))
    monkeypatch.setenv('DAECORE_HOME', str(daecore_home))
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(daecore_home / 'memory'))
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: fake_home))
    return fake_home


def _config(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        repo_root=tmp_path / 'project',
        memory_root=tmp_path / 'home' / '.daecore' / 'memory',
    )


def test_unchanged_import_never_invokes_the_classifier(tmp_path, monkeypatch):
    """A byte-identical mirror scan must stay on the model-free fast path."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'raw_memories.md').write_text(
        'Stable native memory.', encoding='utf-8',
    )
    cfg = _config(tmp_path)
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)

    import_native_memory_sources(cfg, [source], classifier=None)
    classifier = SimpleNamespace(classify=Mock())
    again = import_native_memory_sources(
        cfg,
        [discover_native_memory_sources(fake_home)[0]],
        classifier=classifier,
    )

    assert again.skipped_unchanged == 1
    classifier.classify.assert_not_called()


def test_import_exposes_file_sized_mutation_checkpoints(tmp_path, monkeypatch):
    """A daemon caller can yield between files without splitting reconciliation."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'memory_summary.md').write_text('Summary.', encoding='utf-8')
    (codex_memory / 'raw_memories.md').write_text('Raw memory.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    checkpoints = []

    @contextmanager
    def mutation_scope(scoped_source, item):
        assert scoped_source is source
        checkpoints.append(None if item is None else item.basename)
        yield

    report = import_native_memory_sources(
        _config(tmp_path),
        [source],
        classifier=None,
        mutation_scope=mutation_scope,
    )

    assert report.records_imported == 2
    assert checkpoints == ['memory_summary.md', 'raw_memories.md', None]
