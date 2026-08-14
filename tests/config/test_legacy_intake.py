"""One-time repository-policy intake keeps logical Windows paths stable."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(os.name != 'nt', reason='extended paths are Windows-specific')
def test_declared_overlap_handles_extended_length_source_paths(
    tmp_path, monkeypatch,
):
    from daecore.config.legacy_intake import declared_ignore_overlaps

    root = tmp_path / 'workspace'
    document = root / 'docs' / 'guide.md'
    document.parent.mkdir(parents=True)
    document.write_text('# Guide\n', encoding='utf-8')
    extended = Path('\\\\?\\' + str(document.resolve()))
    source = SimpleNamespace(
        name='docs',
        path='docs',
        path_glob=None,
        glob='*.md',
        recursive=True,
        exclude_globs=(),
    )
    monkeypatch.setattr(
        'daecore.parsers.expand_paths', lambda *_args, **_kwargs: [extended],
    )

    kept, overlaps = declared_ignore_overlaps(root, (source,), ())

    assert kept == ('docs/guide.md',)
    assert overlaps == ()
