"""The eligibility rules decide from names and metadata, before any document is read."""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore.eligibility import ExcludedPath, consider_discovered, walk_discovered
from daecore.ignore_policy import WorkspaceIgnore

_NOTE = '# Note\n\nThis note records a decision and the reason for it.\n'


def _workspace(root: Path, *, gitignore: str = '') -> Path:
    """A repository holding two notes, with the given `.gitignore`."""
    (root / '.git').mkdir(parents=True)
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (root / '.gitignore').write_text(gitignore, encoding='utf-8')
    (root / 'docs').mkdir()
    for name in ('keep.md', 'secret.md'):
        (root / 'docs' / name).write_text(_NOTE, encoding='utf-8')
    return root


# The same file named by a repository ignore line and by a `daecore.toml` pattern.
_LAYERS = pytest.mark.parametrize(('gitignore', 'patterns'), [
    ('secret.md\n', ()),
    ('', ('docs/secret.md',)),
], ids=['gitignore', 'daecore-toml'])


@_LAYERS
def test_the_walk_and_one_path_leave_out_a_file_an_ignore_line_names(tmp_path, gitignore, patterns):
    root = _workspace(tmp_path / 'ws', gitignore=gitignore)
    files, excluded, report = walk_discovered(root, ignore_rules=WorkspaceIgnore(root, patterns))
    left_out = ExcludedPath('docs/secret.md', 'ignore policy excludes this file')
    assert [item.rel_path for item in files] == ['docs/keep.md']
    assert left_out in excluded and report.complete
    assert consider_discovered(root, root / 'docs' / 'secret.md',
                               ignore_rules=WorkspaceIgnore(root, patterns)) == left_out


@_LAYERS
def test_admission_never_reads_a_file_an_ignore_line_names(tmp_path, monkeypatch, gitignore, patterns):
    from daecore import source_capture
    from daecore.admission.cascade import classify_workspace
    from daecore.admission.prototypes import RELEASE_BANDS

    root = _workspace(tmp_path / 'ws', gitignore=gitignore)
    read: list[str] = []
    capture = source_capture.capture_source

    def recording_capture(path, **options):
        read.append(Path(path).name)
        return capture(path, **options)

    monkeypatch.setattr(source_capture, 'capture_source', recording_capture)
    report = classify_workspace(root, embed_fn=None, reuse_decisions=False,
                                ignore_rules=WorkspaceIgnore(root, patterns), bands=RELEASE_BANDS)
    assert [verdict.rel_path for verdict in report.admitted] == ['docs/keep.md']
    assert 'docs/secret.md' not in {verdict.rel_path for verdict in report.rejected}
    assert read == ['keep.md']
