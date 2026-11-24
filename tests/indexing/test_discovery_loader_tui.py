"""A build's discovery pass shows a `detecting relevant files` loader; every other resolve is silent.

On a build the pass walks the workspace and copies each file's bytes before the
`ingesting` bar exists, so without a loader a large workspace reads as a hang.
The other callers (the registry signature, recall, the watcher) need only the
source list: they print nothing and keep no copies.
"""
from __future__ import annotations

import pytest

from daecore.retrieval import workspace_resolution
from daecore.retrieval.workspace_admission import AdmissionPass, WorkspaceAdmission


@pytest.mark.parametrize('freeze', [True, False])
def test_only_a_build_resolve_shows_the_loader_and_keeps_copies(tmp_path, capsys, freeze):
    root = tmp_path / 'cedar'
    (root / 'docs').mkdir(parents=True)
    (root / 'docs' / 'guide.md').write_text('# Guide\n\nA real document.\n', encoding='utf-8')

    cfg = workspace_resolution.autodetect_workspace_config(
        WorkspaceAdmission(root), admission_pass=AdmissionPass(freeze=freeze),
    )

    shown = capsys.readouterr().err
    store = cfg.discovery_content_snapshot_store
    try:
        # The loader names the workspace: a global build scans several.
        assert ('detecting relevant files' in shown and 'cedar' in shown) is freeze
        assert (store is not None) is freeze
    finally:
        if store is not None:
            store.close()
