"""Discovery boundaries: alias destinations, source globs, archived results, formats."""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore.admission.discovery import discover_candidates_with_report


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize('alias_kind', ['file', 'directory'])
def test_automatic_discovery_checks_the_resolved_alias_destination(tmp_path, alias_kind):
    from daecore.admission.discovery import consider_discovery_file

    root = tmp_path / 'workspace'
    _write(root / '.git/HEAD', 'ref: refs/heads/main\n')
    _write(root / '.gitignore', 'eval/private/\n')
    secret = root / 'eval/private/secret.md'
    _write(secret, '# Private evaluation material\n\nMust stay outside automatic discovery.')
    _write(root / 'eval/private/sibling.md', '# A sibling that was never admitted.')
    public = root / 'docs/public.md'
    _write(public, '# Public documentation\n\nThis remains eligible.')
    if alias_kind == 'directory':
        from tests.core.test_rooted_file_read import _alias

        directory = root / 'docs/alias'
        _alias(directory, secret.parent)
        alias = directory / secret.name
    else:
        alias = root / 'docs/alias.md'
        try:
            alias.symlink_to(secret)
            (root / 'docs/public-alias.md').symlink_to(public)
        except OSError as exc:
            pytest.skip(f'file symlink unavailable: {exc}')
    candidates, excluded, report = discover_candidates_with_report(root)
    assert report.complete
    assert candidates and {item.rel_path for item in candidates} == {'docs/public.md'}
    assert all('private' not in item.rel_path for item in candidates)
    assert any('ignore policy' in item.reason for item in excluded)
    candidate, exclusion = consider_discovery_file(root, alias)
    assert candidate is None and 'ignore policy' in exclusion.reason


def test_discovered_source_glob_cannot_admit_an_unreviewed_sibling(tmp_path, monkeypatch):
    from dataclasses import replace

    from daecore.admission.discovery import DiscoveryContentSnapshotStore
    from daecore.admission.report import AdmissionReport, FileVerdict
    from daecore.config import Config
    from daecore.retrieval.build.discovery import collect_source_files, freeze_build_source_plan
    from daecore.retrieval.build.source import plan_workspace_source_files
    from daecore.retrieval.workspace_resolution import sources_from_admission_report

    approved = tmp_path / 'docs/approved.md'
    _write(approved, '# Approved\n\nKnown documentation.')
    report = AdmissionReport(root=tmp_path, admitted=(FileVerdict('docs/approved.md', 'admit', 'stage1', 'test'),),
                             rejected=(), unsure=())
    config = Config(repo_root=tmp_path, config_path=tmp_path / 'config.toml', index_path=tmp_path / 'index.db',
                    embedder_model='test', reranker_model='test',
                    sources=sources_from_admission_report(report), admission_report=report)
    _write(tmp_path / 'docs/unreviewed.md', '# Unreviewed\n\nArrived after admission.')
    assert collect_source_files(config) == [approved]
    assert [path for _source, paths in plan_workspace_source_files(config) for path in paths] == [approved]
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    store = DiscoveryContentSnapshotStore()
    try:
        frozen = freeze_build_source_plan(replace(config, discovery_content_snapshot_store=store))
        assert [row.rel_path for row in store.source_inventory] == ['docs/approved.md']
        assert [path for _source, paths in plan_workspace_source_files(frozen) for path in paths] == [approved]
    finally:
        store.close()
    # An explicit declaration remains the operator's authority for its glob.
    declared = replace(config, sources=tuple(replace(source, origin='declared', origin_subtype=None)
                                             for source in config.sources), admission_report=None)
    assert set(collect_source_files(declared)) == {approved, tmp_path / 'docs/unreviewed.md'}


def test_rejected_and_archived_narrative_results_remain_recallable(tmp_path):
    root = tmp_path / "repo"
    _write(
        root / "evaluation" / "_archive" / "candidate-rejected" / "verdict.md",
        "# Rejected candidate\n\nThe arm regressed recall and must not be retried unchanged.",
    )

    candidates, _excluded, _report = discover_candidates_with_report(root)

    assert [candidate.rel_path for candidate in candidates] == [
        "evaluation/_archive/candidate-rejected/verdict.md"
    ]


def test_evaluation_logs_and_plain_text_need_a_declared_source(tmp_path):
    root = tmp_path / "repo"
    _write(root / "eval" / "results" / "report.md", "# Result\n\nThe sparse arm preserved every positive.")
    _write(root / "eval" / "results" / "investigation.log", "Experiment conclusion\n\nDecision: retain the arm.")
    _write(root / "eval" / "results" / "notes.txt", "Narrative notes about the run.")

    candidates, _excluded, report = discover_candidates_with_report(root)

    assert report.complete
    assert [candidate.rel_path for candidate in candidates] == ["eval/results/report.md"]


def test_the_admission_receipt_records_the_ignore_files_its_walk_read(tmp_path):
    import json

    from daecore.admission.cascade import classify_workspace
    from daecore.admission.prototypes import RELEASE_BANDS
    from daecore.admission.report_codec import report_from_payload, report_to_payload

    _write(tmp_path / '.git' / 'HEAD', 'ref: refs/heads/main\n')
    _write(tmp_path / '.gitignore', 'drafts/\n')
    _write(tmp_path / 'docs' / 'guide.md', '# Guide\n\nUseful operating guidance worth keeping.')
    report = classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)

    recorded = {Path(path): (in_tree, digest) for path, in_tree, digest in report.discovery_inventory.ignore_files}
    in_tree, digest = recorded[tmp_path / '.gitignore']
    assert in_tree is True and digest is not None
    payload = json.loads(json.dumps(report_to_payload(report)))
    assert report_from_payload(payload, root=tmp_path).discovery_inventory == report.discovery_inventory
    payload['discovery_inventory']['ignore_files'][0]['in_tree'] = 'yes'
    with pytest.raises(ValueError, match='ignore file'):
        report_from_payload(payload, root=tmp_path)


def test_admission_and_its_publication_check_record_the_same_ignore_files(tmp_path):
    from daecore.admission.cascade import classify_workspace
    from daecore.admission.discovery import (
        DEFAULT_NOISE_IGNORE_PATTERNS,
        capture_discovery_inventory,
    )
    from daecore.admission.prototypes import RELEASE_BANDS
    from daecore.eligibility import ExcludedPath
    from daecore.ignore_policy import WorkspaceIgnore

    _write(tmp_path / '.git' / 'HEAD', 'ref: refs/heads/main\n')
    _write(tmp_path / '.gitignore', 'drafts/\n')
    # A folder with documents and no subfolders: only its files consult it.
    _write(tmp_path / 'docs' / 'deep' / '.gitignore', 'private.md\n')
    _write(tmp_path / 'docs' / 'deep' / 'guide.md', '# Guide\n\nUseful operating guidance worth keeping.')
    _write(tmp_path / 'docs' / 'deep' / 'private.md', '# Private\n\nKept out by its folder.')
    report = classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)
    captured = capture_discovery_inventory(
        tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, DEFAULT_NOISE_IGNORE_PATTERNS),
    )

    recorded = {Path(path) for path, _in_tree, _digest in report.discovery_inventory.ignore_files}
    assert tmp_path / 'docs' / 'deep' / '.gitignore' in recorded
    assert captured.ignore_files == report.discovery_inventory.ignore_files
    assert ExcludedPath('docs/deep/private.md', 'ignore policy excludes this file') in report.walker_excluded
