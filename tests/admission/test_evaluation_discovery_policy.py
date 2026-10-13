from __future__ import annotations

from pathlib import Path

import pytest

from daecore.admission import cascade
from daecore.admission.cascade import stage1_classify
from daecore.admission.discovery import discover_candidates_with_report


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize('alias_kind', ['file', 'directory'])
def test_automatic_discovery_checks_the_resolved_alias_destination(tmp_path, alias_kind):
    from daecore.admission.discovery import consider_discovery_file

    root = tmp_path / 'workspace'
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
    assert any('protected evaluation subtree' in item.reason for item in excluded)
    candidate, exclusion = consider_discovery_file(root, alias)
    assert candidate is None and 'protected evaluation subtree' in exclusion.reason


def test_discovered_source_glob_cannot_admit_an_unreviewed_sibling(tmp_path, monkeypatch):
    from dataclasses import replace

    from daecore.admission.cascade import AdmissionReport, FileVerdict
    from daecore.admission.discovery import DiscoveryContentSnapshotStore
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
                    sources=sources_from_admission_report(tmp_path, report), admission_report=report)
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


@pytest.mark.parametrize("root_name", ["eval", "evals", "evaluation", "benchmarks"])
def test_evaluation_root_aliases_apply_the_same_privacy_policy(tmp_path, root_name):
    root = tmp_path / root_name
    _write(root / "private" / "labels.md", "private labeling material")
    _write(root / "results" / "closeout-report.md", "# Result\n\nThe candidate was rejected.")

    candidates, excluded, report = discover_candidates_with_report(root)

    assert report.complete
    assert [candidate.rel_path for candidate in candidates] == [
        "results/closeout-report.md"
    ]
    assert any(
        item.rel_path == "private" and "protected evaluation subtree" in item.reason
        for item in excluded
    )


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


def test_machine_generated_evaluation_log_is_rejected_before_the_model(tmp_path):
    root = tmp_path / "repo"
    log = root / "eval" / "results" / "embed.log"
    _write(
        log,
        "\n".join(
            f"Embedding batches {index}/100 {index}%|#####| 12.4 it/s"
            for index in range(1, 30)
        ),
    )

    candidates, _excluded, _report = discover_candidates_with_report(root)
    verdict = stage1_classify(candidates[0])

    assert verdict.verdict == "reject"
    assert "machine-generated log" in verdict.reason


def test_whitespace_only_evaluation_log_abstains_without_error(tmp_path):
    root = tmp_path / "repo"
    _write(root / "eval" / "results" / "blank.log", " \n\t\n")
    (candidate,), _excluded, _report = discover_candidates_with_report(root)

    assert stage1_classify(candidate).verdict == "unsure"


def test_dependency_log_matching_is_linear_and_explicit():
    line = ("package requires dependency " * 2_000) + "not installed."

    assert cascade._is_machine_log_line(line) is True


@pytest.mark.parametrize(
    "text",
    [
        (
            "Found existing installation: torchao 0.10.0\n"
            "Uninstalling torchao-0.10.0:\n"
            "  Successfully uninstalled torchao-0.10.0"
        ),
        "\n".join(
            [
                "11.2/11.2 MB 86.3 MB/s eta 0:00:00",
                "389.2/389.2 kB 26.4 MB/s eta 0:00:00",
                "ERROR: pip's dependency resolver found conflicts.",
                "package-a 1.0 requires dependency-b, which is not installed.",
                "package-c 2.0 requires dependency-d<2, but you have dependency-d 3.0.",
            ]
        ),
    ],
)
def test_package_manager_logs_are_rejected_even_when_short(tmp_path, text):
    root = tmp_path / "repo"
    log = root / "evaluation" / "results" / "install.log"
    _write(log, text)

    candidates, _excluded, _report = discover_candidates_with_report(root)
    verdict = stage1_classify(candidates[0])

    assert verdict.verdict == "reject"
    assert "machine-generated log" in verdict.reason


def test_narrative_evaluation_log_reaches_semantic_admission(tmp_path):
    root = tmp_path / "repo"
    log = root / "benchmarks" / "results" / "investigation.log"
    _write(
        log,
        "Experiment conclusion\n\n"
        "The sparse arm preserved every positive and reduced teacher work.\n\n"
        "Decision: retain the arm for the held evaluation.",
    )

    candidates, _excluded, _report = discover_candidates_with_report(root)
    verdict = stage1_classify(candidates[0])

    assert verdict.verdict == "unsure"
    assert verdict.reason == "prose, no knowledge-root signal"
