"""Discovery boundaries: alias destinations, source globs, archived results, formats."""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore.eligibility.discovery import ExcludedPath, consider_discovered
from daecore.eligibility.listings import walk_discovered
from daecore.eligibility.survey_walk import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize('alias_kind', ['file', 'directory'])
def test_automatic_discovery_checks_the_resolved_alias_destination(tmp_path, alias_kind):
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
    candidates, excluded, report = walk_discovered(root, ignore_rules=WorkspaceIgnore(root))
    assert report.complete
    assert [item.rel_path for item in candidates] == ['docs/public.md']
    assert all('private' not in item.rel_path for item in candidates)
    assert any('ignore policy' in item.reason for item in excluded)
    decision = consider_discovered(root, alias, ignore_rules=WorkspaceIgnore(root))
    assert isinstance(decision, ExcludedPath) and 'ignore policy' in decision.reason


def test_rejected_and_archived_narrative_results_remain_recallable(tmp_path):
    root = tmp_path / "repo"
    _write(
        root / "evaluation" / "_archive" / "candidate-rejected" / "verdict.md",
        "# Rejected candidate\n\nThe arm regressed recall and must not be retried unchanged.",
    )

    candidates, _excluded, _report = walk_discovered(root, ignore_rules=WorkspaceIgnore(root))

    assert [candidate.rel_path for candidate in candidates] == [
        "evaluation/_archive/candidate-rejected/verdict.md"
    ]


def test_evaluation_logs_and_plain_text_need_a_declared_source(tmp_path):
    root = tmp_path / "repo"
    _write(root / "eval" / "results" / "report.md", "# Result\n\nThe sparse arm preserved every positive.")
    _write(root / "eval" / "results" / "investigation.log", "Experiment conclusion\n\nDecision: retain the arm.")
    _write(root / "eval" / "results" / "notes.txt", "Narrative notes about the run.")

    candidates, _excluded, report = walk_discovered(root, ignore_rules=WorkspaceIgnore(root))

    assert report.complete
    assert [candidate.rel_path for candidate in candidates] == ["eval/results/report.md"]


def test_the_survey_records_the_ignore_inputs_and_verdict_of_a_nested_folder(tmp_path):
    _write(tmp_path / '.git' / 'HEAD', 'ref: refs/heads/main\n')
    _write(tmp_path / '.gitignore', 'drafts/\n')
    # A folder with documents and no subfolders: only its files consult it.
    _write(tmp_path / 'docs' / 'deep' / '.gitignore', 'private.md\n')
    _write(tmp_path / 'docs' / 'deep' / 'guide.md', '# Guide\n\nUseful operating guidance worth keeping.')
    _write(tmp_path / 'docs' / 'deep' / 'private.md', '# Private\n\nKept out by its folder.')
    rules = WorkspaceIgnore(tmp_path)
    survey = survey_workspace(tmp_path, declarations=(), discovers=True, ignore_rules=rules)
    assert survey.complete and set(survey.files) == {'docs/deep/guide.md'}
    observed = {Path(path): digest for path, _, digest in survey.ignore_files}
    from hashlib import sha256

    for path in (tmp_path / '.gitignore', tmp_path / 'docs/deep/.gitignore'):
        assert observed[path] == sha256(path.read_bytes()).hexdigest()
    assert survey.ignore_files == rules.ignore_files()
