from __future__ import annotations

import subprocess
from unittest import mock

import daecore.admission.cascade as admission
from daecore.admission.discovery import consider_discovery_file
from daecore.admission.prototypes import RELEASE_BANDS


def _write(path, text="useful prose"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_single_file_policy_matches_supported_and_skipped_paths(tmp_path):
    document = tmp_path / "docs" / "guide.md"
    private = tmp_path / "eval" / "private" / "labels.md"
    dependency = tmp_path / "node_modules" / "pkg" / "readme.md"
    _write(tmp_path / ".git" / "HEAD", "ref: refs/heads/main\n")
    _write(tmp_path / ".gitignore", "eval/private/\n")
    _write(document)
    _write(private)
    _write(dependency)

    candidate, exclusion = consider_discovery_file(tmp_path, document)
    assert candidate is not None and candidate.rel_path == "docs/guide.md"
    assert exclusion is None

    candidate, exclusion = consider_discovery_file(tmp_path, private)
    assert candidate is None
    assert "ignore policy excludes directory 'eval/private'" in exclusion.reason

    candidate, exclusion = consider_discovery_file(tmp_path, dependency)
    assert candidate is None
    assert "ignore policy" in exclusion.reason


def test_a_file_event_inside_a_linked_worktree_is_excluded(tmp_path):
    def git(*args):
        subprocess.run(['git', '-c', 'user.name=probe', '-c', 'user.email=probe@example.invalid', *args],
                       cwd=tmp_path, check=True, capture_output=True)

    _write(tmp_path / "docs" / "guide.md")
    git('init', '-q', '-b', 'main')
    git('add', '-A')
    git('commit', '-q', '-m', 'init')
    git('worktree', 'add', '-q', '-b', 'side', '.claude/worktrees/side')

    candidate, exclusion = consider_discovery_file(tmp_path, tmp_path / ".claude/worktrees/side/docs/guide.md")
    assert candidate is None
    assert "ignore policy excludes directory '.claude/worktrees/side'" in exclusion.reason
    assert consider_discovery_file(tmp_path, tmp_path / "docs" / "guide.md")[0] is not None


def test_single_file_discovery_takes_the_same_formats_in_every_folder(tmp_path):
    root = tmp_path / "benchmarks"
    report = root / "results" / "finding.md"
    log = root / "results" / "finding.log"
    structured = root / "results" / "metrics.jsonl"
    for path in (report, log, structured):
        _write(path)

    assert consider_discovery_file(root, report)[0] is not None
    for path in (log, structured):
        candidate, exclusion = consider_discovery_file(root, path)
        assert candidate is None
        assert "unsupported discovery suffix" in exclusion.reason


def test_one_file_leaves_the_ignore_file_list_to_the_workspace_receipt(tmp_path):
    from daecore.ignore_policy import WorkspaceIgnore

    _write(tmp_path / ".git" / "HEAD", "ref: refs/heads/main\n")
    _write(tmp_path / ".gitignore", "drafts/\n")
    document = tmp_path / "docs" / "guide.md"
    _write(document, "# Guide\n\nUseful operating guidance.\n")

    one = admission.classify_discovery_file(
        tmp_path, document, ignore_rules=WorkspaceIgnore(tmp_path, ()), bands=RELEASE_BANDS,
    )
    whole = admission.classify_workspace(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, ()), bands=RELEASE_BANDS)

    assert one.discovery_inventory.ignore_files == ()
    assert whole.discovery_inventory.ignore_files != ()


def test_single_file_admission_does_not_enumerate_the_workspace(tmp_path):
    document = tmp_path / "docs" / "guide.md"
    _write(document, "# Guide\n\nUseful operating guidance.\n")

    with mock.patch(
        "daecore.admission.cascade.discover_candidates_with_report",
        side_effect=AssertionError("single-file admission enumerated the workspace"),
    ):
        report = admission.classify_discovery_file(tmp_path, document, bands=RELEASE_BANDS)

    assert report.admitted_paths == ("docs/guide.md",)
    assert report.discovery_inventory is not None
    assert [item.rel_path for item in report.discovery_inventory.candidates] == [
        "docs/guide.md"
    ]
