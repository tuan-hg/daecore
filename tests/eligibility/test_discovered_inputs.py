"""The names selected by discovery before a reader opens any candidate."""
from pathlib import Path

from daecore.eligibility.discovery import ExcludedPath
from daecore.eligibility.listings import walk_discovered
from daecore.ignore_policy import WorkspaceIgnore


def _write(root: Path, rel: str, body: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def test_every_eligible_file_is_taken_whatever_its_text_looks_like(tmp_path):
    _write(tmp_path, 'docs/guide.md', '# Guide\n\nOperator-authored knowledge.\n')
    _write(tmp_path, 'notes/numbers.md', '\n'.join(f'{i:06d} {i * 7:06d}' for i in range(200)))
    _write(tmp_path, 'events.md', '\n'.join(f'{{"ts": {i}, "event": "generated"}}' for i in range(40)))

    files, excluded, report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, ()))

    assert {item.rel_path for item in files} == ({'docs/guide.md', 'notes/numbers.md', 'events.md'})
    assert report.complete and not excluded


# ---------------------------------------------------------------------------
# Ignore policy
# ---------------------------------------------------------------------------

def test_ignore_policy_leaves_out_a_matching_file_before_it_is_captured(tmp_path):
    _write(
        tmp_path, "docs/real.md",
        "# Real\n\nGenuine knowledge prose that should be admitted.\n",
    )
    _write(
        tmp_path, "docs/scratch/wip.md",
        "# WIP\n\nScratch content the operator explicitly ignored via the\n"
        "composed ignore policy even though it sits under docs/.\n",
    )
    files, excluded, report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, ("docs/scratch/wip.md",)))
    assert "docs/real.md" in {v.rel_path for v in files}
    assert "docs/scratch/wip.md" not in {v.rel_path for v in files}
    assert ExcludedPath("docs/scratch/wip.md", "ignore policy excludes this file") in excluded


def test_an_ignored_directory_is_pruned_by_the_walk(tmp_path):
    _write(
        tmp_path, "docs/real.md",
        "# Real\n\nGenuine knowledge prose that should be admitted.\n",
    )
    _write(
        tmp_path, "docs/scratch/wip.md",
        "# WIP\n\nScratch content under an ignored directory.\n",
    )
    files, excluded, report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, ("docs/scratch/",)))
    assert "docs/real.md" in {v.rel_path for v in files}
    seen = {v.rel_path for v in files}
    assert "docs/scratch/wip.md" not in seen
    assert any(
        ex.rel_path == "docs/scratch" and "ignore policy" in ex.reason
        for ex in excluded
    )


def test_repo_daecoreignore_is_inert(tmp_path):
    # A repository-local .daecoreignore is never read: the configuration
    # authority composes the only ignore policy, so a repo file that would
    # exclude docs/a.md has no effect on discovery.
    _write(tmp_path, ".daecoreignore", "docs/a.md\n")
    _write(
        tmp_path, "docs/a.md",
        "# A\n\nKnowledge prose admitted normally; the repo-local ignore file\n"
        "is inert so nothing extra is excluded.\n",
    )
    files, excluded, report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, ()))
    assert "docs/a.md" in {v.rel_path for v in files}
