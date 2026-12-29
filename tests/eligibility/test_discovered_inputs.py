"""The names selected by discovery before a reader opens any candidate."""
from pathlib import Path

from tests._helpers.lanes import discovered, why_not_discovered


def _write(root: Path, rel: str, body: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def test_every_eligible_file_is_taken_whatever_its_text_looks_like(tmp_path):
    _write(tmp_path, 'docs/guide.md', '# Guide\n\nOperator-authored knowledge.\n')
    _write(tmp_path, 'notes/numbers.md', '\n'.join(f'{i:06d} {i * 7:06d}' for i in range(200)))
    _write(tmp_path, 'events.md', '\n'.join(f'{{"ts": {i}, "event": "generated"}}' for i in range(40)))

    survey = discovered(tmp_path)

    assert set(survey.files) == {'docs/guide.md', 'notes/numbers.md', 'events.md'}
    assert survey.complete and not survey.pruned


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
    patterns = ("docs/scratch/wip.md",)
    assert set(discovered(tmp_path, patterns).files) == {"docs/real.md"}
    assert why_not_discovered(tmp_path, "docs/scratch/wip.md", patterns) == "ignore policy excludes this file"


def test_an_ignored_directory_is_pruned_by_the_walk(tmp_path):
    _write(
        tmp_path, "docs/real.md",
        "# Real\n\nGenuine knowledge prose that should be admitted.\n",
    )
    _write(
        tmp_path, "docs/scratch/wip.md",
        "# WIP\n\nScratch content under an ignored directory.\n",
    )
    survey = discovered(tmp_path, ("docs/scratch/",))
    assert set(survey.files) == {"docs/real.md"} and survey.pruned == ("docs/scratch",)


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
    assert "docs/a.md" in discovered(tmp_path).files
