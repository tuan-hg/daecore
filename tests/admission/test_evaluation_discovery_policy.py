from __future__ import annotations

from pathlib import Path

import pytest

from daecore.admission import cascade
from daecore.admission.cascade import stage1_classify
from daecore.admission.discovery import discover_candidates_with_report


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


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
