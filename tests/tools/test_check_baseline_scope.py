from __future__ import annotations

from tests.tools._check_baseline_loader import check_baseline


def test_current_scope_replaces_archon_with_assurance() -> None:
    assert "src/daecore/assurance" in check_baseline.TARGET_PACKAGE_PREFIXES
    assert "src/daecore/archon" not in check_baseline.TARGET_PACKAGE_PREFIXES
    assert all((check_baseline.REPO_ROOT / path).is_dir() for path in check_baseline.TARGET_PACKAGE_PREFIXES)


def test_scope_drift_names_missing_and_retired_packages() -> None:
    metric = check_baseline._metrics_from_counts(1, 1, 0, 0)
    baseline = {
        prefix: metric
        for prefix in check_baseline.TARGET_PACKAGE_PREFIXES
        if prefix != "src/daecore/assurance"
    }
    baseline["src/daecore/archon"] = metric

    missing, retired = check_baseline._coverage_scope_drift(baseline)

    assert missing == ("src/daecore/assurance",)
    assert retired == ("src/daecore/archon",)
