from __future__ import annotations


def test_drift_audit_flags_missing_owned_targets(tmp_path):
    from daecore.setup.drift_audit import audit_setup_drift

    report = audit_setup_drift(tmp_path, expected_relative_paths=[".claude/hooks/stop/stop-daecore-write-nudge.js"])

    assert report.issue_count == 1
    assert report.issues[0]["code"] == "missing_owned_target"


def test_drift_audit_accepts_current_sentinel(tmp_path):
    from daecore.setup.drift_audit import audit_setup_drift

    target = tmp_path / ".claude" / "hooks" / "stop" / "stop-daecore-write-nudge.js"
    target.parent.mkdir(parents=True)
    target.write_text("// _daecore_owned: stop-hook@1\n", encoding="utf-8")

    report = audit_setup_drift(tmp_path, expected_relative_paths=[".claude/hooks/stop/stop-daecore-write-nudge.js"])

    assert report.issue_count == 0
