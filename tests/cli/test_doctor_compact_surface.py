"""Public Doctor output stays compact, actionable, and mode-independent."""

from __future__ import annotations

from types import SimpleNamespace

from daecore.cli import daemon_commands, exit_codes
from daecore.cli.parser.builder import build_parser
from daecore.doctor.signals import DoctorFinding


def _args(project_root, **overrides):
    values = {
        "json": False,
        "fix": False,
        "yes": False,
        "dry_run": False,
        "project_root": project_root,
        "all": False,
        "verbose": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _run(monkeypatch, capsys, tmp_path, checks):
    config = SimpleNamespace(memory_root=tmp_path / "memory")
    monkeypatch.setattr(daemon_commands, "_doctor_global_config", lambda _args: config)
    monkeypatch.setattr(
        "daecore.doctor.checks.run_all_checks",
        lambda *_args, **_kwargs: (checks, {}),
    )
    code = daemon_commands.cmd_doctor(_args(tmp_path))
    return code, capsys.readouterr().out


def test_doctor_parser_has_no_three_state_public_mode():
    parser = build_parser()

    try:
        parser.parse_args(["doctor", "--three-state"])
    except SystemExit as exc:
        assert exc.code == exit_codes.USAGE
    else:  # pragma: no cover - explicit contract failure
        raise AssertionError("--three-state must not remain a public Doctor option")


def test_meta_store_does_not_switch_doctor_to_specialist_jargon(
    monkeypatch, capsys, tmp_path,
):
    (tmp_path / "memory").mkdir()
    (tmp_path / "meta.enc").write_bytes(b"present")
    checks = [
        DoctorFinding("python", "OK", "Python is supported"),
        DoctorFinding("schema", "FAIL", "Index schema needs migration"),
    ]

    code, output = _run(monkeypatch, capsys, tmp_path, checks)

    assert code == exit_codes.FAILED
    assert "schema" in output
    assert "Index schema needs migration" in output
    assert "Archon" not in output
    assert "BREACH SIGNAL" not in output
    assert "ESCALATION" not in output


def test_default_groups_by_section_with_severity_order_inside(
    monkeypatch, capsys, tmp_path,
):
    # Grouped layout: fixed section order carries the page structure, and
    # severity (ACTIVATION > FAIL > WARN) orders rows WITHIN each section —
    # global severity interleaving would tear related findings apart.
    checks = [
        DoctorFinding("gpu", "WARN", "Optional acceleration is unavailable"),
        DoctorFinding("schema", "FAIL", "Index schema needs migration"),
        DoctorFinding("classifier", "ACTIVATION", "Classifier is not staged"),
    ]

    code, output = _run(monkeypatch, capsys, tmp_path, checks)

    assert code == exit_codes.FAILED
    assert output.index("Models & acceleration") < output.index("classifier")
    assert output.index("classifier") < output.index("GPU acceleration")
    assert output.index("GPU acceleration") < output.index("Index & retrieval")
    assert output.index("Index & retrieval") < output.index("schema")


def test_default_offers_doctor_fix_only_for_doctor_owned_repairs(
    monkeypatch, capsys, tmp_path,
):
    manual = [DoctorFinding("schema", "FAIL", "Run daecore refresh --all")]
    _code, manual_output = _run(monkeypatch, capsys, tmp_path, manual)
    assert "daecore doctor --fix" not in manual_output

    fixable = [DoctorFinding("gpu", "WARN", "GPU runtime can be staged")]
    _code, fixable_output = _run(monkeypatch, capsys, tmp_path, fixable)
    assert "daecore doctor --fix" in fixable_output


def test_default_suppresses_pending_schema_migration_duplicate(
    monkeypatch, capsys, tmp_path,
):
    checks = [
        DoctorFinding(
            'pending-migrations', 'WARN',
            'data migration required for schema — run `daecore refresh --all`',
            payload={'rules': ['schema'], 'commands': ['daecore refresh --all']},
        ),
        DoctorFinding(
            'schema', 'FAIL',
            'schema 14 is stale — run `daecore refresh --all`',
        ),
    ]

    code, output = _run(monkeypatch, capsys, tmp_path, checks)

    assert code == exit_codes.FAILED
    assert output.count('daecore refresh --all') == 1
    assert 'pending-migrations' not in output
    assert 'warning' not in output


def test_default_uses_plain_labels_for_internal_check_ids(
    monkeypatch, capsys, tmp_path,
):
    checks = [
        DoctorFinding(
            'projection-outbox-lag', 'ACTIVATION',
            'One memory update is blocked.',
        ),
        DoctorFinding(
            'live-reindex-watcher', 'WARN',
            'Automatic source updates are paused.',
        ),
    ]

    _code, output = _run(monkeypatch, capsys, tmp_path, checks)

    assert 'memory indexing backlog' in output
    assert 'automatic source updates' in output
    assert 'projection-outbox-lag' not in output
    assert 'live-reindex-watcher' not in output
