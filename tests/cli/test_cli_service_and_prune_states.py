"""Narrow state evidence for CLI leaves that otherwise lack handler tests."""
from __future__ import annotations

import builtins
import json
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes


def _console_args(**overrides):
    args = SimpleNamespace(
        host="127.0.0.1",
        port=7423,
        allow_remote=False,
        demo=False,
        dev=False,
        no_open=True,
    )
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


def test_console_starts_without_index_when_not_seeding_demo(monkeypatch, capsys):
    import uvicorn

    import daecore.ui as ui
    from daecore.cli.ui_commands import cmd_ui

    calls = []
    monkeypatch.setattr(ui, "create_app", lambda: object())
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda app, **kwargs: calls.append((app, kwargs)),
    )

    assert cmd_ui(_console_args()) == exit_codes.OK
    assert calls and calls[0][1]["host"] == "127.0.0.1"
    rendered = capsys.readouterr().err
    assert 'starting Daecore Console' in rendered
    assert 'complete' not in rendered.lower()
    assert '0.0s' not in rendered


def test_console_missing_ui_dependency_is_designed_failure(monkeypatch, capsys):
    from daecore.cli.ui_commands import cmd_ui

    real_import = builtins.__import__

    def _missing_uvicorn(name, *args, **kwargs):
        if name == "uvicorn":
            raise ImportError("uvicorn unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _missing_uvicorn)

    assert cmd_ui(_console_args()) == exit_codes.FAILED
    assert "requires the [ui] extras" in capsys.readouterr().err


def test_console_refuses_remote_bind_without_explicit_override():
    from daecore.cli.ui_commands import cmd_ui

    with pytest.raises(SystemExit) as exc:
        cmd_ui(_console_args(host="0.0.0.0"))

    assert exc.value.code == exit_codes.USAGE


@pytest.mark.parametrize(
    "failure",
    [OSError("address already in use"), KeyboardInterrupt()],
    ids=["bind-failure", "interrupt"],
)
def test_console_service_failure_reaches_shared_dispatch_boundary(
    monkeypatch, failure, capsys,
):
    import uvicorn

    import daecore.ui as ui
    from daecore.cli.ui_commands import cmd_ui

    monkeypatch.setattr(ui, "create_app", lambda: object())
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
    )

    with pytest.raises(type(failure), match=str(failure) or None):
        cmd_ui(_console_args())

    rendered = capsys.readouterr().err
    assert 'starting Daecore Console' in rendered
    assert 'serving Daecore Console' not in rendered
    assert 'running Daecore Console' not in rendered


def _prune_action(tmp_path):
    return SimpleNamespace(
        path=tmp_path / "stale-backup",
        kind="backup",
        bytes=17,
        reason="superseded",
    )


def test_prune_empty_and_preview_states_do_not_delete(monkeypatch, tmp_path, capsys):
    from daecore.cli import prune_commands

    monkeypatch.setattr(prune_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(prune_commands, "plan_prune", lambda _home: [])
    monkeypatch.setattr(
        prune_commands,
        "execute_prune",
        lambda _actions: pytest.fail("empty state must not execute"),
    )
    assert prune_commands.cmd_prune(SimpleNamespace(apply=False)) == exit_codes.OK
    output = capsys.readouterr().out
    assert "nothing to prune" in output
    assert "lifecycle:" not in output
    assert "0.0s" in output

    action = _prune_action(tmp_path)
    monkeypatch.setattr(prune_commands, "plan_prune", lambda _home: [action])
    assert prune_commands.cmd_prune(SimpleNamespace(apply=False)) == exit_codes.OK
    output = capsys.readouterr().out
    assert "re-run with --apply" in output
    assert "lifecycle:" not in output
    assert not action.path.exists()


def test_prune_apply_executes_the_planned_artifacts(monkeypatch, tmp_path, capsys):
    from daecore.cli import prune_commands

    action = _prune_action(tmp_path)
    monkeypatch.setattr(prune_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(prune_commands, "plan_prune", lambda _home: [action])
    monkeypatch.setattr(
        prune_commands,
        "execute_prune",
        lambda actions: {
            "deleted": len(actions),
            "skipped": 0,
            "bytes_reclaimed": sum(item.bytes for item in actions),
        },
    )

    assert prune_commands.cmd_prune(SimpleNamespace(apply=True)) == exit_codes.OK
    output = capsys.readouterr().out
    assert "pruned 1" in output
    assert output.count("lifecycle: daecore store prune") == 1
    assert output.count("  Success! —") == 1


@pytest.mark.parametrize(
    "failure",
    [OSError("prune disk unavailable"), KeyboardInterrupt()],
    ids=["external-failure", "interrupt"],
)
def test_prune_failure_reaches_shared_dispatch_boundary(
    monkeypatch, tmp_path, failure,
):
    from daecore.cli import prune_commands

    monkeypatch.setattr(prune_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(
        prune_commands,
        "plan_prune",
        lambda _home: (_ for _ in ()).throw(failure),
    )

    with pytest.raises(type(failure), match=str(failure) or None):
        prune_commands.cmd_prune(SimpleNamespace(apply=True))


@pytest.mark.parametrize("verb", ["log", "feedback-list"])
def test_archon_read_commands_return_empty_without_audit_stores(
    tmp_path, capsys, verb,
):
    from daecore.cli import archon_commands

    if verb == "log":
        code = archon_commands.cmd_archon_log(
            SimpleNamespace(
                home=str(tmp_path), kind=None, since=None, limit=None, format="json",
            )
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["rows"] == []
    else:
        code = archon_commands.cmd_feedback_list(
            SimpleNamespace(
                home=str(tmp_path), limit=50, project_id=None,
                all_projects=False, format="json",
            )
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["global"] == []
        assert payload["projects"] == {}
    assert code == exit_codes.OK


def test_archon_feedback_submit_requires_initialized_audit_store(tmp_path, capsys):
    from daecore.cli.archon_commands import cmd_feedback_submit

    code = cmd_feedback_submit(SimpleNamespace(
        home=str(tmp_path),
        kind="general",
        source="operator",
        content="feedback",
        target_memory_id=None,
        project_id=None,
        format="json",
    ))

    assert code == exit_codes.USAGE
    assert "daemon not initialized" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize(
    "verb", ["acknowledge", "log", "feedback-list", "feedback-submit"]
)
def test_archon_keystore_failure_is_designed_command_error(
    monkeypatch, tmp_path, capsys, verb,
):
    from daecore.cli import archon_commands

    (tmp_path / "meta.enc").touch()
    monkeypatch.setattr(
        archon_commands,
        "_resolve_master_key",
        lambda _home: (_ for _ in ()).throw(RuntimeError("keystore locked")),
    )
    common = {"home": str(tmp_path), "format": "json"}
    if verb == "acknowledge":
        code = archon_commands.cmd_breach_acknowledge(SimpleNamespace(
            **common,
            acknowledge_breach=True,
            reason="operator-reviewed incident",
            non_interactive=True,
            confirm_sentence=archon_commands.BREACH_ACKNOWLEDGE_SENTENCE,
        ))
    elif verb == "log":
        code = archon_commands.cmd_archon_log(SimpleNamespace(
            **common, kind=None, since=None, limit=None,
        ))
    elif verb == "feedback-list":
        code = archon_commands.cmd_feedback_list(SimpleNamespace(
            **common, limit=50, project_id=None, all_projects=False,
        ))
    else:
        code = archon_commands.cmd_feedback_submit(SimpleNamespace(
            **common,
            kind="general",
            source="operator",
            content="feedback",
            target_memory_id=None,
            project_id=None,
        ))

    assert code == exit_codes.USAGE
    assert "keystore locked" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize(
    ("verb", "expected_code", "detail"),
    [
        ("anchor", exit_codes.USAGE, "nothing to export"),
        ("chain", exit_codes.OK, "no Archon chains found"),
        ("checkpoint", exit_codes.OK, "no checkpoints to verify"),
        ("inclusion", exit_codes.USAGE, "nothing to prove"),
    ],
)
def test_verify_commands_report_uninitialized_home_truthfully(
    tmp_path, capsys, verb, expected_code, detail,
):
    from daecore.cli import verify_commands

    args = SimpleNamespace(
        home=str(tmp_path),
        format="json",
        output=str(tmp_path / "anchor.json"),
        to="file",
        decision_id="missing-decision",
        against=None,
        segment=None,
    )
    handlers = {
        "anchor": verify_commands.cmd_anchor_export,
        "chain": verify_commands.cmd_verify_chain,
        "checkpoint": verify_commands.cmd_verify_checkpoint,
        "inclusion": verify_commands.cmd_verify_inclusion,
    }

    assert handlers[verb](args) == expected_code
    assert detail in json.dumps(json.loads(capsys.readouterr().out))


@pytest.mark.parametrize(
    "verb", ["anchor", "chain", "checkpoint", "inclusion"]
)
def test_verify_commands_render_keystore_failure_as_designed_error(
    monkeypatch, tmp_path, capsys, verb,
):
    from daecore.cli import verify_commands

    (tmp_path / "meta.enc").touch()
    monkeypatch.setattr(
        verify_commands,
        "_resolve_master_key",
        lambda _home: (_ for _ in ()).throw(RuntimeError("keystore locked")),
    )
    args = SimpleNamespace(
        home=str(tmp_path),
        format="json",
        output=str(tmp_path / "anchor.json"),
        to="file",
        decision_id="missing-decision",
        against=None,
        segment=None,
    )
    handlers = {
        "anchor": verify_commands.cmd_anchor_export,
        "chain": verify_commands.cmd_verify_chain,
        "checkpoint": verify_commands.cmd_verify_checkpoint,
        "inclusion": verify_commands.cmd_verify_inclusion,
    }

    assert handlers[verb](args) == exit_codes.USAGE
    assert "keystore locked" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize(
    ("history", "expected"),
    [([], "no auto-update events recorded"),
     ([{"timestamp": "2026-07-13T00:00:00Z", "target_version": "0.2.0"}],
      "0.2.0")],
    ids=["empty", "populated"],
)
def test_version_reports_optional_update_history(
    monkeypatch, capsys, history, expected,
):
    from daecore.cli import daemon_commands
    from daecore.daemon import auto_update

    monkeypatch.setattr(daemon_commands, "_daecore_version", lambda: "0.1.0")
    monkeypatch.setattr(auto_update, "read_update_history", lambda limit: history)

    assert daemon_commands.cmd_version(SimpleNamespace(limit=5)) == exit_codes.OK
    assert expected in capsys.readouterr().out


@pytest.mark.parametrize(
    "failure", [OSError("history unavailable"), KeyboardInterrupt()],
    ids=["external-failure", "interrupt"],
)
def test_version_history_failure_reaches_shared_dispatch_boundary(
    monkeypatch, failure,
):
    from daecore.cli import daemon_commands
    from daecore.daemon import auto_update

    monkeypatch.setattr(daemon_commands, "_daecore_version", lambda: "0.1.0")
    monkeypatch.setattr(
        auto_update,
        "read_update_history",
        lambda limit: (_ for _ in ()).throw(failure),
    )

    with pytest.raises(type(failure), match=str(failure) or None):
        daemon_commands.cmd_version(SimpleNamespace(limit=5))


def test_verify_events_empty_home_is_valid_zero_state(tmp_path, capsys):
    from daecore.cli.event_commands import cmd_verify_events

    assert cmd_verify_events(
        SimpleNamespace(home=str(tmp_path), format="json")
    ) == exit_codes.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["records_checked"] == 0
    assert payload["files_checked"] == 0


@pytest.mark.parametrize(
    "failure", [OSError("anchor destination unavailable"), KeyboardInterrupt()],
    ids=["external-failure", "interrupt"],
)
def test_anchor_export_write_failure_reaches_shared_dispatch_boundary(
    monkeypatch, tmp_path, failure,
):
    from daecore.archon import transparency
    from daecore.cli import verify_commands
    from daecore.storage import meta_store

    class _Meta:
        @staticmethod
        def latest_checkpoint():
            return {"checkpoint_id": "ckpt-1"}

        @staticmethod
        def close():
            return None

    (tmp_path / "meta.enc").touch()
    monkeypatch.setattr(verify_commands, "_resolve_master_key", lambda _home: b"k" * 32)
    monkeypatch.setattr(meta_store, "open_meta_store", lambda _home, _key: _Meta())
    monkeypatch.setattr(transparency, "derive_signing_seed", lambda _key: b"s" * 32)
    monkeypatch.setattr(
        transparency, "public_key_hex_for_seed", lambda _seed: "00" * 32
    )
    monkeypatch.setattr(
        transparency,
        "export_anchor_to_file",
        lambda **_kwargs: (_ for _ in ()).throw(failure),
    )
    args = SimpleNamespace(
        home=str(tmp_path),
        format="json",
        output=str(tmp_path / "anchor.json"),
        to="file",
    )

    with pytest.raises(type(failure), match=str(failure) or None):
        verify_commands.cmd_anchor_export(args)
