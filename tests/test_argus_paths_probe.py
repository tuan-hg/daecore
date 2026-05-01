import json
import os

from daecore.config import _companion_paths_probe, load_config


def test_returns_none_when_no_settings_file(tmp_path):
    (tmp_path / ".git").mkdir()
    assert _companion_paths_probe(tmp_path) is None


def test_returns_paths_when_valid(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".companion").mkdir()
    (tmp_path / ".companion" / "settings.json").write_text(
        json.dumps({"version": 1, "paths": {"decisions": {"platform": "docs/decisions"}}}),
        encoding="utf-8",
    )

    assert _companion_paths_probe(tmp_path) == {"decisions": {"platform": "docs/decisions"}}


def test_returns_none_on_malformed_json(tmp_path, capsys):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".companion").mkdir()
    (tmp_path / ".companion" / "settings.json").write_text("{ invalid", encoding="utf-8")

    assert _companion_paths_probe(tmp_path) is None
    assert "daecore: ignoring malformed" in capsys.readouterr().err


def test_returns_none_on_unsupported_version(tmp_path, capsys):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".companion").mkdir()
    (tmp_path / ".companion" / "settings.json").write_text(
        json.dumps({"version": 999, "paths": {}}),
        encoding="utf-8",
    )

    assert _companion_paths_probe(tmp_path) is None
    assert "unsupported version" in capsys.readouterr().err


def test_walks_up_from_subdirectory(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".companion").mkdir()
    (tmp_path / ".companion" / "settings.json").write_text(
        json.dumps({"version": 1, "paths": {"handoffs": ".handoffs"}}),
        encoding="utf-8",
    )
    subdir = tmp_path / "deep" / "nested"
    subdir.mkdir(parents=True)

    assert _companion_paths_probe(subdir) == {"handoffs": ".handoffs"}


def test_load_config_uses_companion_paths_only_when_no_daecore_toml_exists(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".companion").mkdir()
    (tmp_path / ".companion" / "settings.json").write_text(
        json.dumps(
            {
                "version": 1,
                "paths": {
                    "decisions": {"platform": "docs/decisions"},
                    "agents": {
                        "logs": "docs/logs",
                        "lessons": "docs/logs/lessons.md",
                        "errors_resolved": "docs/logs/errors.md",
                    },
                    "handoffs": ".handoffs",
                },
            }
        ),
        encoding="utf-8",
    )

    old_config = os.environ.pop("DAECORE_CONFIG", None)
    try:
        cfg = load_config(repo_root=tmp_path)
    finally:
        if old_config is not None:
            os.environ["DAECORE_CONFIG"] = old_config
    source_paths = {source.name: source.path for source in cfg.sources}

    assert source_paths["lessons"] == "docs/logs/lessons.md"
    assert source_paths["errors"] == "docs/logs/errors.md"
    assert source_paths["decisions"] == "docs/decisions"
    assert source_paths["handoffs"] == ".handoffs"
