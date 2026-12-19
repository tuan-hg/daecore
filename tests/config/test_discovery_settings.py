"""Workspace settings, eligible paths, and the owners actually published."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from daecore.config import (
    Config,
    ConfigError,
    DiscoveryConfig,
)
from tests._authority_fixtures import write_authority
from tests._config_factory import config_section
from tests._helpers.embedders import FakeEmbedder

# Run every test in this module under the registered store+index write capability; index builds and
# store seeding reach guarded writers that refuse without an admitted operation.
pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')


_INDEX_KEY = b"h" * 32


def _write(root: Path, rel: str, body: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding="utf-8")
    return p


def _entry(wsid: str, root: Path, name: str):
    from daecore.workspace.registry import WorkspaceEntry
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
        added_at="2026-06-20T00:00:00Z",
    )


def _docs_source(wsid: str, *exceptions: str) -> str:
    patterns = ', '.join(f'"{pattern}"' for pattern in ('/*.md', *exceptions))
    return (
        f'[[workspace."{wsid}".sources]]\n'
        f'name = "docs"\npath = "docs"\nfiles = [{patterns}]'
    )


def _stanza_workspace(
    monkeypatch, tmp_path, *,
    wsid: str = "ws-a",
    sources: str = "",
    ignore: tuple[str, ...] = (),
    enabled: bool | None = None,
    global_ignore: tuple[str, ...] = (),
) -> Path:
    """Isolated home + registered workspace + its authority stanza.

    Returns the workspace root. Resolution reads only the authority file;
    tests author repo documents separately.
    """
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)

    from tests._helpers.workspace_registry import register_workspace
    register_workspace(_entry(wsid, repo, repo.name))

    body_parts: list[str] = []
    if ignore:
        pats = ", ".join(f'"{p}"' for p in ignore)
        body_parts.append(
            f'[workspace."{wsid}".ignore]\npatterns = [{pats}]'
        )
    if enabled is not None:
        body_parts.append(
            f'[workspace."{wsid}".discovery]\nenabled = {str(enabled).lower()}'
        )
    if sources:
        body_parts.append(sources)
    write_authority(
        home,
        workspace_ids=(wsid,),
        global_ignore=global_ignore,
        stanza_bodies={wsid: "\n".join(body_parts)},
    )
    return repo


_PROSE_A = (
    "# Doc A\n\nA genuine knowledge document with several sentences of real\n"
    "explanatory content spread across multiple lines of varying length.\n"
)
_PROSE_B = (
    "# Doc B\n\nAnother real documentation body: a genuine second knowledge\n"
    "document rather than a duplicate fixture.\n"
)
_STRAY_PROSE = (
    "# Stray note\n\nRoot-level prose outside any declared source, which only\n"
    "the discovery lane can take.\n"
)


# ---------------------------------------------------------------------------
# Loader-level: DiscoveryConfig / the [discovery] parse
# ---------------------------------------------------------------------------


def test_discovery_defaults_to_enabled():
    # Full-equality assertion against the bare default also pins
    # enabled_explicit=False for the absent-`[discovery]`-table case.
    assert config_section('discovery', {}) == DiscoveryConfig(enabled=True)


def test_discovery_config_parses_false():
    # An explicit `enabled = false` resolves enabled=False AND records that
    # the operator made the choice (enabled_explicit=True) -- either value
    # of an explicitly-set key counts as "the operator decided".
    assert config_section('discovery', {"enabled": False}) == DiscoveryConfig(
        enabled=False, enabled_explicit=True,
    )


def test_discovery_config_rejects_non_bool_string():
    with pytest.raises(ConfigError, match="discovery.enabled must be a boolean"):
        config_section('discovery', {"enabled": "false"})


def test_discovery_config_enabled_explicit_true_for_explicit_true():
    # The one case where the explicit value coincides with the class
    # default: `enabled_explicit` must still read True here, since it is
    # driven by KEY PRESENCE (`'enabled' in d`), not by "value differs from
    # default" -- an operator who explicitly enabled discovery must
    # still be recognized as having chosen, so the doctor notice self-silences.
    c = config_section('discovery', {"enabled": True})
    assert c.enabled is True
    assert c.enabled_explicit is True


def test_discovery_config_enabled_explicit_false_when_key_absent_but_table_present():
    # A `[discovery]` table that carries some OTHER (future) knob but no
    # `enabled` key: `d` is non-empty (skips the `if not d` early return),
    # yet `enabled` is still standing on its class default, not an operator
    # choice -- enabled_explicit must read False.
    c = config_section('discovery', {"some_future_knob": 1})
    assert c.enabled is True
    assert c.enabled_explicit is False


def test_config_discovery_field_has_safe_default_for_bare_construction():
    """A `Config(...)` built without `discovery=` (existing callers, hand-built
    sub-configs, tests) must keep working -- the field is defaulted."""
    cfg = Config(
        repo_root=Path("."),
        config_path=None,
        index_path=Path("./index.db"),
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
        reranker_model="y",
        sources=(),
    )
    assert cfg.discovery == DiscoveryConfig()
    assert cfg.discovery.enabled is True



def _look(root):
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.eligibility.survey_walk import survey_workspace
    from daecore.ignore_policy import WorkspaceIgnore

    policy = resolve_workspace_policy(load_authority_document(), 'ws-a')
    look = survey_workspace(root, declarations=policy.sources, discovers=policy.discovery.enabled,
                            ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns))
    assert look.complete
    return {path: (seen.lane, seen.source_name) for path, seen in look.files.items()}


@pytest.mark.parametrize('enabled', [None, True, False])
@pytest.mark.parametrize('declares', [False, True])
def test_settings_select_the_two_lanes_without_reading_the_files(tmp_path, monkeypatch, enabled, declares):
    from daecore.retrieval import embedders

    stanza = _docs_source("ws-a", "!excluded.md") if declares else ""
    repo = _stanza_workspace(monkeypatch, tmp_path, enabled=enabled, sources=stanza,
                            ignore=("docs/", "ignored.md"), global_ignore=("global.md",))
    for name in ("docs/guide.md", "docs/excluded.md", "stray.md", "ignored.md", "global.md"):
        _write(repo, name, _PROSE_A)
    _write(repo, ".daecoreignore", "stray.md")
    _write(repo, "daecore.toml", "[discovery]\\nenabled=false")
    expected = {"docs/guide.md": ("declared", "docs")} if declares else {}
    if enabled is not False:
        expected["stray.md"] = ("discovered", None)
    with mock.patch.object(embedders, "make_embedder", side_effect=AssertionError("selection loaded a model")):
        assert _look(repo) == expected


def test_registry_signature_needs_no_survey(tmp_path, monkeypatch):
    from daecore.config import load_config
    from daecore.eligibility import survey_walk

    repo = _stanza_workspace(monkeypatch, tmp_path, sources=_docs_source("ws-a"))
    with mock.patch.object(survey_walk, "survey_workspace", side_effect=AssertionError("signature walked files")):
        assert load_config(repo_root=repo).registry_signature


def test_hybrid_discovery_remainder_indexes_to_real_chunks(tmp_path, monkeypatch, controlled_embedder_assets):
    import os

    from daecore.config import load_config
    from daecore.retrieval import embedders, rebuild
    from daecore.workspace.registry import load_registry

    repo = _stanza_workspace(
        monkeypatch, tmp_path, wsid="ws-e2e", sources=_docs_source("ws-e2e"),
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)

    cfg = load_config(repo_root=repo)
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=FakeEmbedder(dim=768, value=1.0)
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        rebuild.build_global_index(
            cfg,
            load_registry(),
            target_encryption_key=_INDEX_KEY,
        )

    # The build installs an encrypted generation; use the posture-aware reader.
    from daecore.storage.index import connections
    conn = connections.open_db_readonly(cfg.index_path, encryption_key=_INDEX_KEY)
    try:
        paths = {
            r[0] for r in conn.execute(
                "SELECT DISTINCT source_path FROM chunks WHERE workspace_id='ws-e2e'"
            )
        }
    finally:
        conn.close()
    joined = " ".join(paths)
    assert "a.md" in joined, "declared source must still index to real chunk rows"
    assert "STRAY.md" in joined, (
        "the discovery-lane remainder must ALSO become real chunk rows, not "
        "just resolve at the Config level"
    )
