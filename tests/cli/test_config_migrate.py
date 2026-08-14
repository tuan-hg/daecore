"""`_config-migrate` — the update-owned schema-v2 authority migration bridge.

Fixture-home drills for the hidden bridge verb: fresh homes, established
registries without files, legacy repo daecore.toml/.daecoreignore import,
installation-wide key conflicts, the ignore-vs-declared overlap hard prompt,
byte-preserving stanza appends on v2 bases, and the report-only --check mode
`daecore update` uses as its currency probe.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes
from daecore.paths import home
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
    registry_path,
)
from tests._authority_fixtures import write_authority


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    (tmp_path / 'home').mkdir()
    return tmp_path


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    """Direct handler calls run under the same scope dispatch would open."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli._config_migrate', initiator=Initiator.CLI):
        yield


def _cmd(**kw) -> int:
    from daecore.cli.config_migrate import cmd_config_migrate

    args = SimpleNamespace(apply=False, check=False, interactive=False)
    for key, value in kw.items():
        setattr(args, key, value)
    return cmd_config_migrate(args)


def _register(wsid: str, root: Path, name: str | None = None):
    root.mkdir(parents=True, exist_ok=True)
    return register_workspace(WorkspaceEntry(
        workspace_id=wsid,
        display_name=name or wsid,
        root_path=str(root),
        added_at='2026-08-13T00:00:00Z',
    ))


def _v1_repo_toml(root: Path, *, extra: str = '') -> None:
    (root / 'daecore.toml').write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'glob = "*.md"\nrecursive = true\n' + extra,
        encoding='utf-8',
    )


def _authority_bytes() -> bytes:
    return (home() / 'daecore.toml').read_bytes()


def _check_payload(capsys) -> dict:
    out = capsys.readouterr().out
    return json.loads(out)


# ---------------------------------------------------------------------------
# --check: report-only currency probe
# ---------------------------------------------------------------------------

def test_check_reports_needed_without_writing(capsys, tmp_path):
    _register('ws-a', tmp_path / 'a')

    rc = _cmd(check=True)

    payload = _check_payload(capsys)
    assert payload['ok'] is True
    assert payload['needed'] is True
    assert rc == exit_codes.DRIFT
    # Report-only: the probe must never create the authority file.
    assert not (home() / 'daecore.toml').exists()


def test_check_on_converged_installation_reports_not_needed(capsys, tmp_path):
    _register('ws-a', tmp_path / 'a')
    write_authority(home(), workspace_ids=('ws-a',))

    rc = _cmd(check=True)

    payload = _check_payload(capsys)
    assert (payload['ok'], payload['needed']) == (True, False)
    assert rc == exit_codes.OK


# ---------------------------------------------------------------------------
# fresh home
# ---------------------------------------------------------------------------

def test_fresh_home_apply_writes_template_and_recovery():
    rc = _cmd(apply=True)

    assert rc == exit_codes.OK
    from daecore.config.authority import load_authority_document

    doc = load_authority_document()
    assert doc.stanzas == {}
    # The packaged template ships the noise ignore defaults.
    assert doc.global_ignore_patterns
    assert (home() / 'daecore.toml.last-valid').read_bytes() == _authority_bytes()


def test_apply_is_idempotent_on_a_converged_installation(tmp_path):
    _register('ws-a', tmp_path / 'a')
    write_authority(home(), workspace_ids=('ws-a',))
    before = _authority_bytes()

    rc = _cmd(apply=True)

    assert rc == exit_codes.OK
    assert _authority_bytes() == before


# ---------------------------------------------------------------------------
# established registry, no legacy files
# ---------------------------------------------------------------------------

def test_established_no_files_apply_authors_stanzas_and_drops_sources_origin(tmp_path):
    _register('ws-a', tmp_path / 'a', 'alpha')
    _register('ws-b', tmp_path / 'b', 'bravo')
    # A pre-migration registry may still carry the retired field textually.
    text = registry_path().read_text(encoding='utf-8')
    text = text.replace(
        'display_name = "alpha"',
        'display_name = "alpha"\nsources_origin = "autodetect"',
    )
    registry_path().write_text(text, encoding='utf-8')

    rc = _cmd(apply=True)

    assert rc == exit_codes.OK
    from daecore.config.authority import (
        load_authority_document,
        validate_against_registry,
    )

    doc = load_authority_document()
    assert set(doc.stanzas) == {'ws-a', 'ws-b'}
    validate_against_registry(doc, load_registry())
    assert 'sources_origin' not in registry_path().read_text(encoding='utf-8')
    assert (home() / 'daecore.toml.last-valid').read_bytes() == _authority_bytes()


# ---------------------------------------------------------------------------
# legacy repo files import (one-time, then inert)
# ---------------------------------------------------------------------------

def test_legacy_repo_files_migrate_into_stanza_then_stay_inert(tmp_path):
    root = tmp_path / 'legacy'
    _register('ws-legacy', root)
    _v1_repo_toml(root, extra='\n[discovery]\ncascade = false\n')
    (root / 'docs').mkdir()
    (root / 'docs' / 'a.md').write_text('# A\n\nBody.\n', encoding='utf-8')
    (root / '.daecoreignore').write_text(
        '# legacy patterns\n*.log\n!keep.log\n', encoding='utf-8',
    )

    rc = _cmd(apply=True)

    assert rc == exit_codes.OK
    from daecore.config.authority import load_authority_document

    doc = load_authority_document()
    stanza = doc.stanzas['ws-legacy']
    assert [s.name for s in stanza.sources] == ['docs']
    assert (stanza.cascade, stanza.cascade_explicit) == (False, True)
    assert stanza.ignore_patterns == ('*.log', '!keep.log')

    # The repo files are permanently inert after the one-time import.
    before = _authority_bytes()
    (root / 'daecore.toml').write_text('{ definitely not toml', encoding='utf-8')
    (root / '.daecoreignore').write_text('docs/\n', encoding='utf-8')
    assert load_authority_document().content_sha256 == doc.content_sha256
    assert _authority_bytes() == before


def test_v1_global_file_operator_values_are_preserved(tmp_path):
    _register('ws-a', tmp_path / 'a')
    (home() / 'daecore.toml').write_text(
        'schema_version = 1\n\n[setup.daemon]\nport = 7500\n', encoding='utf-8',
    )

    rc = _cmd(apply=True)

    assert rc == exit_codes.OK
    from daecore.config.authority import load_authority_document
    from daecore.setup.config import load_setup_config

    doc = load_authority_document()
    assert set(doc.stanzas) == {'ws-a'}
    assert doc.global_ignore_patterns  # template noise defaults carried
    assert load_setup_config().daemon_port == 7500


def test_repo_installation_tables_beyond_geometry_are_migrated(tmp_path):
    root = tmp_path / 'legacy-settings'
    _register('ws-legacy', root)
    _v1_repo_toml(
        root,
        extra=(
            '\n[mcp]\nrate_limit_per_min = 75\n'
            '\n[maintenance]\ninterval_sec = 1800\n'
            '\n[setup.daemon]\nport = 7555\n'
        ),
    )
    (root / 'docs').mkdir()
    (root / 'docs' / 'a.md').write_text('# A\n\nBody.\n', encoding='utf-8')

    rc = _cmd(apply=True)

    assert rc == exit_codes.OK
    from daecore.config import load_config
    from daecore.setup.config import load_setup_config

    configured = load_config()
    assert configured.mcp.rate_limit_per_min == 75
    assert configured.maintenance.interval_sec == 1800
    assert load_setup_config().daemon_port == 7555


# ---------------------------------------------------------------------------
# installation-wide key conflicts across repo tomls
# ---------------------------------------------------------------------------

def test_installation_wide_conflict_stops_noninteractive(tmp_path, capsys):
    root_a, root_b = tmp_path / 'a', tmp_path / 'b'
    _register('ws-a', root_a)
    _register('ws-b', root_b)
    _v1_repo_toml(root_a, extra='\n[embedder]\nmodel = "model-alpha"\n')
    _v1_repo_toml(root_b, extra='\n[embedder]\nmodel = "model-bravo"\n')

    rc = _cmd(apply=True)

    assert rc == exit_codes.FAILED
    assert 'embedder' in capsys.readouterr().err
    assert not (home() / 'daecore.toml').exists()


# ---------------------------------------------------------------------------
# ignore-suppresses-declared-source overlap: the hard prompt
# ---------------------------------------------------------------------------

def _overlap_workspace(tmp_path) -> Path:
    root = tmp_path / 'overlap'
    _register('ws-overlap', root)
    _v1_repo_toml(root)
    docs = root / 'docs'
    docs.mkdir()
    (docs / 'a.md').write_text('# A\n\nBody.\n', encoding='utf-8')
    (docs / 'secret.md').write_text('# S\n\nBody.\n', encoding='utf-8')
    (root / '.daecoreignore').write_text('docs/secret.md\n', encoding='utf-8')
    return root


def test_overlap_stops_noninteractive_with_report(tmp_path, capsys):
    _overlap_workspace(tmp_path)

    rc = _cmd(apply=True)

    assert rc == exit_codes.FAILED
    err = capsys.readouterr().err
    assert 'secret.md' in err
    assert not (home() / 'daecore.toml').exists()


def test_overlap_interactive_exclude_choice_adds_exclude_glob(tmp_path, monkeypatch):
    _overlap_workspace(tmp_path)
    monkeypatch.setattr(
        'daecore.cli.config_migrate.sys.stdin',
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setattr('builtins.input', lambda: 'n')

    rc = _cmd(apply=True, interactive=True)

    assert rc == exit_codes.OK
    from daecore.config.authority import load_authority_document

    stanza = load_authority_document().stanzas['ws-overlap']
    (source,) = stanza.sources
    assert 'docs/secret.md' in source.exclude_globs


def test_overlap_exclusion_escapes_literal_glob_metacharacters(
    tmp_path, monkeypatch,
):
    root = tmp_path / 'overlap-metachar'
    _register('ws-overlap', root)
    _v1_repo_toml(root)
    docs = root / 'docs'
    docs.mkdir()
    literal = docs / '[draft].md'
    literal.write_text('# Draft\n\nBody.\n', encoding='utf-8')
    (root / '.daecoreignore').write_text('docs/*\n', encoding='utf-8')
    monkeypatch.setattr(
        'daecore.cli.config_migrate.sys.stdin',
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setattr('builtins.input', lambda: 'n')

    assert _cmd(apply=True, interactive=True) == exit_codes.OK

    from daecore.config.authority import load_authority_document
    from daecore.parsers import expand_paths

    (source,) = load_authority_document().stanzas['ws-overlap'].sources
    assert source.exclude_globs == ('docs/[[]draft].md',)
    assert expand_paths(
        source.path,
        source.path_glob,
        source.glob,
        source.recursive,
        root,
        exclude_globs=source.exclude_globs,
    ) == []


def test_overlap_interactive_index_choice_keeps_file_declared(tmp_path, monkeypatch, capsys):
    _overlap_workspace(tmp_path)
    monkeypatch.setattr(
        'daecore.cli.config_migrate.sys.stdin',
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setattr('builtins.input', lambda: 'y')

    rc = _cmd(apply=True, interactive=True)

    assert rc == exit_codes.OK
    from daecore.config.authority import load_authority_document

    stanza = load_authority_document().stanzas['ws-overlap']
    (source,) = stanza.sources
    assert not source.exclude_globs
    # The old-vs-new declared file-set comparison is printed.
    assert 'declared file-set' in capsys.readouterr().err


# ---------------------------------------------------------------------------
# v2 base: append only what is missing, byte-preserving
# ---------------------------------------------------------------------------

def test_v2_partial_base_appends_only_missing_stanza(tmp_path):
    _register('ws-a', tmp_path / 'a')
    _register('ws-b', tmp_path / 'b')
    write_authority(
        home(),
        workspace_ids=('ws-a',),
        top_level='# operator note: hand-tuned',
    )
    before = _authority_bytes()

    rc = _cmd(apply=True)

    assert rc == exit_codes.OK
    assert _authority_bytes().startswith(before)
    from daecore.config.authority import load_authority_document

    assert set(load_authority_document().stanzas) == {'ws-a', 'ws-b'}


# ---------------------------------------------------------------------------
# preconditions + receipt
# ---------------------------------------------------------------------------

def test_apply_refuses_while_the_daemon_runs(tmp_path, monkeypatch, capsys):
    _register('ws-a', tmp_path / 'a')
    from daecore.cli.daemon_commands import _default_pidfile_path

    pidfile = _default_pidfile_path()
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(json.dumps({'pid': 4242}), encoding='utf-8')
    monkeypatch.setattr('daecore.cli.config_migrate._pid_alive', lambda pid: True)

    rc = _cmd(apply=True)

    assert rc == exit_codes.FAILED
    assert 'daemon' in capsys.readouterr().err.lower()
    assert not (home() / 'daecore.toml').exists()


def test_apply_appends_the_daemon_receipt(tmp_path):
    _register('ws-a', tmp_path / 'a')

    rc = _cmd(apply=True)

    assert rc == exit_codes.OK
    events = (home() / 'daemon_events.jsonl').read_text(encoding='utf-8')
    kinds = [json.loads(line)['kind'] for line in events.splitlines() if line]
    assert 'update.config_migrated' in kinds


def test_apply_refuses_if_authority_changes_after_assessment(
    tmp_path, monkeypatch, capsys,
):
    _register('ws-a', tmp_path / 'a')
    write_authority(home(), workspace_ids=())
    from daecore.cli import config_migrate

    real_compose = config_migrate._compose

    def compose_then_edit(assessment, resolutions):
        payload = real_compose(assessment, resolutions)
        with (home() / 'daecore.toml').open('ab') as stream:
            stream.write(b'# concurrent operator edit\n')
        return payload

    monkeypatch.setattr(config_migrate, '_compose', compose_then_edit)

    rc = _cmd(apply=True)

    assert rc == exit_codes.FAILED
    assert 'changed after migration planning' in capsys.readouterr().err
    assert (home() / 'daecore.toml').read_bytes().endswith(
        b'# concurrent operator edit\n'
    )


def test_off_schema_legacy_table_is_a_designed_migration_refusal(
    tmp_path, capsys,
):
    _register('ws-a', tmp_path / 'a')
    (home() / 'daecore.toml').write_text(
        'schema_version = 1\n\n[retired_plane]\nenabled = true\n',
        encoding='utf-8',
    )

    rc = _cmd(apply=True)

    assert rc == exit_codes.FAILED
    err = capsys.readouterr().err
    assert 'configuration migration cannot proceed' in err
    assert 'retired_plane' in err
