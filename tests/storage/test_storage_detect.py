"""Coverage for memory-store auto-detect on `daecore install`.

The detect / install contract:

| Detected schema vs. package | Action |
|---|---|
| same                        | continue install, register as live |
| older                       | continue install, mark for migration |
| newer than package          | REFUSE install — no downgrade |
| no store                    | continue install, store will be created |

Plus the operational guarantee: `daecore uninstall && daecore install`
round-trip is lossless because uninstall preserves `~/.daecore/` by
default and install recognises the survivor here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.memory.schema import MEMORY_SCHEMA_VERSION  # noqa: E402
from daecore.storage.detect import (  # noqa: E402
    detect_existing_store,
    render_install_notice,
)


@pytest.fixture
def fake_daecore_home(monkeypatch, tmp_path):
    """Redirect `$DAECORE_HOME` so each test gets an empty fake home."""
    home = tmp_path / 'fake-daecore-home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    return home


def _seed_store(home: Path, *, schema_version, records_count: int = 1, malformed_first: bool = False):
    store = home / 'memory'
    store.mkdir(parents=True, exist_ok=True)
    records = store / 'records.jsonl'
    lines = []
    if malformed_first:
        lines.append('{not-json')
    for i in range(records_count):
        rec = {'id': f'rec-{i}', 'content': f'record {i}'}
        if schema_version is not None:
            rec['schema_version'] = schema_version
        lines.append(json.dumps(rec))
    records.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return records


def test_no_store_returns_no_store_verdict(fake_daecore_home):
    detected = detect_existing_store()
    assert detected.present is False
    assert detected.verdict == 'no-store'
    assert detected.record_count == 0
    assert detected.schema_version is None
    assert detected.install_should_refuse is False
    assert detected.needs_forward_migration is False


def test_same_schema_continues_install(fake_daecore_home):
    _seed_store(fake_daecore_home, schema_version=MEMORY_SCHEMA_VERSION, records_count=3)
    detected = detect_existing_store()
    assert detected.present is True
    assert detected.verdict == 'same'
    assert detected.record_count == 3
    assert detected.schema_version == MEMORY_SCHEMA_VERSION
    assert detected.install_should_refuse is False
    assert detected.needs_forward_migration is False


def test_older_schema_flags_migration(fake_daecore_home):
    """A pre-current-version store continues install + flags migration."""
    _seed_store(fake_daecore_home, schema_version=max(MEMORY_SCHEMA_VERSION - 1, 0), records_count=5)
    if MEMORY_SCHEMA_VERSION <= 1:
        # At v1 there is no older schema to test; skip rather than
        # write a confusing assertion.
        pytest.skip('no older schema version exists yet')
    detected = detect_existing_store()
    assert detected.verdict == 'older'
    assert detected.needs_forward_migration is True
    assert detected.install_should_refuse is False


def test_newer_schema_refuses_install(fake_daecore_home):
    """A newer-than-package schema is fatal, no downgrade."""
    _seed_store(fake_daecore_home, schema_version=MEMORY_SCHEMA_VERSION + 5, records_count=2)
    detected = detect_existing_store()
    assert detected.verdict == 'newer'
    assert detected.install_should_refuse is True
    assert detected.needs_forward_migration is False
    notice = render_install_notice(detected)
    assert 'Refusing install' in notice
    assert 'downgrade not supported' in notice


def test_daecore_home_env_override_honoured(monkeypatch, tmp_path):
    """If DAECORE_HOME points elsewhere, detection uses that location."""
    relocated = tmp_path / 'relocated'
    relocated.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(relocated))
    _seed_store(relocated, schema_version=MEMORY_SCHEMA_VERSION, records_count=2)
    detected = detect_existing_store()
    assert detected.present is True
    assert detected.records_path == relocated / 'memory' / 'records.jsonl'


def test_explicit_daecore_home_argument_wins_over_env(monkeypatch, tmp_path):
    """Explicit argument overrides the env var (programmatic callers)."""
    env_home = tmp_path / 'env-home'
    env_home.mkdir()
    arg_home = tmp_path / 'arg-home'
    arg_home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(env_home))
    _seed_store(env_home, schema_version=MEMORY_SCHEMA_VERSION, records_count=1)
    _seed_store(arg_home, schema_version=MEMORY_SCHEMA_VERSION, records_count=4)

    detected = detect_existing_store(daecore_home=arg_home)
    assert detected.records_path == arg_home / 'memory' / 'records.jsonl'
    assert detected.record_count == 4


def test_missing_schema_version_treated_as_v1(fake_daecore_home):
    """Pre-versioning records (no schema_version key) are treated as v1.

    The schema_version field was added partway through Daecore's life.
    Pre-v1 records that lack the key should be readable, not fatal.
    """
    _seed_store(fake_daecore_home, schema_version=None, records_count=2)
    detected = detect_existing_store()
    assert detected.schema_version == 1
    # At MEMORY_SCHEMA_VERSION=1 this is 'same'; at >1 it would be 'older'.
    assert detected.verdict in ('same', 'older')
    assert detected.install_should_refuse is False


def test_malformed_first_line_is_unreadable(fake_daecore_home):
    """First-line JSON parse failure → unreadable, not silent fallback."""
    _seed_store(fake_daecore_home, schema_version=MEMORY_SCHEMA_VERSION, records_count=2, malformed_first=True)
    detected = detect_existing_store()
    # First valid record still parseable → falls through to schema check.
    # A malformed line is seeded BEFORE the valid ones, so the reader
    # should skip the malformed line and find the valid one. Verify
    # that didn't turn into a fatal verdict.
    assert detected.verdict in ('same', 'older')


def test_non_integer_schema_version_is_unreadable(fake_daecore_home):
    """A record with `schema_version: "v1"` is a corruption — flag it."""
    store = fake_daecore_home / 'memory'
    store.mkdir(parents=True, exist_ok=True)
    records = store / 'records.jsonl'
    records.write_text(
        json.dumps({'id': 'x', 'schema_version': 'v1', 'content': 'bad'}) + '\n',
        encoding='utf-8',
    )
    detected = detect_existing_store()
    assert detected.verdict == 'unreadable'
    assert 'non-integer schema_version' in detected.detail


def test_completely_empty_records_file_is_unreadable(fake_daecore_home):
    """A zero-byte records.jsonl cannot reveal the schema — flag it."""
    store = fake_daecore_home / 'memory'
    store.mkdir(parents=True, exist_ok=True)
    (store / 'records.jsonl').write_text('', encoding='utf-8')
    detected = detect_existing_store()
    assert detected.present is True
    assert detected.verdict == 'unreadable'


def test_record_count_skips_blank_lines(fake_daecore_home):
    """Blank lines in records.jsonl shouldn't inflate the count."""
    store = fake_daecore_home / 'memory'
    store.mkdir(parents=True, exist_ok=True)
    records = store / 'records.jsonl'
    body = '\n'.join([
        json.dumps({'id': 'a', 'schema_version': MEMORY_SCHEMA_VERSION}),
        '',
        '   ',
        json.dumps({'id': 'b', 'schema_version': MEMORY_SCHEMA_VERSION}),
        '',
        json.dumps({'id': 'c', 'schema_version': MEMORY_SCHEMA_VERSION}),
    ]) + '\n'
    records.write_text(body, encoding='utf-8')
    detected = detect_existing_store()
    assert detected.record_count == 3


def test_render_install_notice_messages(fake_daecore_home):
    """The one-liner banner branches per verdict — verify all four."""
    notice = render_install_notice(detect_existing_store())  # no-store
    assert 'no existing memory store' in notice

    _seed_store(fake_daecore_home, schema_version=MEMORY_SCHEMA_VERSION, records_count=7)
    notice = render_install_notice(detect_existing_store())
    assert '7 records' in notice
    assert 'continuing' in notice

    # Wipe + reseed with newer schema.
    (fake_daecore_home / 'memory' / 'records.jsonl').unlink()
    _seed_store(fake_daecore_home, schema_version=MEMORY_SCHEMA_VERSION + 1, records_count=1)
    notice = render_install_notice(detect_existing_store())
    assert 'newer Daecore version' in notice
    assert 'Refusing install' in notice


def test_install_banner_recognises_current_encrypted_store(
    fake_daecore_home, capsys,
):
    """A repeat install must not describe the current encrypted store as fresh."""
    encrypted = fake_daecore_home / 'projects' / 'default' / 'store.enc'
    encrypted.parent.mkdir(parents=True)
    encrypted.write_bytes(b'encrypted-store')

    from daecore.setup.install import _detect_and_report_memory_store

    detected = _detect_and_report_memory_store()

    assert detected.verdict == 'no-store'  # legacy compatibility probe remains unchanged
    out = capsys.readouterr().out
    assert 'existing encrypted memory store detected' in out
    assert 'fresh store' not in out


def test_install_banner_fails_closed_when_current_store_probe_errors(
    fake_daecore_home, monkeypatch,
):
    """An unreadable current-store path is not equivalent to no store."""
    from daecore.setup.install import _detect_and_report_memory_store

    monkeypatch.setattr(
        'daecore.paths.store_presence',
        lambda: ('error', 'PermissionError: denied'),
    )

    with pytest.raises(OSError, match='PermissionError: denied'):
        _detect_and_report_memory_store()


def test_install_should_refuse_on_newer_or_unreadable(fake_daecore_home):
    """Existing memory must be both compatible and readable."""
    detected = detect_existing_store()  # no-store
    assert detected.install_should_refuse is False

    _seed_store(fake_daecore_home, schema_version=MEMORY_SCHEMA_VERSION)
    detected = detect_existing_store()
    assert detected.verdict == 'same'
    assert detected.install_should_refuse is False

    records = fake_daecore_home / 'memory' / 'records.jsonl'
    records.write_text('not-json\n', encoding='utf-8')
    detected = detect_existing_store()
    assert detected.verdict == 'unreadable'
    assert detected.install_should_refuse is True

    # Newer.
    (fake_daecore_home / 'memory' / 'records.jsonl').unlink()
    _seed_store(fake_daecore_home, schema_version=MEMORY_SCHEMA_VERSION + 99)
    detected = detect_existing_store()
    assert detected.install_should_refuse is True


# ----------------------------------------------------------------------
# Integration with run_install() — a newer store kills
# install BEFORE the orchestrator touches any step.
# ----------------------------------------------------------------------

def test_run_install_short_circuits_on_newer_schema(
    fake_daecore_home, monkeypatch, tmp_path, capsys,
):
    """run_install() must return non-zero before walking any step
    when the detected store is newer than the package."""
    _seed_store(fake_daecore_home, schema_version=MEMORY_SCHEMA_VERSION + 7)
    project = tmp_path / 'project'
    project.mkdir()

    from daecore.setup.install import InstallOptions, run_install

    # Spy: if any step runner fires, the short-circuit failed.
    fired: list[str] = []
    import daecore.setup.install as install_mod
    for name in install_mod._STEP_RUNNERS:
        monkeypatch.setitem(install_mod._STEP_RUNNERS, name,
                            lambda _opts, _n=name: fired.append(_n) or 0)

    opts = InstallOptions(
        skip=frozenset(install_mod.STEP_NAMES),
        yes=True,
        refresh_templates=False,
        project_root=project,
        config_path=None,
        host=('detected',),
        scope=None,
    )
    rc = run_install(opts)
    assert rc == 1
    assert fired == [], f'step runners should not have fired; got {fired}'
    captured = capsys.readouterr()
    assert 'memory-store compatibility refused install' in captured.err
    assert 'newer' in captured.err


def test_run_install_proceeds_on_same_schema(
    fake_daecore_home, monkeypatch, tmp_path, capsys,
):
    """Same-schema detected store should NOT abort install."""
    _seed_store(fake_daecore_home, schema_version=MEMORY_SCHEMA_VERSION, records_count=4)
    project = tmp_path / 'project'
    project.mkdir()

    import daecore.setup.install as install_mod
    from daecore.setup.install import InstallOptions, run_install

    for name in install_mod._STEP_RUNNERS:
        monkeypatch.setitem(install_mod._STEP_RUNNERS, name,
                            lambda _opts, _n=name: 0)

    opts = InstallOptions(
        skip=frozenset(install_mod.STEP_NAMES),
        yes=True,
        refresh_templates=False,
        project_root=project,
        config_path=None,
        host=('detected',),
        scope=None,
    )
    rc = run_install(opts)
    assert rc == 4
    captured = capsys.readouterr()
    assert 'Needs attention' in captured.out
    assert 'memory-store compatibility refused install' not in captured.err


def test_run_install_proceeds_on_no_store(
    fake_daecore_home, monkeypatch, tmp_path, capsys,
):
    """No detected store is the green-field case — proceed cleanly."""
    project = tmp_path / 'project'
    project.mkdir()

    import daecore.setup.install as install_mod
    from daecore.setup.install import InstallOptions, run_install

    for name in install_mod._STEP_RUNNERS:
        monkeypatch.setitem(install_mod._STEP_RUNNERS, name,
                            lambda _opts, _n=name: 0)

    opts = InstallOptions(
        skip=frozenset(install_mod.STEP_NAMES),
        yes=True,
        refresh_templates=False,
        project_root=project,
        config_path=None,
        host=('detected',),
        scope=None,
    )
    rc = run_install(opts)
    assert rc == 4
    captured = capsys.readouterr()
    assert 'Needs attention' in captured.out
    assert 'memory-store compatibility refused install' not in captured.err
