"""Uninstall/install orphaned-memory-bundle contract.

Default `daecore uninstall` reduces the home to the *bundle* — the encrypted
store(s), the sealed-key material (`.keystore/`), and an `orphaned.json`
manifest — removing everything else and leaving the OS keychain intact so the
bundle stays decryptable. `--purge` additionally removes the bundle + keychain.
`daecore install` auto-adopts the bundle.

These tests pin the data-safety invariants first: the reducer must NEVER delete
the sealed key or a recognised store (either would orphan the memory forever),
and the keychain wipe must cover every account daecore writes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.setup import uninstall  # noqa: E402

# --------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------

@pytest.fixture
def _uninstall_authority():
    """Run direct uninstall-handler tests under the registered destroy policy."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.cli.uninstall.system', initiator=Initiator.CLI,
    ):
        yield


@pytest.fixture(autouse=True)
def _isolate_legacy_keychain_probe(monkeypatch):
    """Keep uninstall tests away from the real OS credential manager."""
    from daecore.security import keychain_common

    monkeypatch.setattr(
        keychain_common,
        'legacy_entries_present',
        lambda bases=keychain_common.ALL_KEYCHAIN_ACCOUNTS: dict.fromkeys(
            bases, False,
        ),
    )

def _make_home(tmp: Path, *, legacy: bool = False, keystore: bool = True) -> Path:
    """Build a realistic Daecore home: an encrypted store + sealed key + a pile
    of system artifacts that the reducer must remove."""
    home = tmp / '.daecore'
    proj = home / 'projects' / 'default'
    proj.mkdir(parents=True)
    (proj / 'store.enc').write_bytes(b'ENC')
    (proj / 'store.enc-wal').write_bytes(b'WAL')
    (proj / 'store.enc-shm').write_bytes(b'SHM')
    (proj / '.store.lock').write_text('1')
    if keystore:
        ks = home / '.keystore'
        ks.mkdir()
        (ks / 'tpm-windows.sealed').write_bytes(b'SEALED')
    # System artifacts — all must be swept.
    (home / 'index.db.gen-0001').write_bytes(b'IDX')
    (home / 'config.toml').write_text('[x]')
    (home / 'daemon_events.jsonl').write_text('{}')
    (home / 'meta.enc').write_bytes(b'META')
    (home / 'models').mkdir()
    (home / 'models' / 'blob.onnx').write_bytes(b'M')
    (home / 'backups').mkdir()
    (home / 'runtime').mkdir()
    (home / 'runtime' / 'current').write_text('daecore-1')
    if legacy:
        mem = home / 'memory'
        mem.mkdir()
        (mem / 'records.jsonl').write_text('{"schema_version": 1}\n{"x": 2}\n')
    return home


def _runtime_remover(*, remove: bool = True):
    """A stand-in for the CLI's busy-interpreter-tolerant runtime remover."""
    def _cb(p: Path):
        from daecore.setup.uninstall import UninstallItem, UninstallReport
        if remove and p.exists():
            shutil.rmtree(p)
        return UninstallReport(
            item=UninstallItem(target_path=p, kind='remove-runtime-root', rationale='rt'),
            status='removed', detail='',
        )
    return _cb


def _make_link(link: Path, target: Path) -> bool:
    """Create a directory link at ``link`` pointing to ``target`` — a symlink
    where the platform permits it, else a Windows junction (which needs no
    privilege). Returns False when neither form can be created, so callers
    skip rather than fail on locked-down hosts."""
    try:
        link.symlink_to(target, target_is_directory=True)
        return True
    except OSError:
        if sys.platform == 'win32':
            import subprocess
            r = subprocess.run(
                ['cmd', '/c', 'mklink', '/J', str(link), str(target)],
                capture_output=True,
            )
            return r.returncode == 0
        return False


def _uninstall_args(*, purge: bool, yes: bool, tmp: Path, dry_run: bool = False, scope: str = 'all'):
    # project_root MUST be the tmp dir, never the real cwd — otherwise
    # apply_uninstall would strip Daecore sections from the live repo's
    # AGENTS.md / .mcp.json.
    return argparse.Namespace(
        project_root=str(tmp), scope=scope, dry_run=dry_run, purge=purge, yes=yes,
        # This fixture exercises mechanics, not the purge confirmation matrix.
        confirm_purge='PURGE' if purge and yes else None,
    )


# --------------------------------------------------------------------------
# The reducer — the destructive core
# --------------------------------------------------------------------------

def test_reduce_preserves_store_and_keystore_removes_system(tmp_path):
    home = _make_home(tmp_path)
    calls = []
    def runtime_cb(p):
        calls.append(p)
        return _runtime_remover()(p)
    uninstall.reduce_home_to_bundle(home, dry_run=False, remove_runtime=runtime_cb)

    # Bundle survives — the whole store dir + the sealed key.
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / 'projects' / 'default' / 'store.enc-wal').exists()
    # CRITICAL: the on-disk sealed key is the ONLY copy on the TPM branch.
    assert (home / '.keystore' / 'tpm-windows.sealed').exists()

    # System is swept.
    for gone in ('index.db.gen-0001', 'config.toml', 'daemon_events.jsonl',
                 'meta.enc', 'models', 'backups'):
        assert not (home / gone).exists(), gone

    # runtime/ is delegated, not blind-deleted.
    assert calls == [home / 'runtime']
    assert not (home / 'runtime').exists()


def test_reduce_preserves_legacy_memory_store(tmp_path):
    # Shared truth-set guard (paths.memory_store_dirs): a legacy memory/*.jsonl
    # store must survive — the reducer must not silently eat a layout the
    # presence probe calls a store.
    home = _make_home(tmp_path, legacy=True)
    uninstall.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert (home / 'memory' / 'records.jsonl').exists()


def test_reduce_without_keystore_still_preserves_store(tmp_path):
    # OS-keychain branch: no .keystore/ on disk, key lives in the credential
    # store. The store must still survive.
    home = _make_home(tmp_path, keystore=False)
    uninstall.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert not (home / '.keystore').exists()  # never existed


def test_reduce_dry_run_touches_nothing(tmp_path):
    home = _make_home(tmp_path)
    before = sorted(p.name for p in home.iterdir())
    uninstall.reduce_home_to_bundle(
        home, dry_run=True, remove_runtime=_runtime_remover(remove=False),
    )
    after = sorted(p.name for p in home.iterdir())
    assert before == after


def test_reduce_sweeps_stray_projects_children(tmp_path):
    home = _make_home(tmp_path)
    stray = home / 'projects' / 'junk'
    stray.mkdir()
    (stray / 'x').write_text('1')
    uninstall.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert not stray.exists()  # a projects/ child that is not a store is swept


def test_reduce_missing_home_is_noop(tmp_path):
    assert uninstall.reduce_home_to_bundle(tmp_path / 'nope', dry_run=False) == []


# --------------------------------------------------------------------------
# Ownership + dangerous-root guards — the reducer deletes everything it does
# not recognise, so a directory must prove it is a Daecore home first, and
# some locations are refused no matter what they contain.
# --------------------------------------------------------------------------

def test_reduce_refuses_directory_without_ownership_markers(tmp_path):
    # A mistyped/repurposed DAECORE_HOME pointing at an unrelated directory:
    # the sweep must refuse — deleting its "unrecognised" contents would be
    # data destruction, not cleanup.
    target = tmp_path / 'not-daecore'
    target.mkdir()
    (target / 'thesis.docx').write_text('irreplaceable', encoding='utf-8')
    (target / 'photos').mkdir()
    (target / 'photos' / 'p1.jpg').write_bytes(b'JPG')

    reports = uninstall.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )

    assert len(reports) == 1
    assert reports[0].status == 'error'
    assert 'no Daecore-authored artifact' in reports[0].detail
    assert (target / 'thesis.docx').exists()
    assert (target / 'photos' / 'p1.jpg').exists()


def test_reduce_refuses_directory_with_only_generic_config_toml(tmp_path):
    # A file merely NAMED config.toml is not proof of a Daecore home —
    # countless unrelated projects have a top-level config.toml. Only a real
    # Daecore REGISTRY config (registry_version / workspace_id) may authorise
    # the destructive sweep; a mistyped DAECORE_HOME must not nuke a repo.
    target = tmp_path / 'some-service'
    target.mkdir()
    (target / 'config.toml').write_text('[server]\nport = 8080\n', encoding='utf-8')
    (target / 'src').mkdir()
    (target / 'src' / 'main.py').write_text('print(1)\n', encoding='utf-8')

    reports = uninstall.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    assert len(reports) == 1
    assert reports[0].status == 'error'
    assert 'no Daecore-authored artifact' in reports[0].detail
    assert (target / 'config.toml').exists()
    assert (target / 'src' / 'main.py').exists()


def test_reduce_refuses_directory_with_only_generic_runtime_dir(tmp_path):
    # C1: a bare `runtime/` directory (no `current` pointer, no versioned
    # `daecore-*` dirs) is not proof of a Daecore home either.
    target = tmp_path / 'build-tool'
    target.mkdir()
    (target / 'runtime').mkdir()
    (target / 'runtime' / 'cache.bin').write_bytes(b'DATA')
    (target / 'README.md').write_text('a tool\n', encoding='utf-8')

    reports = uninstall.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    assert len(reports) == 1
    assert reports[0].status == 'error'
    assert (target / 'runtime' / 'cache.bin').exists()
    assert (target / 'README.md').exists()


def test_reduce_proceeds_with_real_registry_config(tmp_path):
    # Content-verification must ACCEPT a genuine Daecore registry config so real
    # homes still reduce: registry_version + a workspace_id entry is the
    # signature no unrelated config.toml carries.
    target = tmp_path / 'daecore-home'
    target.mkdir()
    (target / 'config.toml').write_text(
        'registry_version = 1\n\n'
        '[[workspaces]]\n'
        'workspace_id = "ws-abc"\n'
        'root_path = "C:/x"\n',
        encoding='utf-8',
    )
    (target / 'stray.tmp').write_text('sweepable', encoding='utf-8')

    reports = uninstall.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    # Gate passed (content-verified) — no ownership refusal, and the stray
    # non-bundle entry was actually swept.
    assert not any('no Daecore-authored artifact' in (r.detail or '') for r in reports)
    assert not (target / 'stray.tmp').exists()


def test_reduce_refuses_bare_java_keystore_file(tmp_path):
    # `.keystore` is the default Java/Android keystore FILENAME. A bare FILE
    # named `.keystore` next to a user's project must NOT authorise the sweep;
    # only a `.keystore` DIRECTORY holding sealed key material qualifies.
    target = tmp_path / 'jvm-project'
    target.mkdir()
    (target / '.keystore').write_bytes(b'\xfe\xed\xfe\xed JKS')  # a Java keystore FILE
    (target / 'pom.xml').write_text('<project/>', encoding='utf-8')
    reports = uninstall.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    assert len(reports) == 1 and reports[0].status == 'error'
    assert (target / '.keystore').exists()
    assert (target / 'pom.xml').exists()


def test_reduce_refuses_foreign_orphaned_json(tmp_path):
    # `orphaned.json` is a generic name. Only a file that parses as a Daecore
    # bundle manifest (carrying the `schema` marker) may authorise the sweep.
    target = tmp_path / 'some-app'
    target.mkdir()
    (target / 'orphaned.json').write_text('{"note": "not daecore"}', encoding='utf-8')
    (target / 'data.db').write_bytes(b'DATA')
    reports = uninstall.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    assert len(reports) == 1 and reports[0].status == 'error'
    assert (target / 'data.db').exists()


def test_reduce_proceeds_with_daecore_keystore_dir(tmp_path):
    # Content-verify must ACCEPT a real `.keystore` DIRECTORY with sealed key
    # material so genuine TPM-tier homes still reduce.
    target = tmp_path / 'daecore-home'
    target.mkdir()
    ks = target / '.keystore'
    ks.mkdir()
    (ks / 'tpm-windows.sealed').write_bytes(b'SEALED')
    (target / 'stray.tmp').write_text('sweepable', encoding='utf-8')
    reports = uninstall.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    assert not any('no Daecore-authored artifact' in (r.detail or '') for r in reports)
    assert not (target / 'stray.tmp').exists()
    assert (ks / 'tpm-windows.sealed').exists()  # sealed key preserved as bundle


def test_reduce_empty_directory_is_noop_not_error(tmp_path):
    # A provisioned-but-never-used home has nothing to sweep — that is a
    # clean no-op, never a refusal (uninstall on a fresh system exits 0).
    target = tmp_path / 'empty'
    target.mkdir()
    assert uninstall.reduce_home_to_bundle(target, dry_run=False) == []


def test_reduce_refuses_user_home_even_with_markers(tmp_path):
    # If Daecore was ever misconfigured to use the user home AS its home,
    # its markers sit next to everything the user owns — the dangerous-root
    # gate must refuse regardless of ownership evidence. (Path.home() is the
    # per-test isolated home from the root conftest.)
    home_dir = Path.home()
    home_dir.mkdir(parents=True, exist_ok=True)
    (home_dir / 'config.toml').write_text('[x]', encoding='utf-8')
    (home_dir / 'documents').mkdir(exist_ok=True)

    reports = uninstall.reduce_home_to_bundle(
        home_dir, dry_run=False, remove_runtime=_runtime_remover(),
    )

    assert len(reports) == 1
    assert reports[0].status == 'error'
    assert 'user home' in reports[0].detail
    assert (home_dir / 'config.toml').exists()
    assert (home_dir / 'documents').exists()


def test_remove_home_root_refuses_user_home(tmp_path):
    home_dir = Path.home()
    home_dir.mkdir(parents=True, exist_ok=True)
    (home_dir / 'keep.txt').write_text('x', encoding='utf-8')
    report = uninstall.remove_home_root(home_dir, dry_run=False)
    assert report.status == 'error'
    assert 'user home' in report.detail
    assert (home_dir / 'keep.txt').exists()


def test_dangerous_root_refuses_ancestor_of_cwd(tmp_path, monkeypatch):
    # A target that CONTAINS cwd (not merely equal to it) is the
    # ancestor-sweep disaster: DAECORE_HOME pointed at a monorepo/workspace
    # root ABOVE the live working tree would recursively delete it. `target`
    # is deliberately an ancestor of the nested cwd, never cwd itself.
    target = tmp_path / 'workspace-root'
    nested_cwd = target / 'repo' / 'subdir'
    nested_cwd.mkdir(parents=True)
    monkeypatch.chdir(nested_cwd)

    reason = uninstall._dangerous_root_reason(target)

    assert reason is not None
    assert 'current working directory' in reason


def test_dangerous_root_refuses_ancestor_of_home(tmp_path, monkeypatch):
    # Same disaster, the other anchor: `target` CONTAINS the user home
    # (not equal to it) — a misconfigured DAECORE_HOME above the operator's
    # actual home must never authorise a sweep of everything living under it.
    target = tmp_path / 'workspace-root'
    fake_home = target / 'users' / 'operator'
    fake_home.mkdir(parents=True)
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: fake_home))

    reason = uninstall._dangerous_root_reason(target)

    assert reason is not None
    assert 'user home' in reason


def test_cmd_uninstall_foreign_home_fails_and_preserves_everything(
    tmp_path, monkeypatch, capsys,
):
    from daecore.cli import setup_commands
    foreign = tmp_path / 'foreign'
    foreign.mkdir()
    (foreign / 'novel.txt').write_text('chapters', encoding='utf-8')
    monkeypatch.setattr('daecore.paths.home', lambda: foreign)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')

    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))

    assert rc != 0
    assert (foreign / 'novel.txt').exists()
    # No manifest may be written into a directory the guard refused.
    assert not (foreign / 'orphaned.json').exists()
    out = capsys.readouterr().out
    assert 'no Daecore-authored artifact' in out
    assert 'memory bundle' not in out  # no bundle claim for a refused dir


def test_recovery_receipt_survives_uninstall_lifecycle(
    tmp_path, monkeypatch, capsys,
):
    from daecore.cli import setup_commands
    from daecore.daemon.uninstall_transaction import RecoveryResult, RecoveryStatus
    from daecore.setup.uninstall import UninstallItem, UninstallReport

    recovery = RecoveryResult(
        RecoveryStatus.ROLLED_BACK,
        True,
        'interrupted uninstall staging was rolled back',
        transaction_id='tx-uninstall-recovery',
    )
    monkeypatch.setattr(
        'daecore.daemon.uninstall_transaction.recover_uninstall_transaction',
        lambda: recovery,
    )
    monkeypatch.setattr(uninstall, 'build_uninstall_plan', lambda *_args, **_kwargs: [])
    monkeypatch.setattr(uninstall, 'resolve_uninstall_plan', lambda items: items)
    failure = UninstallReport(
        item=UninstallItem(
            target_path=tmp_path / 'unsafe-host-target',
            kind='remove',
            rationale='test refusal after recovery',
        ),
        status='error',
        detail='host target changed after planning',
    )
    monkeypatch.setattr(uninstall, 'validate_uninstall_plan', lambda _items: [failure])

    rc = setup_commands.cmd_uninstall(
        _uninstall_args(purge=False, yes=True, tmp=tmp_path),
    )

    rendered = capsys.readouterr().out
    assert rc == 1
    assert 'prior uninstall recovery applied' in rendered
    assert 'interrupted uninstall staging was rolled back' in rendered
    assert rendered.count('  Failed —') == 1


def test_cmd_uninstall_purge_refused_home_is_not_wiped(tmp_path, monkeypatch):
    # The purge extras (bundle removal, keychain, final home rmtree) must all
    # stop behind the refusal — remove_home_root would otherwise delete the
    # very directory the guard protected.
    from daecore.cli import setup_commands
    foreign = tmp_path / 'foreign'
    foreign.mkdir()
    (foreign / 'novel.txt').write_text('chapters', encoding='utf-8')
    monkeypatch.setattr('daecore.paths.home', lambda: foreign)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    import daecore.security.keychain_common as _kc
    keychain_calls = []
    monkeypatch.setattr(_kc, 'delete_all_keys', lambda: keychain_calls.append(1) or {})

    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc != 0
    assert foreign.exists()
    assert (foreign / 'novel.txt').exists()
    assert keychain_calls == []  # no credential deletion behind a refusal


# --------------------------------------------------------------------------
# Links bound the blast radius — a symlinked/junctioned path must never let
# the reducer delete files outside the physical Daecore home.
# --------------------------------------------------------------------------

def test_reduce_linked_projects_root_never_deletes_through_link(tmp_path):
    home = tmp_path / '.daecore'
    home.mkdir()
    external = tmp_path / 'external'
    (external / 'default').mkdir(parents=True)
    (external / 'default' / 'store.enc').write_bytes(b'ENC')
    stray = external / 'not-a-store'
    stray.mkdir()
    (stray / 'precious.txt').write_text('lives outside the home', encoding='utf-8')
    if not _make_link(home / 'projects', external):
        pytest.skip('platform cannot create directory links')
    (home / 'index.db').write_bytes(b'IDX')

    reports = uninstall.reduce_home_to_bundle(
        home, dry_run=False, remove_runtime=_runtime_remover(),
    )

    # Nothing behind the link is touched — not even the non-store child.
    assert (stray / 'precious.txt').exists()
    assert (external / 'default' / 'store.enc').exists()
    assert uninstall._is_fs_link(home / 'projects')  # link itself preserved
    # The refusal is loud, and the rest of the sweep still ran.
    assert any(r.status == 'skip' and 'link' in r.detail for r in reports)
    assert not (home / 'index.db').exists()


def test_reduce_linked_projects_child_removes_link_only(tmp_path):
    home = _make_home(tmp_path)
    external = tmp_path / 'elsewhere'
    external.mkdir()
    (external / 'data.txt').write_text('outside', encoding='utf-8')
    link = home / 'projects' / 'linked-junk'
    if not _make_link(link, external):
        pytest.skip('platform cannot create directory links')

    uninstall.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())

    # The stray link is swept as a LINK; the tree it pointed at is intact.
    assert not link.exists() and not uninstall._is_fs_link(link)
    assert (external / 'data.txt').exists()
    assert (home / 'projects' / 'default' / 'store.enc').exists()


def test_reduce_linked_store_child_is_preserved(tmp_path):
    # A store the operator relocated by link is still a recognised store —
    # the shared truth-set resolves through the link on both sides, so the
    # reducer must preserve the link exactly like a real store dir.
    home = _make_home(tmp_path)
    external = tmp_path / 'ext-store'
    external.mkdir()
    (external / 'store.enc').write_bytes(b'ENC-EXT')
    link = home / 'projects' / 'relocated'
    if not _make_link(link, external):
        pytest.skip('platform cannot create directory links')

    uninstall.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())

    assert uninstall._is_fs_link(link)
    assert (external / 'store.enc').exists()


def test_remove_path_unlinks_dir_link_without_touching_target(tmp_path):
    target = tmp_path / 'target'
    target.mkdir()
    (target / 'f.txt').write_text('x', encoding='utf-8')
    link = tmp_path / 'link'
    if not _make_link(link, target):
        pytest.skip('platform cannot create directory links')

    report = uninstall._remove_path(link, dry_run=False)

    assert report.status == 'removed'
    assert not link.exists() and not uninstall._is_fs_link(link)
    assert (target / 'f.txt').exists()


def test_purge_linked_store_removes_link_and_warns(tmp_path):
    # --purge promises "nothing decryptable survives"; when the store is a
    # link, deleting through it is off-limits, so the link goes, the contents
    # stay, and the report says so instead of claiming a clean purge.
    home = tmp_path / '.daecore'
    (home / 'projects').mkdir(parents=True)
    external = tmp_path / 'ext-store'
    external.mkdir()
    (external / 'store.enc').write_bytes(b'E')
    link = home / 'projects' / 'default'
    if not _make_link(link, external):
        pytest.skip('platform cannot create directory links')

    reports = uninstall.remove_bundle(home, dry_run=False)

    assert (external / 'store.enc').exists()
    assert not uninstall._is_fs_link(link)
    assert any(
        r.status == 'warn' and 'remove them manually' in r.detail for r in reports
    )


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------

def test_manifest_round_trip(tmp_path):
    home = tmp_path / '.daecore'
    home.mkdir()
    ok, _detail = uninstall.write_orphaned_manifest(
        home, version='1.2.3', record_count=42,
        created_at='2026-07-09T12:00:00+00:00',
    )
    assert ok
    data = uninstall.read_orphaned_manifest(home)
    assert data['daecore_version'] == '1.2.3'
    assert data['record_count'] == 42
    assert data['created_at'].startswith('2026-07-09')
    assert data['schema'] == uninstall.MANIFEST_SCHEMA
    assert uninstall.delete_orphaned_manifest(home)
    assert uninstall.read_orphaned_manifest(home) is None


def test_manifest_null_record_count(tmp_path):
    home = tmp_path / '.daecore'
    home.mkdir()
    uninstall.write_orphaned_manifest(
        home, version='1.0.0', record_count=None,
        created_at='2026-07-09T00:00:00+00:00',
    )
    assert uninstall.read_orphaned_manifest(home)['record_count'] is None


def test_read_manifest_malformed_is_none(tmp_path):
    home = tmp_path / '.daecore'
    home.mkdir()
    (home / 'orphaned.json').write_text('{not json')
    assert uninstall.read_orphaned_manifest(home) is None


def test_manifest_written_last_survives_reduce(tmp_path):
    # Ordering invariant: an already-written manifest must survive the reduce
    # pass (production writes it last, but preservation is enforced regardless).
    home = _make_home(tmp_path)
    uninstall.write_orphaned_manifest(
        home, version='1.0.0', record_count=1,
        created_at='2026-07-09T00:00:00+00:00',
    )
    uninstall.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert uninstall.read_orphaned_manifest(home) is not None


# --------------------------------------------------------------------------
# Record count — best-effort
# --------------------------------------------------------------------------

def test_count_null_when_no_key(tmp_path, monkeypatch):
    home = _make_home(tmp_path)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    assert uninstall.count_bundle_records(home) is None  # never raises


def test_count_legacy_plaintext(tmp_path, monkeypatch):
    home = _make_home(tmp_path, legacy=True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    # 2 non-blank lines counted from the legacy records.jsonl, no key needed.
    assert uninstall.count_bundle_records(home) == 2


# --------------------------------------------------------------------------
# --purge: bundle removal + keychain
# --------------------------------------------------------------------------

def test_remove_bundle_deletes_store_keystore_manifest(tmp_path):
    home = _make_home(tmp_path)
    uninstall.write_orphaned_manifest(
        home, version='1.0.0', record_count=1,
        created_at='2026-07-09T00:00:00+00:00',
    )
    uninstall.remove_bundle(home, dry_run=False)
    assert not (home / 'projects' / 'default' / 'store.enc').exists()
    assert not (home / '.keystore').exists()
    assert uninstall.read_orphaned_manifest(home) is None


# --------------------------------------------------------------------------
# --purge must not delete an unrelated .keystore / manifest at an EXTERNAL
# store home. `remove_bundle` gained `store_only` for exactly that target;
# even the default path is now gated on the ownership predicates so a
# foreign-looking artifact at the expected path is never removed by name.
# --------------------------------------------------------------------------

def test_remove_bundle_store_only_never_touches_keystore_or_manifest(tmp_path):
    # store_only=True is the EXTERNAL-store-home contract used for a relocated
    # DAECORE_MEMORY_HOME parent. Build a GENUINE-shaped `.keystore` (real
    # sealed material) and a GENUINE-shaped manifest (real schema marker) on
    # purpose: both must still survive, proving the skip is UNCONDITIONAL —
    # not merely a side effect of failing an ownership check.
    target = tmp_path / 'external-parent'
    proj = target / 'projects' / 'default'
    proj.mkdir(parents=True)
    (proj / 'store.enc').write_bytes(b'ENC')
    ks = target / '.keystore'
    ks.mkdir()
    (ks / 'tpm-windows.sealed').write_bytes(b'SEALED')
    uninstall.write_orphaned_manifest(
        target, version='1.0.0', record_count=1,
        created_at='2026-07-09T00:00:00+00:00',
    )

    uninstall.remove_bundle(target, dry_run=False, store_only=True)

    assert not (proj / 'store.enc').exists()  # recognised store still removed
    assert (ks / 'tpm-windows.sealed').exists()  # keystore survives, unconditionally
    assert uninstall.read_orphaned_manifest(target) is not None  # manifest survives


def test_remove_bundle_default_path_gates_foreign_shaped_keystore_and_manifest(tmp_path):
    # Belt-and-suspenders on the default (store_only=False) path too: a
    # foreign-looking `.keystore` directory (no sealed key material inside —
    # some unrelated tool's cache dir that merely shares the name) and a
    # foreign `orphaned.json` (JSON with no `schema` marker) must NOT be
    # deleted just because they sit at the expected path. This is the
    # load-bearing regression check for the ownership gate: the CLI-level
    # purge test can't distinguish "gated correctly" from "removed anyway by
    # the final home rmtree", so this direct unit test is the only place that
    # actually exercises the predicate.
    target = tmp_path / 'some-home'
    proj = target / 'projects' / 'default'
    proj.mkdir(parents=True)
    (proj / 'store.enc').write_bytes(b'ENC')
    ks = target / '.keystore'
    ks.mkdir()
    (ks / 'not-a-key.txt').write_text('unrelated', encoding='utf-8')
    (target / 'orphaned.json').write_text('{"note": "not daecore"}', encoding='utf-8')

    uninstall.remove_bundle(target, dry_run=False)  # store_only defaults to False

    assert not (proj / 'store.enc').exists()  # store still removed
    assert (ks / 'not-a-key.txt').exists()  # foreign keystore-shaped dir survives
    assert (target / 'orphaned.json').exists()  # foreign manifest survives
    assert (target / 'orphaned.json').read_text(encoding='utf-8') == '{"note": "not daecore"}'


def test_delete_all_keys_covers_every_account(
    monkeypatch, key_material_management_authority,
):
    from daecore.security import keychain_common
    deleted = []
    fake = types.SimpleNamespace(
        get_password=lambda service, account: 'aa' * 32,
        delete_password=lambda service, account: deleted.append((service, account)),
    )
    monkeypatch.setitem(sys.modules, 'keyring', fake)
    home_id = 'a' * 32
    outcomes = keychain_common.delete_all_keys(home_id=home_id)
    # Outcomes stay keyed by the BASE account family regardless of namespacing.
    assert outcomes == dict.fromkeys(keychain_common.ALL_KEYCHAIN_ACCOUNTS, 'removed')
    # The RAW keyring accounts actually deleted are namespaced to this home
    # (Finding #4 -- keychain_common._namespaced_account) so a second Daecore
    # home on this machine can never lose its key to this home's purge.
    assert {a for _s, a in deleted} == {
        f'daecore.main.{home_id}',
        f'daecore.recovery.{home_id}',
        f'daecore.audit_vault.{home_id}',
    }


def test_delete_all_keys_best_effort_on_error(
    monkeypatch, key_material_management_authority,
):
    # A backend that refuses deletion reports 'failed' — never a raise (uninstall
    # must finish), never a silent empty result. Deletion STOPS at the first
    # failure, so the primary key (attempted last) is left 'skipped'.
    from daecore.security import keychain_common

    def boom(service, account):
        raise RuntimeError('transport down')

    fake = types.SimpleNamespace(
        get_password=lambda service, account: 'aa' * 32, delete_password=boom,
    )
    monkeypatch.setitem(sys.modules, 'keyring', fake)
    outcomes = keychain_common.delete_all_keys(home_id='a' * 32)
    assert 'failed' in outcomes.values()
    assert set(outcomes.values()) <= {'failed', 'skipped'}
    # The primary decryption key is attempted LAST and the run stopped at the
    # first failure, so MAIN was never touched (the store stays decryptable).
    assert outcomes[keychain_common.KEYCHAIN_ACCOUNT_MAIN] == 'skipped'


def test_delete_all_keys_preserves_main_when_an_auxiliary_delete_fails(
    monkeypatch, key_material_management_authority,
):
    # The mixed-outcome data-loss path: if an auxiliary key deletion fails AFTER
    # another succeeded, MAIN must NOT be removed — else the on-disk store
    # the caller preserves is undecryptable while the receipt calls it
    # recoverable. MAIN is attempted last and the sequence stops at the first
    # failure, so MAIN provably survives.
    from daecore.security import keychain_common

    deleted: list[str] = []

    def del_pw(service, account):
        if deleted:  # succeed the first delete, fail the second
            raise RuntimeError('transport down')
        deleted.append(account)

    fake = types.SimpleNamespace(
        get_password=lambda service, account: 'aa' * 32, delete_password=del_pw,
    )
    monkeypatch.setitem(sys.modules, 'keyring', fake)
    home_id = 'a' * 32
    outcomes = keychain_common.delete_all_keys(home_id=home_id)
    # The RAW account deleted is namespaced now, so the check must compare
    # against the namespaced form -- the bare KEYCHAIN_ACCOUNT_MAIN string
    # is never what gets passed to keyring and would pass vacuously.
    namespaced_main = keychain_common._namespaced_account(
        keychain_common.KEYCHAIN_ACCOUNT_MAIN, home_id,
    )
    assert namespaced_main not in deleted  # decryption key intact
    assert outcomes[keychain_common.KEYCHAIN_ACCOUNT_MAIN] == 'skipped'


def test_delete_all_keys_absent_entries_never_delete(
    monkeypatch, key_material_management_authority,
):
    from daecore.security import keychain_common
    calls = []
    fake = types.SimpleNamespace(
        get_password=lambda service, account: None,
        delete_password=lambda service, account: calls.append(account),
    )
    monkeypatch.setitem(sys.modules, 'keyring', fake)
    outcomes = keychain_common.delete_all_keys(home_id='a' * 32)
    assert set(outcomes.values()) == {'absent'}
    assert calls == []  # no delete attempted for entries that do not exist


def test_delete_all_keys_backend_unavailable(
    monkeypatch, key_material_management_authority,
):
    from daecore.security import keychain_common
    # None in sys.modules makes `import keyring` raise ImportError.
    monkeypatch.setitem(sys.modules, 'keyring', None)
    outcomes = keychain_common.delete_all_keys(home_id='a' * 32)
    assert outcomes == dict.fromkeys(
        keychain_common.ALL_KEYCHAIN_ACCOUNTS, 'backend-unavailable',
    )


# --------------------------------------------------------------------------
# Install adoption
# --------------------------------------------------------------------------

def test_adopt_announces_and_retains_manifest_until_readiness(tmp_path, monkeypatch, capsys):
    from daecore.setup import install
    home = tmp_path / '.daecore'
    home.mkdir()
    uninstall.write_orphaned_manifest(
        home, version='1.0.0', record_count=7,
        created_at='2026-07-09T08:00:00+00:00',
    )
    monkeypatch.setattr(uninstall, 'home', lambda: home)
    assert install._adopt_orphaned_bundle() is not None
    out = capsys.readouterr().out
    assert 'restored memory store' in out
    assert '7 records' in out
    assert 'saved 2026-07-09' in out
    assert uninstall.read_orphaned_manifest(home) is not None


def test_adopt_no_manifest_returns_none(tmp_path, monkeypatch):
    from daecore.setup import install
    home = tmp_path / '.daecore'
    home.mkdir()
    monkeypatch.setattr(uninstall, 'home', lambda: home)
    assert install._adopt_orphaned_bundle() is None


def test_adopt_null_count_omits_number(tmp_path, monkeypatch, capsys):
    from daecore.setup import install
    home = tmp_path / '.daecore'
    home.mkdir()
    uninstall.write_orphaned_manifest(
        home, version='1.0.0', record_count=None,
        created_at='2026-07-09T08:00:00+00:00',
    )
    monkeypatch.setattr(uninstall, 'home', lambda: home)
    install._adopt_orphaned_bundle()
    out = capsys.readouterr().out
    assert 'restored memory store' in out
    assert 'prior memory' in out  # no fabricated count when unavailable


# --------------------------------------------------------------------------
# cmd_uninstall — CLI integration
# --------------------------------------------------------------------------

def test_cmd_uninstall_default_reduces_and_writes_manifest(tmp_path, monkeypatch, capsys):
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))
    assert rc == 0
    # Bundle preserved, system gone, manifest written.
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / '.keystore').exists()
    assert not (home / 'index.db.gen-0001').exists()
    manifest = uninstall.read_orphaned_manifest(home)
    assert manifest is not None
    assert manifest['daecore_version'] == '1.2.3'
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction

    transaction = read_uninstall_transaction()
    assert transaction is not None
    assert transaction.phase == 'complete'
    assert transaction.disposition == 'uninstalled'
    assert transaction.intent['manifest']['record_count'] is None
    assert {
        'daemon-stopped',
        'host-unwired',
        'home-reduced',
        'manifest-written',
        'final-state-verified',
    }.issubset(transaction.completed_steps)
    out = capsys.readouterr().out
    assert 'recoverable memory bundle retained' in out


def test_cmd_uninstall_precommit_failure_leaves_prepared_staging_for_rollback(
    tmp_path,
    monkeypatch,
):
    from daecore.cli import setup_commands
    from daecore.daemon import uninstall_transaction

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    monkeypatch.setattr(
        uninstall_transaction,
        'commit_uninstall_transaction',
        lambda _transaction: (_ for _ in ()).throw(OSError('commit fsync failed')),
    )

    rc = setup_commands.cmd_uninstall(
        _uninstall_args(purge=False, yes=True, tmp=tmp_path),
    )

    assert rc == 1
    assert (home / 'index.db.gen-0001').exists()
    record = uninstall_transaction.read_uninstall_transaction()
    assert record is not None
    assert record.phase == 'prepared'

    recovered = uninstall_transaction.recover_uninstall_transaction()
    assert recovered.status is uninstall_transaction.RecoveryStatus.ROLLED_BACK
    assert (home / 'index.db.gen-0001').exists()


def test_cmd_uninstall_postcommit_crash_rolls_exact_plan_forward(
    tmp_path,
    monkeypatch,
):
    from daecore.cli import setup_commands
    from daecore.daemon import uninstall_transaction

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    original_apply = setup_commands._apply_uninstall_plan
    attempts = {'count': 0}

    def crash_once(**kwargs):
        attempts['count'] += 1
        if attempts['count'] == 1:
            kwargs['checkpoint']('host-unwired')
            raise RuntimeError('simulated process death after commit')
        return original_apply(**kwargs)

    monkeypatch.setattr(setup_commands, '_apply_uninstall_plan', crash_once)

    rc = setup_commands.cmd_uninstall(
        _uninstall_args(purge=False, yes=True, tmp=tmp_path),
    )
    assert rc == 1
    pending = uninstall_transaction.read_uninstall_transaction()
    assert pending is not None
    assert pending.phase == 'recovery_failed'
    assert pending.disposition == 'recovery_required'

    recovered = uninstall_transaction.recover_uninstall_transaction()

    assert recovered.status is uninstall_transaction.RecoveryStatus.UNINSTALLED
    assert recovered.spawn_allowed is False
    assert not (home / 'index.db.gen-0001').exists()
    assert uninstall.read_orphaned_manifest(home) is not None


def test_cmd_uninstall_interactive_yes_and_flag_yes_apply_equivalent_plan(
    tmp_path,
    monkeypatch,
):
    """Ordinary ``--yes`` answers only the same frozen binary plan question."""
    from daecore.cli import approval, setup_commands, update_commands

    roots = {
        'interactive': tmp_path / 'interactive',
        'unattended': tmp_path / 'unattended',
    }
    homes = {name: _make_home(root) for name, root in roots.items()}
    active = {'home': homes['interactive']}
    monkeypatch.setattr('daecore.paths.home', lambda: active['home'])
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    monkeypatch.setattr(
        'daecore.daemon.auto_update._current_package_version',
        lambda: '1.2.3',
    )
    stop_calls: list[Path] = []
    monkeypatch.setattr(
        update_commands,
        '_stop_daemon',
        lambda: stop_calls.append(active['home']) or True,
    )
    confirm_calls: list[str] = []
    monkeypatch.setattr(
        approval.term,
        'confirm',
        lambda prompt, **_kwargs: confirm_calls.append(prompt) or True,
    )

    released: list[str] = []

    class _Lease:
        def release(self):
            released.append('released')

    monkeypatch.setattr(
        'daecore.daemon.lifecycle_gate.acquire_lifecycle_lease',
        lambda *_args, **_kwargs: types.SimpleNamespace(
            lease=_Lease(),
            decision=None,
        ),
    )

    active['home'] = homes['interactive']
    interactive_rc = setup_commands.cmd_uninstall(
        _uninstall_args(
            purge=False,
            yes=False,
            tmp=roots['interactive'],
        ),
    )
    active['home'] = homes['unattended']
    unattended_rc = setup_commands.cmd_uninstall(
        _uninstall_args(
            purge=False,
            yes=True,
            tmp=roots['unattended'],
        ),
    )

    def _state(home: Path):
        directories: list[str] = []
        files: dict[str, object] = {}
        for path in sorted(home.rglob('*')):
            relative = path.relative_to(home).as_posix()
            if path.is_dir():
                directories.append(relative)
            elif path.name == 'orphaned.json':
                payload = json.loads(path.read_text(encoding='utf-8'))
                payload.pop('created_at', None)
                files[relative] = payload
            else:
                files[relative] = path.read_bytes()
        return directories, files

    assert interactive_rc == unattended_rc == 0
    assert _state(homes['interactive']) == _state(homes['unattended'])
    assert stop_calls == [homes['interactive'], homes['unattended']]
    assert len(confirm_calls) == 1
    assert len(released) == 2


def test_cmd_uninstall_purge_removes_bundle_and_keychain(tmp_path, monkeypatch):
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    calls = {'n': 0}

    def fake_delete():
        calls['n'] += 1
        return {'daecore.main': 'removed', 'daecore.recovery': 'absent',
                'daecore.audit_vault': 'absent'}

    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: True)
    monkeypatch.setattr(_kc, 'delete_all_keys', fake_delete)
    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))
    assert rc == 0
    assert not (home / 'projects' / 'default' / 'store.enc').exists()
    assert not (home / '.keystore').exists()
    assert calls['n'] == 1  # keychain wiped exactly once


def test_cmd_uninstall_purge_corrupt_home_identity_still_writes_receipt(
    tmp_path,
    monkeypatch,
    capsys,
    _uninstall_authority,
):
    from daecore.cli import setup_commands

    home = _make_home(tmp_path)
    (home / '.keystore' / 'home-id.json').write_text('{not-json', encoding='utf-8')
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)

    class _FakeKeyring:
        @staticmethod
        def get_password(_service, _account):
            return None

        @staticmethod
        def delete_password(_service, _account):
            raise AssertionError('no namespace was available to delete')

    monkeypatch.setitem(sys.modules, 'keyring', _FakeKeyring())

    rc = setup_commands.cmd_uninstall(
        _uninstall_args(purge=True, yes=True, tmp=tmp_path),
    )

    out = capsys.readouterr().out
    assert rc == 1
    assert 'memory bundle' in out
    assert 'preserved' in out
    assert 'purge incomplete' in out
    assert home.exists()
    assert (home / 'projects' / 'default' / 'store.enc').exists()


def test_cmd_uninstall_purge_reports_retained_legacy_shared_entry(
    tmp_path, monkeypatch, capsys,
):
    from daecore.cli import setup_commands

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: True)
    monkeypatch.setattr(_kc, 'delete_all_keys', lambda: {
        base: 'absent' for base in _kc.ALL_KEYCHAIN_ACCOUNTS
    })
    monkeypatch.setattr(_kc, 'legacy_entries_present', lambda: {
        base: base == _kc.KEYCHAIN_ACCOUNT_MAIN
        for base in _kc.ALL_KEYCHAIN_ACCOUNTS
    })

    rc = setup_commands.cmd_uninstall(
        _uninstall_args(purge=True, yes=True, tmp=tmp_path),
    )

    assert rc == 0
    out = capsys.readouterr().out
    assert 'legacy shared keychain entry retained' in out
    assert 'OS credential manager' in out


def test_cmd_uninstall_purge_linked_store_residue_fails_run(tmp_path, monkeypatch):
    # --purge must not exit 0 / claim "purged" while store bytes provably survive.
    # A store dir linked outside the home is unlinked (the link goes) but
    # its contents remain — the run must report that residue and FAIL.
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    real_store = home / 'projects' / 'default'
    shutil.rmtree(real_store)
    external = tmp_path / 'ext-store'
    external.mkdir()
    (external / 'store.enc').write_bytes(b'ENC')
    if not _make_link(real_store, external):
        pytest.skip('platform cannot create directory links')
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: True)
    monkeypatch.setattr(_kc, 'delete_all_keys', lambda: {
        'daecore.main': 'removed', 'daecore.recovery': 'absent',
        'daecore.audit_vault': 'absent'})
    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))
    assert rc != 0  # honest failure: store residue survived the purge
    assert (external / 'store.enc').exists()  # bytes provably survived

    # The logical link is gone now, so rediscovery under ``home`` cannot find
    # the surviving physical target.  Recovery must retain that approved
    # target in the journal and remain failed until the bytes are actually
    # absent; it must never tombstone this transaction as purged.
    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        read_uninstall_transaction,
        recover_uninstall_transaction,
    )

    journal = read_uninstall_transaction()
    assert journal is not None
    physical_targets = {
        target['physical_path']
        for target in journal.intent['store_targets']
        if target['terminal_state'] == 'absent'
    }
    assert str(external.resolve()) in physical_targets

    recovery = recover_uninstall_transaction()

    assert recovery.status is RecoveryStatus.FAILED
    assert recovery.spawn_allowed is False
    assert 'physical store target still exists' in recovery.reason
    assert read_uninstall_transaction().disposition == 'recovery_required'

    # Once the operator removes the frozen physical target, the same durable
    # transaction can converge.  Recovery does not depend on rediscovering the
    # now-absent logical link.
    shutil.rmtree(external)
    recovery = recover_uninstall_transaction()

    assert recovery.status is RecoveryStatus.UNINSTALLED
    assert recovery.spawn_allowed is False
    assert recovery.disposition == 'purged'
    assert read_uninstall_transaction().disposition == 'purged'


def test_cmd_uninstall_refuses_mutation_when_daemon_stop_is_not_proven(
    tmp_path, monkeypatch,
):
    """A false stop result plus a held singleton is failure, not absence."""
    from daecore.cli import setup_commands

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr('daecore.paths.effective_home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: False)
    import daecore.daemon.lock as _daemon_lock
    monkeypatch.setattr(
        _daemon_lock,
        'read_lock_owner',
        lambda _path: (4242, '2026-07-13T00:00:00+00:00'),
    )
    applied: list[str] = []
    monkeypatch.setattr(
        uninstall,
        'apply_uninstall',
        lambda _items, *, dry_run: applied.append('host-unwired') or [],
    )
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')

    rc = setup_commands.cmd_uninstall(
        _uninstall_args(purge=False, yes=True, tmp=tmp_path),
    )

    assert rc != 0
    assert applied == []
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction
    journal = read_uninstall_transaction()
    assert journal is not None
    assert 'daemon-stopped' not in journal.completed_steps


def test_daemon_stop_false_is_safe_only_when_singleton_is_proven_absent(
    tmp_path, monkeypatch,
):
    """No pidfile is not enough; the singleton lock is the absence proof."""
    import daecore.cli.update_commands as _uc
    import daecore.daemon.lock as _daemon_lock
    from daecore.cli import setup_commands

    monkeypatch.setattr(_uc, '_stop_daemon', lambda: False)
    monkeypatch.setattr(_daemon_lock, 'read_lock_owner', lambda _path: None)

    status, detail = setup_commands._stop_daemon_for_uninstall(tmp_path)

    assert status == 'absent'
    assert detail == 'daemon singleton proven absent'


def test_cmd_uninstall_scope_user_unwires_only(tmp_path, monkeypatch, capsys):
    # A scoped run must never touch the global home: the system, index,
    # runtime, and store serve every workspace. No daemon stop, no manifest,
    # no reduction — host unwiring for that scope only.
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    stop_calls = []
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: stop_calls.append(1) or True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')

    rc = setup_commands.cmd_uninstall(
        _uninstall_args(purge=False, yes=True, tmp=tmp_path, scope='user'),
    )

    assert rc == 0
    assert stop_calls == []                                # daemon untouched
    assert (home / 'index.db.gen-0001').exists()           # system intact
    assert (home / 'runtime').exists()
    assert (home / 'config.toml').exists()
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert uninstall.read_orphaned_manifest(home) is None  # no manifest
    out = capsys.readouterr().out
    assert 'host wiring removed for scope=user' in out
    assert 'system removed' not in out


def test_cmd_uninstall_purge_with_partial_scope_is_usage_error(tmp_path, monkeypatch):
    # --purge is system-wide by definition; combining it with a partial
    # scope is a contradiction the parser layer cannot see — refuse before
    # touching anything.
    from daecore.cli import exit_codes, setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)

    rc = setup_commands.cmd_uninstall(
        _uninstall_args(purge=True, yes=True, tmp=tmp_path, scope='project'),
    )

    assert rc == exit_codes.USAGE
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / 'index.db.gen-0001').exists()


def test_cmd_uninstall_purge_preflight_aborts_on_unavailable_backend(
    tmp_path, monkeypatch, capsys,
):
    # The keychain backend must be reachable BEFORE anything is destroyed:
    # discovering it afterwards would strand credential entries with the
    # bundle already gone. keyring is a hard dependency, so unavailability
    # means a broken install.
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: False)

    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc != 0
    # Aborted before ANY destruction.
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / 'index.db.gen-0001').exists()
    assert (home / '.keystore').exists()
    out = capsys.readouterr().out
    assert 'keychain backend not usable' in out
    closing = [
        line.strip()
        for line in out.splitlines()
        if line.startswith((
            '  Success!', '  Needs attention', '  Failed', '  Cancelled',
        ))
    ]
    assert len(closing) == 1
    assert closing[0].startswith(
        'Failed — keychain preflight refused purge; nothing was removed  [',
    )
    assert 'aborted' not in out


def test_cmd_uninstall_purge_midrun_backend_loss_fails_run(tmp_path, monkeypatch, capsys):
    # Defense in depth behind the preflight: a backend that dies mid-run
    # still breaks the purge promise — the run must not claim a clean purge.
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: True)
    monkeypatch.setattr(_kc, 'delete_all_keys', lambda: dict.fromkeys(
        _kc.ALL_KEYCHAIN_ACCOUNTS, 'backend-unavailable',
    ))

    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc != 0
    out = capsys.readouterr().out
    assert 'backend became unavailable' in out
    # The destructive half is SKIPPED on keychain failure — the bundle is
    # preserved so nothing is stranded and the run is recoverable.
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / '.keystore').exists()


def test_keychain_backend_available_probes_working_backend(monkeypatch):
    import keyring

    from daecore.security import keychain_common
    # Working backend: a probe read returns None (probe account absent) -> True.
    # Mocked so the test never touches the host's real credential store.
    monkeypatch.setattr(keyring, 'get_password', lambda *_a, **_k: None)
    assert keychain_common.keychain_backend_available() is True
    # Importable but NON-functional at call time (headless: raises only when
    # actually used) must read as unavailable — bare importability is not proof.
    def _boom(*_a, **_k):
        raise RuntimeError('no backend')
    monkeypatch.setattr(keyring, 'get_password', _boom)
    assert keychain_common.keychain_backend_available() is False
    # Library missing entirely -> False.
    monkeypatch.setitem(sys.modules, 'keyring', None)
    assert keychain_common.keychain_backend_available() is False


def test_cmd_uninstall_purge_keychain_failure_fails_run(tmp_path, monkeypatch, capsys):
    # "Nothing survives" is the --purge contract; a keychain entry that could
    # not be deleted breaks it, so the run must exit non-zero and name the
    # surviving account instead of reporting a clean purge.
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: True)
    monkeypatch.setattr(_kc, 'delete_all_keys', lambda: {
        'daecore.main': 'failed', 'daecore.recovery': 'absent',
        'daecore.audit_vault': 'absent',
    })
    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))
    assert rc != 0
    out = capsys.readouterr().out
    assert 'could not delete' in out
    assert 'daecore.main' in out
    # Destructive half skipped on keychain failure -> bundle preserved.
    assert (home / 'projects' / 'default' / 'store.enc').exists()


def test_cmd_uninstall_default_confirm_abort_removes_nothing(
    tmp_path, monkeypatch, capsys,
):
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr('builtins.input', lambda prompt='': 'n')
    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=False, yes=False, tmp=tmp_path))
    assert rc != 0
    assert (home / 'index.db.gen-0001').exists()  # aborted before any removal
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    out = capsys.readouterr().out
    closing = [
        line.strip()
        for line in out.splitlines()
        if line.startswith((
            '  Success!', '  Needs attention', '  Failed', '  Cancelled',
        ))
    ]
    assert len(closing) == 1
    assert closing[0].startswith(
        'Failed — destructive intent was not confirmed; nothing was removed  [',
    )
    assert 'aborted' not in out


def test_cmd_uninstall_round_trip_install_adopts(tmp_path, monkeypatch, capsys):
    """The unit of correctness: uninstall → bundle → install adopts it."""
    from daecore.cli import setup_commands
    from daecore.setup import install
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr(uninstall, 'home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    # Uninstall (default) leaves the bundle + manifest.
    setup_commands.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))
    capsys.readouterr()
    assert uninstall.read_orphaned_manifest(home) is not None
    # Install announces it but retains recovery evidence until live readiness.
    assert install._adopt_orphaned_bundle() is not None
    out = capsys.readouterr().out
    assert 'restored memory store' in out
    assert uninstall.read_orphaned_manifest(home) is not None
    assert (home / 'projects' / 'default' / 'store.enc').exists()


# --------------------------------------------------------------------------
# Regression + edge coverage (review follow-ups)
# --------------------------------------------------------------------------

def test_reduce_preserves_multiple_project_stores(tmp_path):
    home = _make_home(tmp_path)
    other = home / 'projects' / 'other'
    other.mkdir()
    (other / 'store.enc').write_bytes(b'ENC2')
    uninstall.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / 'projects' / 'other' / 'store.enc').exists()


@pytest.mark.skipif(
    sys.platform not in ('win32', 'darwin'),
    reason='needs a case-insensitive filesystem (Windows / macOS)',
)
def test_reduce_case_insensitive_projects_dir_preserved(tmp_path):
    # Regression for the case-fold drift: a capital `Projects` dir IS a store to
    # the case-insensitive presence probe, so the reducer's resolved-path
    # compare must agree and preserve it — a literal name compare would delete
    # the whole dir (total store loss).
    home = tmp_path / '.daecore'
    proj = home / 'Projects' / 'default'
    proj.mkdir(parents=True)
    (proj / 'store.enc').write_bytes(b'ENC')
    (home / 'index.db').write_bytes(b'IDX')
    uninstall.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert (proj / 'store.enc').exists()  # store survives despite the capital P
    assert not (home / 'index.db').exists()  # system still swept


def test_count_executes_and_closes_connection(tmp_path, monkeypatch):
    # Pins the real count path (open → COUNT(*) → close) and the Windows lock
    # guarantee: the connection is CLOSED before the reducer runs.
    home = _make_home(tmp_path)
    closed = []
    modes = []

    class _FakeConn:
        def execute(self, sql):
            assert 'COUNT(*)' in sql and 'records' in sql
            return types.SimpleNamespace(fetchone=lambda: (5,))

        def close(self):
            closed.append(True)

    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: b'k' * 32)
    import daecore.storage.encrypted as _enc
    def fake_open(_path, _key, *, mode='active'):
        modes.append(mode)
        return _FakeConn()

    monkeypatch.setattr(_enc, 'open_encrypted_db', fake_open)
    assert uninstall.count_bundle_records(home) == 5
    assert closed == [True]
    assert modes == ['recovery-ro']


def test_count_opens_with_derived_project_key_not_master(tmp_path, monkeypatch):
    # Project stores are keyed with derive_project_key(master, <dir name>) —
    # the same derivation the store itself uses. Opening with the raw master
    # fails on every real store, which silently degrades the count to
    # "unavailable" forever.
    home = _make_home(tmp_path)
    master = b'k' * 32
    seen: dict[str, object] = {}

    def fake_open(path, key, *, mode='active'):
        seen['key'] = key
        seen['mode'] = mode
        return types.SimpleNamespace(
            execute=lambda sql: types.SimpleNamespace(fetchone=lambda: (3,)),
            close=lambda: None,
        )

    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: master)
    import daecore.storage.encrypted as _enc
    monkeypatch.setattr(_enc, 'open_encrypted_db', fake_open)
    from daecore.security.keys import derive_project_key
    assert uninstall.count_bundle_records(home) == 3
    assert seen['key'] == derive_project_key(master, 'default')
    assert seen['key'] != master
    assert seen['mode'] == 'recovery-ro'


def test_remove_home_root_busy_reports_error(tmp_path, monkeypatch):
    home = _make_home(tmp_path)

    def _boom(path):
        raise OSError('runtime venv in use')

    monkeypatch.setattr(uninstall.shutil, 'rmtree', _boom)
    report = uninstall.remove_home_root(home, dry_run=False)
    assert report.status == 'error'
    assert 'pipx uninstall' in report.detail
    assert home.exists()  # rmtree failed; home survives, receipt surfaces it


def test_cmd_uninstall_manifest_write_failure_fails_run_store_preserved(
    tmp_path, monkeypatch, capsys,
):
    # Adoption is manifest-gated (`daecore install` reads orphaned.json), so a
    # bundle without a manifest breaks the default uninstall's own contract —
    # the run exits non-zero. The store itself must still be preserved.
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    monkeypatch.setattr(uninstall, 'write_orphaned_manifest', lambda *a, **kw: (False, 'disk full'))
    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))
    assert rc != 0
    out = capsys.readouterr().out
    assert 'manifest not written' in out
    assert (home / 'projects' / 'default' / 'store.enc').exists()


def test_cmd_uninstall_renders_sentinel_skip_line(tmp_path, monkeypatch, capsys):
    # A refused deletion (sentinel missing — the file is not provably ours)
    # must be VISIBLE in the receipt: the file stays behind, and a receipt
    # that says only "uninstalled" would misreport what survived. The
    # conservative refusal itself is designed behavior, so the exit stays 0.
    from daecore.cli import setup_commands
    from daecore.setup.uninstall import UninstallItem
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    orphan = tmp_path / 'stray-hook.js'
    orphan.write_text('user content without any ownership marker', encoding='utf-8')
    item = UninstallItem(
        target_path=orphan, kind='delete-file',
        sentinel_substring='_daecore_owned:', rationale='hook',
    )
    monkeypatch.setattr(uninstall, 'build_uninstall_plan', lambda root, scope='all': [item])
    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))
    assert rc == 0
    assert orphan.exists()  # refused, not deleted
    out = capsys.readouterr().out
    assert 'refusing to delete' in out  # the skip line reaches the receipt


# --------------------------------------------------------------------------
# Split memory home — DAECORE_MEMORY_HOME relocates the store's parent (B)
# away from the Daecore SYSTEM home (A, paths.home()). cmd_uninstall must
# model the two separately: reduce/rmtree/manifest act on A only; B is used
# to count the real store and, on --purge, to purge its bytes precisely
# (remove_bundle — never a whole-tree rmtree of B).
# --------------------------------------------------------------------------

def _split_home(tmp_path):
    """Build a split-home fixture: system home A (a full realistic install,
    via `_make_home`) plus an UNRELATED external parent B holding a legacy
    memory store and a sibling file that has nothing to do with Daecore."""
    system_home = _make_home(tmp_path)
    external_parent = tmp_path / 'external-parent'
    external_memory = external_parent / 'memory'
    external_memory.mkdir(parents=True)
    (external_memory / 'records.jsonl').write_text(
        '{"id": "a", "schema_version": 1}\n{"id": "b", "schema_version": 1}\n',
        encoding='utf-8',
    )
    sibling = external_parent / 'sibling.txt'
    sibling.write_text('unrelated file living next to the relocated store', encoding='utf-8')
    return system_home, external_parent, external_memory, sibling


def test_cmd_uninstall_purge_split_home_purges_external_store_precisely(
    tmp_path, monkeypatch,
):
    # Full --purge with a relocated store: (a) B and its unrelated sibling
    # must never be swept by a whole-tree rmtree, (b) the external store's
    # bytes under B must be removed precisely, (c) A (the system home) must
    # still be rmtree'd wholesale, exactly as an unsplit purge would.
    from daecore.cli import setup_commands
    system_home, external_parent, external_memory, sibling = _split_home(tmp_path)

    monkeypatch.setattr('daecore.paths.home', lambda: system_home)
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(external_memory))
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: True)
    monkeypatch.setattr(_kc, 'delete_all_keys', lambda: {
        'daecore.main': 'removed', 'daecore.recovery': 'absent',
        'daecore.audit_vault': 'absent'})

    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc == 0
    # (a) B itself and its unrelated sibling survive -- never a whole-tree
    # rmtree of the relocated store's parent.
    assert external_parent.exists()
    assert sibling.exists()
    assert sibling.read_text(encoding='utf-8') == (
        'unrelated file living next to the relocated store'
    )
    # (b) the external store's bytes are gone, precisely.
    assert not external_memory.exists()
    # (c) the system home is rmtree'd wholesale, same as an unsplit purge.
    assert not system_home.exists()


def test_cmd_uninstall_purge_non_split_home_behaves_as_before(
    tmp_path, monkeypatch, capsys,
):
    # Contrast case: no DAECORE_MEMORY_HOME override, so store_home and
    # system_home coincide. The split-home branch must never fire and the
    # outcome must be identical to a pre-fix, single-home purge -- the whole
    # home wiped, no "relocated store" receipt line.
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: True)
    monkeypatch.setattr(_kc, 'delete_all_keys', lambda: {
        'daecore.main': 'removed', 'daecore.recovery': 'absent',
        'daecore.audit_vault': 'absent'})

    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc == 0
    assert not home.exists()  # the single home is wiped wholesale, as before
    out = capsys.readouterr().out
    assert 'relocated store' not in out  # split-only branch never fires


def test_cmd_uninstall_default_split_home_preserves_external_store_and_counts_it(
    tmp_path, monkeypatch, capsys,
):
    # Default (non-purge) uninstall with a relocated store: A is reduced to
    # its own bundle as usual; B must not be touched AT ALL (not even
    # inspected for reduction); the manifest's record count must reflect B's
    # real content instead of silently reading zero from A.
    from daecore.cli import setup_commands
    system_home, external_parent, external_memory, sibling = _split_home(tmp_path)

    monkeypatch.setattr('daecore.paths.home', lambda: system_home)
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(external_memory))
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')

    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))

    assert rc == 0
    # B is completely untouched -- not even reduced or swept.
    assert external_memory.exists()
    assert (external_memory / 'records.jsonl').exists()
    assert sibling.exists()
    # A is reduced to its own bundle, as usual.
    assert not (system_home / 'index.db.gen-0001').exists()
    assert (system_home / 'projects' / 'default' / 'store.enc').exists()
    # The manifest (written at system_home) reports B's real count, not A's.
    manifest = uninstall.read_orphaned_manifest(system_home)
    assert manifest is not None
    assert manifest['record_count'] == 2
    out = capsys.readouterr().out
    assert 'recoverable memory bundle retained' in out


def test_cmd_uninstall_purge_split_home_preserves_foreign_keystore_and_manifest(
    tmp_path, monkeypatch,
):
    # The external store parent (B) can carry its OWN `.keystore` dir and
    # `orphaned.json` -- e.g. a second, unrelated Daecore home the operator
    # once pointed DAECORE_MEMORY_HOME through, or any other artifact that
    # happens to share the name. Both are built GENUINE-shaped here (real
    # sealed material / a real schema marker) ON PURPOSE: this proves
    # store_only=True skips them UNCONDITIONALLY, not merely because they
    # fail an ownership check (that gate is separately pinned by the direct
    # `remove_bundle` unit tests above). Do not "simplify" these to
    # foreign-shaped stand-ins -- that would silently drop the distinguishing
    # signal this test exists to pin.
    from daecore.cli import setup_commands
    system_home, external_parent, external_memory, sibling = _split_home(tmp_path)

    foreign_ks = external_parent / '.keystore'
    foreign_ks.mkdir()
    (foreign_ks / 'tpm-windows.sealed').write_bytes(b'FOREIGN-SEALED')
    uninstall.write_orphaned_manifest(
        external_parent, version='9.9.9', record_count=999,
        created_at='2020-01-01T00:00:00+00:00',
    )
    # A genuine manifest at the SYSTEM home too (e.g. a prior default
    # uninstall orphaned the bundle; the operator now runs --purge) so its
    # removal is actually exercised, not vacuously true.
    uninstall.write_orphaned_manifest(
        system_home, version='1.0.0', record_count=5,
        created_at='2026-01-01T00:00:00+00:00',
    )

    monkeypatch.setattr('daecore.paths.home', lambda: system_home)
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(external_memory))
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: True)
    monkeypatch.setattr(_kc, 'delete_all_keys', lambda: {
        'daecore.main': 'removed', 'daecore.recovery': 'absent',
        'daecore.audit_vault': 'absent'})

    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc == 0
    # The external parent's OWN keystore + manifest survive, byte-for-byte.
    assert (foreign_ks / 'tpm-windows.sealed').exists()
    assert (foreign_ks / 'tpm-windows.sealed').read_bytes() == b'FOREIGN-SEALED'
    foreign_manifest = uninstall.read_orphaned_manifest(external_parent)
    assert foreign_manifest is not None
    assert foreign_manifest['daecore_version'] == '9.9.9'
    assert sibling.exists()
    # The recognised store under the external parent is still purged precisely.
    assert not external_memory.exists()
    # The SYSTEM home -- including its own genuinely-Daecore-owned keystore and
    # the manifest just seeded there -- is wiped wholesale, same as an
    # unsplit purge.
    assert not system_home.exists()


def test_cmd_uninstall_purge_non_relocated_home_unaffected_by_store_only(
    tmp_path, monkeypatch,
):
    # Contrast case named to the letter of the fix request: a NON-relocated
    # --purge must behave exactly as before the fix -- remove_bundle(system_home)
    # keeps its default store_only=False and still removes the real keystore
    # and (if present) manifest, because system_home's artifacts ARE
    # Daecore-owned and pass the ownership gate. This is the same contract
    # `test_cmd_uninstall_purge_non_split_home_behaves_as_before` already
    # pins; this variant additionally seeds a real manifest to exercise the
    # gate on that artifact too, not just the keystore.
    from daecore.cli import setup_commands
    home = _make_home(tmp_path)
    uninstall.write_orphaned_manifest(
        home, version='1.0.0', record_count=3,
        created_at='2026-01-01T00:00:00+00:00',
    )
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: True)
    monkeypatch.setattr(uninstall, '_resolve_store_key', lambda config=None: None)
    import daecore.daemon.auto_update as _au
    monkeypatch.setattr(_au, '_current_package_version', lambda: '1.2.3')
    import daecore.security.keychain_common as _kc
    monkeypatch.setattr(_kc, 'keychain_backend_available', lambda: True)
    monkeypatch.setattr(_kc, 'delete_all_keys', lambda: {
        'daecore.main': 'removed', 'daecore.recovery': 'absent',
        'daecore.audit_vault': 'absent'})

    rc = setup_commands.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc == 0
    assert not home.exists()  # wiped wholesale, exactly as an unsplit purge always has
