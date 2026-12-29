"""Uninstall/install orphaned-memory-bundle contract.

Default `daecore uninstall` reduces the home to the *bundle* — the encrypted
store(s), the sealed-key material (`.keystore/`), and an `orphaned.json`
manifest — removing everything else and leaving the OS keychain intact so the
bundle stays decryptable. `--purge` additionally removes the bundle + keychain.
`daecore setup` auto-adopts the bundle.

These tests pin the data-safety invariants first: the reducer must NEVER delete
the sealed key or a recognised store (either would orphan the memory forever),
and the keychain wipe must cover every account daecore writes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import types
from pathlib import Path

import pytest

import daecore
from daecore import term
from daecore.setup import uninstall, uninstall_bundle_proof, uninstall_home, uninstall_manifest
from tests._helpers.install_commands import unreachable_install_commands
from tests.term.shape import closing_verdicts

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


def _make_home(tmp: Path, *, keystore: bool = True) -> Path:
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
        home_id = '0123456789abcdef0123456789abcdef'
        (ks / 'home-id.json').write_text(json.dumps({
            'version': 1,
            'home_id': home_id,
        }), encoding='utf-8')
        (ks / 'provider.json').write_text(json.dumps({
            'version': 1,
            'home_id': home_id,
            'provider': 'windows-dpapi',
        }), encoding='utf-8')
        (ks / 'windows-dpapi.sealed').write_bytes(b'SEALED')
    # System artifacts — all must be swept.
    (home / 'index.db.gen-0001').write_bytes(b'IDX')
    (home / 'workspaces.toml').write_text('[x]')
    (home / 'daemon_events.jsonl').write_text('{}')
    (home / 'meta.enc').write_bytes(b'META')
    (home / 'models').mkdir()
    (home / 'models' / 'blob.onnx').write_bytes(b'M')
    (home / 'backups').mkdir()
    (home / 'runtime').mkdir()
    (home / 'runtime' / 'current').write_text('daecore-1')
    return home


def _runtime_remover(*, remove: bool = True):
    """A stand-in for the CLI's busy-interpreter-tolerant runtime remover."""
    def _cb(p: Path):
        from daecore.setup.uninstall_types import UninstallItem, UninstallReport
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


def _stub_key_deletion(monkeypatch, outcomes, *, calls=None):
    """Pin the interface's deletion pair to a fixed outcome for one run."""
    from daecore.security import key_material
    from daecore.security.key_material import KeyDeletionOutcome

    def _plan(**kwargs):
        # Made for the home's own identity, as the real plan is, so recovery recognizes the home.
        return key_material.KeyDeletionPlan(key_material.load_home_id(create=False, home=kwargs.get('home')), ())

    def _execute(_plan):
        if calls is not None:
            calls['n'] += 1
        return KeyDeletionOutcome(
            tuple(outcomes.items()),
            complete=all(state != 'failed' for state in outcomes.values()),
        )

    # The approved-plan executor imports these inside the function, so the
    # interface module is the only binding a patch can reach.
    monkeypatch.setattr(key_material, 'plan_key_deletion', _plan)
    monkeypatch.setattr(key_material, 'execute_key_deletion', _execute)
    monkeypatch.setattr(
        key_material, 'revalidate_key_deletion_plan',
        lambda _plan, **_kwargs: None,
    )


def _stub_bundle_proof(monkeypatch, *, record_count: int = 0):
    """Give command-mechanics tests a stable, already-proved fake bundle.

    The synthetic ``b'ENC'`` files in this module are intentionally not valid
    SQLCipher stores. Direct proof behavior has dedicated tests below; command
    tests that exercise approval, journaling, or cleanup use this typed proof
    instead of weakening the production validator.
    """
    from daecore.setup.uninstall_bundle_proof import BundleAdoptionProof, BundleStoreProof

    def _prove(target, *, config=None):
        del config
        root = Path(target).resolve(strict=False)
        store = root / 'projects' / 'default' / 'store.enc'
        stores = ()
        if store.is_file():
            stat_result = store.stat()
            stores = (BundleStoreProof(
                relative_path=str(Path('projects') / 'default'),
                physical_path=store.parent.resolve(strict=False),
                identity=(
                    stat_result.st_dev,
                    stat_result.st_ino,
                    stat_result.st_size,
                    stat_result.st_mtime_ns,
                ),
                record_count=record_count,
            ),)
        return BundleAdoptionProof(root, None, 'test-provider', stores, False, 0)

    monkeypatch.setattr(uninstall_bundle_proof, 'prove_bundle_adoptable', _prove)


def _uninstall_args(*, purge: bool, yes: bool, tmp: Path, dry_run: bool = False):
    # project_root MUST be the tmp dir, never the real cwd — otherwise
    # apply_uninstall would strip Daecore sections from the live repo's
    # AGENTS.md / .mcp.json.
    return argparse.Namespace(
        project_root=str(tmp), dry_run=dry_run, purge=purge, yes=yes,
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
    uninstall_home.reduce_home_to_bundle(home, dry_run=False, remove_runtime=runtime_cb)

    # Bundle survives — the whole store dir + the sealed key.
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / 'projects' / 'default' / 'store.enc-wal').exists()
    # CRITICAL: the on-disk sealed key is the only copy for this provider.
    assert (home / '.keystore' / 'windows-dpapi.sealed').exists()

    # System is swept.
    for gone in ('index.db.gen-0001', 'workspaces.toml', 'daemon_events.jsonl',
                 'meta.enc', 'models', 'backups'):
        assert not (home / gone).exists(), gone

    # runtime/ is delegated, not blind-deleted.
    assert calls == [home / 'runtime']
    assert not (home / 'runtime').exists()


def test_reduce_removes_retired_plaintext_residue(tmp_path):
    home = _make_home(tmp_path)
    residue = home / 'memory' / 'records.jsonl'
    residue.parent.mkdir()
    residue.write_text('{"retired": true}\n')
    uninstall_home.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert not residue.exists()


@pytest.mark.skipif(os.name != 'nt', reason='Windows long-path removal')
@pytest.mark.parametrize('operation', ['reduce', 'remove-root'])
def test_uninstall_removes_retired_runtime_paths_beyond_windows_limit(tmp_path, operation):
    from daecore.filesystem_walk import physical_path

    home = _make_home(tmp_path)
    prefix = home / 'work' / ('runtime-prune-' + 'x' * 32) / 'payload'
    deep = prefix / ('y' * (257 - len(str(prefix)) - 1))
    leaf = physical_path(deep / 'module.cpython-313.pyc')
    leaf.parent.mkdir(parents=True)
    leaf.write_bytes(b'cached bytecode')
    assert len(str(deep)) == 257

    if operation == 'reduce':
        reports = uninstall_home.reduce_home_to_bundle(home)
        assert not any(report.status == 'error' for report in reports)
        assert not (home / 'work').exists()
        assert (home / 'projects/default/store.enc').read_bytes() == b'ENC'
        assert (home / '.keystore/windows-dpapi.sealed').read_bytes() == b'SEALED'
    else:
        result = uninstall_home.remove_home_root(home)
        assert result.status == 'removed'
        assert not home.exists()


def test_reduce_without_keystore_still_preserves_store(tmp_path):
    # OS-keychain branch: no .keystore/ on disk, key lives in the credential
    # store. The store must still survive.
    home = _make_home(tmp_path, keystore=False)
    uninstall_home.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert not (home / '.keystore').exists()  # never existed


def test_reduce_dry_run_touches_nothing(tmp_path):
    home = _make_home(tmp_path)
    before = sorted(p.name for p in home.iterdir())
    uninstall_home.reduce_home_to_bundle(
        home, dry_run=True, remove_runtime=_runtime_remover(remove=False),
    )
    after = sorted(p.name for p in home.iterdir())
    assert before == after


def test_reduce_sweeps_stray_projects_children(tmp_path):
    home = _make_home(tmp_path)
    stray = home / 'projects' / 'junk'
    stray.mkdir()
    (stray / 'x').write_text('1')
    uninstall_home.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert not stray.exists()  # a projects/ child that is not a store is swept


def test_reduce_missing_home_is_noop(tmp_path):
    assert uninstall_home.reduce_home_to_bundle(tmp_path / 'nope', dry_run=False) == []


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

    reports = uninstall_home.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )

    assert len(reports) == 1
    assert reports[0].status == 'error'
    assert 'no Daecore-authored artifact' in reports[0].detail
    assert (target / 'thesis.docx').exists()
    assert (target / 'photos' / 'p1.jpg').exists()


@pytest.mark.parametrize('filename', ['config.toml', 'workspaces.toml'])
def test_reduce_refuses_directory_with_only_generic_config_toml(tmp_path, filename):
    # The current registry filename still needs content-based ownership proof.
    target = tmp_path / 'some-service'
    target.mkdir()
    (target / filename).write_text('[server]\nport = 8080\n', encoding='utf-8')
    (target / 'src').mkdir()
    (target / 'src' / 'main.py').write_text('print(1)\n', encoding='utf-8')

    reports = uninstall_home.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    assert len(reports) == 1
    assert reports[0].status == 'error'
    assert 'no Daecore-authored artifact' in reports[0].detail
    assert (target / filename).exists()
    assert (target / 'src' / 'main.py').exists()


def test_reduce_refuses_directory_with_only_generic_runtime_dir(tmp_path):
    # A bare `runtime/` directory (no `current` pointer, no versioned
    # `daecore-*` dirs) is not proof of a Daecore home either.
    target = tmp_path / 'build-tool'
    target.mkdir()
    (target / 'runtime').mkdir()
    (target / 'runtime' / 'cache.bin').write_bytes(b'DATA')
    (target / 'README.md').write_text('a tool\n', encoding='utf-8')

    reports = uninstall_home.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    assert len(reports) == 1
    assert reports[0].status == 'error'
    assert (target / 'runtime' / 'cache.bin').exists()
    assert (target / 'README.md').exists()


def test_reduce_proceeds_with_real_registry_config(tmp_path):
    # Content-verification must ACCEPT a genuine Daecore registry config so real
    # homes still reduce: registry_version + a workspace_id entry is the
    # signature no unrelated file carries.
    target = tmp_path / 'daecore-home'
    target.mkdir()
    (target / 'workspaces.toml').write_text(
        'registry_version = 3\n\n'
        '[[workspaces]]\n'
        'workspace_id = "ws-abc"\n'
        'root_path = "C:/x"\n',
        encoding='utf-8',
    )
    (target / 'stray.tmp').write_text('sweepable', encoding='utf-8')

    reports = uninstall_home.reduce_home_to_bundle(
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
    reports = uninstall_home.reduce_home_to_bundle(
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
    reports = uninstall_home.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    assert len(reports) == 1 and reports[0].status == 'error'
    assert (target / 'data.db').exists()


def test_reduce_proceeds_with_daecore_keystore_dir(tmp_path):
    # Content-verify must ACCEPT a real `.keystore` DIRECTORY with sealed key
    # material so genuine Windows DPAPI homes still reduce.
    target = tmp_path / 'daecore-home'
    target.mkdir()
    ks = target / '.keystore'
    ks.mkdir()
    (ks / 'windows-dpapi.sealed').write_bytes(b'SEALED')
    (target / 'stray.tmp').write_text('sweepable', encoding='utf-8')
    reports = uninstall_home.reduce_home_to_bundle(
        target, dry_run=False, remove_runtime=_runtime_remover(),
    )
    assert not any('no Daecore-authored artifact' in (r.detail or '') for r in reports)
    assert not (target / 'stray.tmp').exists()
    assert (ks / 'windows-dpapi.sealed').exists()


def test_reduce_empty_directory_is_noop_not_error(tmp_path):
    # A provisioned-but-never-used home has nothing to sweep — that is a
    # clean no-op, never a refusal (uninstall on a fresh system exits 0).
    target = tmp_path / 'empty'
    target.mkdir()
    assert uninstall_home.reduce_home_to_bundle(target, dry_run=False) == []


def test_reduce_refuses_user_home_even_with_markers(tmp_path):
    # If Daecore was ever misconfigured to use the user home AS its home,
    # its markers sit next to everything the user owns — the dangerous-root
    # gate must refuse regardless of ownership evidence. (Path.home() is the
    # per-test isolated home from the root conftest.)
    home_dir = Path.home()
    home_dir.mkdir(parents=True, exist_ok=True)
    (home_dir / 'workspaces.toml').write_text('[x]', encoding='utf-8')
    (home_dir / 'documents').mkdir(exist_ok=True)

    reports = uninstall_home.reduce_home_to_bundle(
        home_dir, dry_run=False, remove_runtime=_runtime_remover(),
    )

    assert len(reports) == 1
    assert reports[0].status == 'error'
    assert 'user home' in reports[0].detail
    assert (home_dir / 'workspaces.toml').exists()
    assert (home_dir / 'documents').exists()


def test_remove_home_root_refuses_user_home(tmp_path):
    home_dir = Path.home()
    home_dir.mkdir(parents=True, exist_ok=True)
    (home_dir / 'keep.txt').write_text('x', encoding='utf-8')
    report = uninstall_home.remove_home_root(home_dir, dry_run=False)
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

    reason = uninstall_home.preflight_home_reduction(target)

    assert reason is not None
    assert 'current working directory' in reason


@pytest.mark.parametrize('anchor', ['cwd', 'home'])
def test_reduction_refuses_an_unreadable_protected_root(tmp_path, monkeypatch, anchor):
    target = tmp_path / 'candidate'
    target.mkdir()
    (target / 'daemon_events.jsonl').touch()
    keep = target / 'keep.txt'
    keep.write_text('keep')

    def unavailable(cls):
        raise OSError('protected root unavailable')

    monkeypatch.setattr(Path, anchor, classmethod(unavailable))
    reason = uninstall_home.preflight_home_reduction(target)
    assert reason and 'protected root unavailable' in reason
    assert uninstall_home.reduce_home_to_bundle(target)[0].status == 'error'
    assert keep.read_text() == 'keep'


def test_entry_with_unreadable_link_metadata_is_preserved(tmp_path, monkeypatch):
    target = tmp_path / 'candidate'
    target.mkdir()
    (target / 'daemon_events.jsonl').touch()
    entry = target / 'folder'
    entry.mkdir()
    protected = entry / 'sample'
    protected.write_text('keep')
    original = uninstall_home.file_probe.path_stat

    def stat(path, *, follow_symlinks=True):
        if path == entry and not follow_symlinks:
            raise PermissionError('entry metadata unavailable')
        return original(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(uninstall_home.file_probe, 'path_stat', stat)
    reports = uninstall_home.reduce_home_to_bundle(target)
    assert any(row.item.target_path == entry and row.status == 'error' for row in reports)
    assert protected.read_text() == 'keep'


def test_dangerous_root_refuses_ancestor_of_home(tmp_path, monkeypatch):
    # Same disaster, the other anchor: `target` CONTAINS the user home
    # (not equal to it) — a misconfigured DAECORE_HOME above the operator's
    # actual home must never authorise a sweep of everything living under it.
    target = tmp_path / 'workspace-root'
    fake_home = target / 'users' / 'operator'
    fake_home.mkdir(parents=True)
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: fake_home))

    reason = uninstall_home.preflight_home_reduction(target)

    assert reason is not None
    assert 'user home' in reason


def test_cmd_uninstall_foreign_home_fails_and_preserves_everything(
    tmp_path, monkeypatch, capsys,
):
    from daecore.cli.commands import uninstall as uninstall_command
    foreign = tmp_path / 'foreign'
    foreign.mkdir()
    (foreign / 'novel.txt').write_text('chapters', encoding='utf-8')
    monkeypatch.setattr('daecore.paths.home', lambda: foreign)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))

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
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.uninstall_barrier import RecoveryResult, RecoveryStatus
    from daecore.setup.uninstall_types import UninstallItem, UninstallReport

    recovery = RecoveryResult(
        RecoveryStatus.ROLLED_BACK,
        True,
        'interrupted uninstall staging was rolled back',
        transaction_id='tx-uninstall-recovery',
        applied=True,
    )
    monkeypatch.setattr(
        'daecore.daemon.uninstall_barrier.recover_uninstall_transaction',
        lambda **_options: recovery,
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

    rc = uninstall_command.cmd_uninstall(
        _uninstall_args(purge=False, yes=True, tmp=tmp_path),
    )

    rendered = capsys.readouterr().out
    assert rc == 1
    assert 'Undid an earlier uninstall that did not finish' in rendered
    assert 'interrupted uninstall staging was rolled back' in rendered
    assert sum(v.startswith('Uninstall did not finish —') for v in closing_verdicts(rendered)) == 1


def test_cmd_uninstall_purge_refused_home_is_not_wiped(tmp_path, monkeypatch):
    # The purge extras (bundle removal, keychain, final home rmtree) must all
    # stop behind the refusal — remove_home_root would otherwise delete the
    # very directory the guard protected.
    from daecore.cli.commands import uninstall as uninstall_command
    foreign = tmp_path / 'foreign'
    foreign.mkdir()
    (foreign / 'novel.txt').write_text('chapters', encoding='utf-8')
    monkeypatch.setattr('daecore.paths.home', lambda: foreign)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    keychain_calls = []
    monkeypatch.setattr(
        'daecore.security.key_material.execute_key_deletion',
        lambda plan: keychain_calls.append(1) or None,
    )

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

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

    reports = uninstall_home.reduce_home_to_bundle(
        home, dry_run=False, remove_runtime=_runtime_remover(),
    )

    # Nothing behind the link is touched — not even the non-store child.
    assert (stray / 'precious.txt').exists()
    assert (external / 'default' / 'store.enc').exists()
    assert os.path.islink(home / 'projects') or getattr(home / 'projects', 'is_junction', lambda: False)()  # link itself preserved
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

    reports = uninstall_home.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())

    # The stray link is swept as a LINK; the tree it pointed at is intact.
    assert not link.exists() and not os.path.lexists(link)
    assert (external / 'data.txt').exists()
    assert any(r.item.target_path == link and r.status == 'removed' for r in reports)
    assert (home / 'projects' / 'default' / 'store.enc').exists()


def test_cmd_uninstall_removes_a_linked_runtime_root_as_a_link(tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command

    home = _make_home(tmp_path)
    shutil.rmtree(home / 'runtime')
    external = tmp_path / 'runtime-elsewhere'
    (external / 'daecore-1').mkdir(parents=True)
    (external / 'daecore-1' / 'python.exe').write_text('venv', encoding='utf-8')
    if not _make_link(home / 'runtime', external):
        pytest.skip('platform cannot create directory links')
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))

    # The link is removed; the runtime it pointed at, outside the home, is untouched.
    assert rc == 0
    assert not os.path.lexists(home / 'runtime')
    assert (external / 'daecore-1' / 'python.exe').exists()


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

    uninstall_home.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())

    assert (link.is_symlink() or getattr(link, 'is_junction', lambda: False)())
    assert (external / 'store.enc').exists()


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

    reports = uninstall_home.remove_bundle_payload(home, dry_run=False)

    assert (external / 'store.enc').exists()
    assert not os.path.lexists(link)
    assert any(
        r.status == 'warn' and 'remove them manually' in r.detail for r in reports
    )


def test_purge_keeps_a_store_link_when_its_target_cannot_be_resolved(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    (home / 'projects').mkdir(parents=True)
    external = tmp_path / 'external'
    external.mkdir()
    (external / 'store.enc').write_bytes(b'store')
    link = home / 'projects' / 'default'
    if not _make_link(link, external):
        pytest.skip('platform cannot create directory links')
    resolve = Path.resolve

    def unavailable(path, *args, **kwargs):
        if path == link:
            raise PermissionError('link target unavailable')
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', unavailable)
    report, = uninstall_home.remove_bundle_payload(home)
    assert report.status == 'error'
    assert 'link target unavailable' in report.detail
    assert os.path.lexists(link)
    assert (external / 'store.enc').read_bytes() == b'store'


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------

def test_manifest_round_trip(tmp_path):
    home = tmp_path / '.daecore'
    home.mkdir()
    ok, _detail = uninstall_manifest.write_orphaned_manifest(
        home, version='1.2.3', record_count=42,
        created_at='2026-07-09T12:00:00+00:00',
    )
    assert ok
    data = uninstall_manifest.read_orphaned_manifest(home)
    assert data['daecore_version'] == '1.2.3'
    assert data['record_count'] == 42
    assert data['created_at'].startswith('2026-07-09')
    assert data['schema'] == uninstall_manifest.MANIFEST_SCHEMA
    assert uninstall_manifest.delete_orphaned_manifest(home)
    assert uninstall_manifest.read_orphaned_manifest(home) is None


def test_manifest_null_record_count(tmp_path):
    home = tmp_path / '.daecore'
    home.mkdir()
    uninstall_manifest.write_orphaned_manifest(
        home, version='1.0.0', record_count=None,
        created_at='2026-07-09T00:00:00+00:00',
    )
    assert uninstall_manifest.read_orphaned_manifest(home)['record_count'] is None


def test_a_malformed_manifest_cannot_be_mistaken_for_an_absent_bundle(tmp_path):
    home = tmp_path / '.daecore'
    home.mkdir()
    (home / 'orphaned.json').write_text('{not json')
    with pytest.raises(ValueError):
        uninstall_manifest.read_orphaned_manifest(home)


def test_manifest_written_last_survives_reduce(tmp_path):
    # Ordering invariant: an already-written manifest must survive the reduce
    # pass (production writes it last, but preservation is enforced regardless).
    home = _make_home(tmp_path)
    uninstall_manifest.write_orphaned_manifest(
        home, version='1.0.0', record_count=1,
        created_at='2026-07-09T00:00:00+00:00',
    )
    uninstall_home.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert uninstall_manifest.read_orphaned_manifest(home) is not None


# --------------------------------------------------------------------------
# Bundle-adoption proof
# --------------------------------------------------------------------------

def test_bundle_proof_refuses_when_the_key_is_unavailable(tmp_path, monkeypatch):
    home = _make_home(tmp_path)
    import daecore.security.key_material as key_material

    def _unavailable(*_args, **_kwargs):
        raise key_material.KeyMaterialUnavailableError('provider unavailable')

    monkeypatch.setattr(key_material, 'resolve_master', _unavailable)

    with pytest.raises(RuntimeError, match='cannot resolve its key'):
        uninstall_bundle_proof.prove_bundle_adoptable(home)


def test_a_checkpoint_of_the_service_log_keeps_the_approved_bundle(checked_daecore_home):
    """The service copies its write-ahead log into the store file when it checkpoints,
    as it does when it stops: the file's size and time change, the file and its memories do not."""
    from contextlib import closing

    from daecore.config import load_daemon_config
    from daecore.memory.store import MemoryStore
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.security import key_material
    from tests._helpers.records import commit_test_records, make_record

    def writing():
        return operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL)

    home = checked_daecore_home
    (home / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
    config = load_daemon_config()
    with operation_scope(INTERNAL_OPERATION_TYPES['key-material-provision'], initiator=Initiator.INTERNAL):
        key_material.bootstrap_master()
    with writing():
        service = MemoryStore(config)
        commit_test_records(service.database, [make_record('We decided to ship on Tuesday.')])
    approved = uninstall_bundle_proof.prove_bundle_adoptable(home, config=config)
    service.close()
    stopped = uninstall_bundle_proof.prove_bundle_adoptable(home, config=config)

    assert stopped.stores[0].identity[:2] == approved.stores[0].identity[:2]
    assert stopped.stores[0].identity[2:] != approved.stores[0].identity[2:]
    assert uninstall_bundle_proof.bundle_unchanged(approved, stopped)
    assert uninstall_bundle_proof.bundle_unchanged(approved.as_dict(), stopped)  # as a committed journal holds it
    replaced = approved.as_dict()
    replaced['stores'][0]['identity'][1] += 1
    assert not uninstall_bundle_proof.bundle_unchanged(replaced, stopped)
    with writing(), closing(MemoryStore(config)) as store:
        commit_test_records(store.database, [make_record('The reviewers meet on Monday.')])
    assert not uninstall_bundle_proof.bundle_unchanged(approved, uninstall_bundle_proof.prove_bundle_adoptable(home, config=config))


# --------------------------------------------------------------------------
# --purge: bundle removal + keychain
# --------------------------------------------------------------------------

def test_purge_helpers_delete_payload_then_owned_custody(tmp_path):
    home = _make_home(tmp_path)
    uninstall_manifest.write_orphaned_manifest(
        home, version='1.0.0', record_count=1,
        created_at='2026-07-09T00:00:00+00:00',
    )
    uninstall_home.remove_bundle_payload(home, dry_run=False)
    uninstall_home.remove_bundle_custody(home, dry_run=False)
    assert not (home / 'projects' / 'default' / 'store.enc').exists()
    assert not (home / '.keystore').exists()
    assert uninstall_manifest.read_orphaned_manifest(home) is None


def test_custody_cleanup_gates_foreign_shaped_keystore_and_manifest(tmp_path):
    # A foreign-looking `.keystore` directory (no sealed key material inside —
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

    uninstall_home.remove_bundle_payload(target, dry_run=False)
    uninstall_home.remove_bundle_custody(target, dry_run=False)

    assert not (proj / 'store.enc').exists()  # store still removed
    assert (ks / 'not-a-key.txt').exists()  # foreign keystore-shaped dir survives
    assert (target / 'orphaned.json').exists()  # foreign manifest survives
    assert (target / 'orphaned.json').read_text(encoding='utf-8') == '{"note": "not daecore"}'


def test_adopt_announces_and_retains_manifest_until_readiness(tmp_path, monkeypatch, set_clock, capsys):
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    set_clock(datetime(2026, 11, 1, tzinfo=UTC))
    home = tmp_path / '.daecore'
    home.mkdir()
    uninstall_manifest.write_orphaned_manifest(
        home, version='1.0.0', record_count=7,
        created_at='2026-07-09T02:00:00+00:00',
    )
    monkeypatch.setattr(uninstall_manifest, 'home', lambda: home)
    assert _prepare_bundle_adoption(home, monkeypatch) is not None
    out = capsys.readouterr().out
    assert 'Retained memory store found' in out
    assert '7 records' in out
    assert 'saved 8 Jul;' in out
    assert uninstall_manifest.read_orphaned_manifest(home)['created_at'] == '2026-07-09T02:00:00+00:00'


def test_adopt_no_manifest_returns_none(tmp_path, monkeypatch):
    home = tmp_path / '.daecore'
    home.mkdir()
    monkeypatch.setattr(uninstall_manifest, 'home', lambda: home)
    assert _prepare_bundle_adoption(home, monkeypatch) is None


def test_adopt_null_count_omits_number(tmp_path, monkeypatch, capsys):
    home = tmp_path / '.daecore'
    home.mkdir()
    uninstall_manifest.write_orphaned_manifest(
        home, version='1.0.0', record_count=None,
        created_at='2026-07-09T08:00:00+00:00',
    )
    monkeypatch.setattr(uninstall_manifest, 'home', lambda: home)
    _prepare_bundle_adoption(home, monkeypatch)
    out = capsys.readouterr().out
    assert 'Retained memory store found' in out
    assert 'prior memory' in out  # no fabricated count when unavailable


# --------------------------------------------------------------------------
# cmd_uninstall — CLI integration
# --------------------------------------------------------------------------

def test_cmd_uninstall_default_reduces_and_writes_manifest(tmp_path, monkeypatch, capsys):
    from daecore.cli.commands import uninstall as uninstall_command
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))
    assert rc == 0
    # Bundle preserved, system gone, manifest written.
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / '.keystore').exists()
    assert not (home / 'index.db.gen-0001').exists()
    manifest = uninstall_manifest.read_orphaned_manifest(home)
    assert manifest is not None
    assert manifest['daecore_version'] == '1.2.3'
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction

    transaction = read_uninstall_transaction()
    assert transaction is not None
    assert transaction.phase == 'complete'
    assert transaction.disposition == 'uninstalled'
    assert transaction.intent['manifest']['record_count'] == 0
    assert {
        'daemon-stopped',
        'host-unwired',
        'home-reduced',
        'manifest-written',
        'final-state-verified',
    }.issubset(transaction.completed_steps)
    out = capsys.readouterr().out
    assert closing_verdicts(out) == ['Removed from this device — Only your encrypted memory remains in this folder']
    # Only a completed purge removes the lock files.
    from daecore.lifecycle_gate import lifecycle_lock_path

    assert lifecycle_lock_path().is_file()


def _checkpoint_into(home: Path) -> None:
    """What the running service does to the store file when it copies its write-ahead log in."""
    with (home / 'projects' / 'default' / 'store.enc').open('ab') as store:
        store.write(b'pages copied in from the log')


def test_cmd_uninstall_finishes_when_the_service_checkpoints_after_approval(tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon import activation, uninstall_transaction

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr(activation, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    prove = uninstall_bundle_proof.prove_bundle_adoptable
    proofs = []

    def prove_then_checkpoint(target, *, config=None):
        proofs.append(prove(target, config=config))
        if len(proofs) == 1:
            _checkpoint_into(home)  # while the person reads the prompt
        return proofs[-1]

    monkeypatch.setattr(uninstall_bundle_proof, 'prove_bundle_adoptable', prove_then_checkpoint)

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))

    assert rc == 0
    assert proofs[0].stores[0].identity != proofs[1].stores[0].identity
    assert uninstall_transaction.read_uninstall_transaction().phase == 'complete'


def test_cmd_uninstall_precommit_failure_leaves_prepared_staging_for_rollback(
    tmp_path,
    monkeypatch,
):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon import uninstall_barrier, uninstall_transaction

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(
        uninstall_transaction,
        'commit_uninstall_transaction',
        lambda _transaction: (_ for _ in ()).throw(OSError('commit fsync failed')),
    )

    rc = uninstall_command.cmd_uninstall(
        _uninstall_args(purge=False, yes=True, tmp=tmp_path),
    )

    assert rc == 1
    assert (home / 'index.db.gen-0001').exists()
    record = uninstall_transaction.read_uninstall_transaction()
    assert record is not None
    assert record.phase == 'prepared'

    recovered = uninstall_barrier.recover_uninstall_transaction()
    assert recovered.status is uninstall_barrier.RecoveryStatus.ROLLED_BACK
    assert (home / 'index.db.gen-0001').exists()


def test_cmd_uninstall_postcommit_crash_rolls_exact_plan_forward(
    tmp_path,
    monkeypatch,
):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon import activation, uninstall_barrier, uninstall_transaction

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(activation, 'request_daemon_stop', lambda: False)
    from daecore.setup import uninstall_execution

    original_apply = uninstall_execution.execute_uninstall
    attempts = {'count': 0}

    def crash_once(plan, **kwargs):
        attempts['count'] += 1
        if attempts['count'] == 1:
            kwargs['checkpoint']('host-unwired')
            raise RuntimeError('simulated process death after commit')
        return original_apply(plan, **kwargs)

    monkeypatch.setattr(uninstall_execution, 'execute_uninstall', crash_once)

    rc = uninstall_command.cmd_uninstall(
        _uninstall_args(purge=False, yes=True, tmp=tmp_path),
    )
    assert rc == 1
    pending = uninstall_transaction.read_uninstall_transaction()
    assert pending is not None
    assert pending.phase == 'recovery_failed'
    assert pending.disposition == 'recovery_required'

    recovered = uninstall_barrier.recover_uninstall_transaction()
    assert recovered.status is uninstall_barrier.RecoveryStatus.UNINSTALLED
    assert recovered.spawn_allowed is False
    assert not (home / 'index.db.gen-0001').exists()
    assert uninstall_manifest.read_orphaned_manifest(home) is not None


def test_a_failed_uninstall_recovers_after_the_stopping_service_checkpointed(tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon import activation, uninstall_barrier
    from daecore.setup import uninstall_execution

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr(activation, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    apply = uninstall_execution.execute_uninstall
    attempts = []

    def stop_then_fail(plan, **kwargs):
        attempts.append(plan)
        if len(attempts) > 1:
            return apply(plan, **kwargs)
        _checkpoint_into(home)  # the service stopped and copied its log into the store
        kwargs['checkpoint']('daemon-stopped')
        raise RuntimeError('a later step failed')

    monkeypatch.setattr(uninstall_execution, 'execute_uninstall', stop_then_fail)
    assert uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path)) == 1

    recovered = uninstall_barrier.recover_uninstall_transaction()

    assert recovered.status is uninstall_barrier.RecoveryStatus.UNINSTALLED, recovered.reason
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert uninstall_manifest.read_orphaned_manifest(home) is not None


def test_cmd_uninstall_interactive_yes_and_flag_yes_apply_equivalent_plan(
    tmp_path,
    monkeypatch,
):
    """Ordinary ``--yes`` answers only the same frozen binary plan question."""
    from daecore import approval
    from daecore.cli.commands import uninstall as uninstall_command

    roots = {
        'interactive': tmp_path / 'interactive',
        'unattended': tmp_path / 'unattended',
    }
    homes = {name: _make_home(root) for name, root in roots.items()}
    active = {'home': homes['interactive']}
    monkeypatch.setattr('daecore.paths.home', lambda: active['home'])
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    stop_calls: list[Path] = []
    from daecore.daemon import activation
    monkeypatch.setattr(
        activation, 'request_daemon_stop',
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
        'daecore.lifecycle_gate.acquire_lifecycle_lease',
        lambda *_args, **_kwargs: types.SimpleNamespace(
            lease=_Lease(),
            decision=None,
        ),
    )

    active['home'] = homes['interactive']
    interactive_rc = uninstall_command.cmd_uninstall(
        _uninstall_args(
            purge=False,
            yes=False,
            tmp=roots['interactive'],
        ),
    )
    active['home'] = homes['unattended']
    unattended_rc = uninstall_command.cmd_uninstall(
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
    from daecore.cli.commands import uninstall as uninstall_command
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    calls = {'n': 0}
    import daecore.security.key_material as _km
    monkeypatch.setattr(_km, 'credential_backend_available', lambda: True)
    _stub_key_deletion(
        monkeypatch,
        {'os-keychain:daecore.main': 'removed'},
        calls=calls,
    )
    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))
    assert rc == 0
    assert not (home / 'projects' / 'default' / 'store.enc').exists()
    assert not (home / '.keystore').exists()
    assert calls['n'] == 1  # keychain wiped exactly once


def _pin_moves_left(monkeypatch, *, before, finish):
    """Pin what home moves left, as the purge reads it from the relocation owner, which is tested on a real move."""
    from daecore.daemon.relocation import retirement

    monkeypatch.setattr(retirement, 'left_by_moves', lambda: before)
    monkeypatch.setattr(retirement, 'remove_for_purge', finish)


def _purge_ready(tmp_path, monkeypatch):
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    import daecore.security.key_material as _km
    monkeypatch.setattr(_km, 'credential_backend_available', lambda: True)
    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'removed'})
    monkeypatch.setenv('COLUMNS', '400')
    return home


def _said(capsys) -> str:
    captured = capsys.readouterr()
    return ' '.join((captured.out + captured.err).split())


def test_purge_finishes_what_home_moves_left_while_the_home_is_still_whole(tmp_path, monkeypatch, capsys):
    """That removal checks the live installation, so it runs before the home is reduced or its keys go."""
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.relocation.retirement import LeftFolder
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction

    home = _purge_ready(tmp_path, monkeypatch)
    old, busy, seen = tmp_path / 'old-home', tmp_path / 'other-old-home', []

    def finish():
        seen.append(((home / 'runtime').is_dir(), (home / '.keystore').is_dir()))
        return (LeftFolder(busy, 'a file is open in another program', True),)

    _pin_moves_left(monkeypatch, before=(LeftFolder(old, 'waiting', True), LeftFolder(busy, 'waiting', True)),
                    finish=finish)

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc == 0, 'a folder a file in use kept is named, and the purge still completes'
    assert seen == [(True, True)]
    said = _said(capsys)
    assert f"Old folder {old} {term.glyph('·', sys.stdout)} Daecore's files left where the home was before a move" in said
    assert f"{busy} still holds Daecore's files (a file is open in another program); delete it once" in said
    assert 'moves-finished' not in read_uninstall_transaction().completed_steps


def test_purge_preview_names_what_home_moves_left_and_removes_nothing(tmp_path, monkeypatch, capsys):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.relocation.retirement import LeftFolder

    _purge_ready(tmp_path, monkeypatch)
    old, kept, removals = tmp_path / 'old-home', tmp_path / 'set-aside', []
    _pin_moves_left(monkeypatch, before=(LeftFolder(old, 'waiting', True),
                                         LeftFolder(kept, 'the retained copy changed; preserve it for review', False)),
                    finish=lambda: removals.append('removed') or ())

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path, dry_run=True))

    assert rc == 0 and removals == []
    said, dot = _said(capsys), term.glyph('·', sys.stdout)
    assert f"Old folder {old} {dot} Daecore's files left where the home was before a move" in said
    assert f'Old folder {kept} {dot} a copy an undone home move set aside; removed only if unchanged' in said


def test_the_purge_prompt_names_the_folder_the_home_moved_from(tmp_path, monkeypatch):
    """The question names every folder it deletes: it is asked on stderr, and the review above it on
    stdout may be redirected."""
    from daecore import approval
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.relocation.retirement import LeftFolder

    home = _purge_ready(tmp_path, monkeypatch)
    old, prompts = tmp_path / 'old-home', []
    _pin_moves_left(monkeypatch, before=(LeftFolder(old, 'waiting', True),), finish=lambda: ())
    monkeypatch.setattr(approval, 'approve_typed_intent', lambda **kwargs: prompts.append(kwargs['prompt']) or
                        approval.ApprovalDecision(approval.ApprovalStatus.DECLINED, 'declined'))

    assert uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=False, tmp=tmp_path)) != 0
    assert f'Delete Daecore and all memory in {home}?' in prompts[0]
    assert f"It also deletes Daecore's files from {old}, where the home was before a move." in prompts[0]
    assert (home / '.keystore').is_dir()


def test_a_purge_that_cannot_read_what_home_moves_left_says_so_and_completes(tmp_path, monkeypatch, capsys):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.relocation import retirement

    home = _purge_ready(tmp_path, monkeypatch)

    def unreadable():
        raise ValueError('relocation record is damaged')

    monkeypatch.setattr(retirement, 'left_by_moves', unreadable)

    assert uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path)) == 0
    said = _said(capsys)
    assert 'what home moves left could not be checked' in said and 'relocation record is damaged' in said
    assert not home.exists()


def test_a_plain_uninstall_leaves_what_home_moves_left(tmp_path, monkeypatch):
    """The kept memory bundle is adopted by the next setup, whose cleanup goes on with the removal."""
    from daecore.cli.commands import uninstall as uninstall_command

    _purge_ready(tmp_path, monkeypatch)
    reads = []
    _pin_moves_left(monkeypatch, before=(), finish=lambda: reads.append('removed') or ())

    assert uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path)) == 0
    assert reads == []


def test_cmd_uninstall_purge_linked_store_residue_keeps_keys_and_recovers(
    tmp_path, monkeypatch,
):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.uninstall_barrier import RecoveryStatus, recover_uninstall_transaction
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction

    home = _make_home(tmp_path)
    logical_store = home / 'projects' / 'default'
    shutil.rmtree(logical_store)
    external = tmp_path / 'external-store'
    external.mkdir()
    (external / 'store.enc').write_bytes(b'ENC')
    if not _make_link(logical_store, external):
        pytest.skip('platform cannot create directory links')
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr(
        'daecore.daemon.activation.request_daemon_stop', lambda: True,
    )
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    calls = {'n': 0}
    _stub_key_deletion(monkeypatch, {}, calls=calls)

    rc = uninstall_command.cmd_uninstall(
        _uninstall_args(purge=True, yes=True, tmp=tmp_path),
    )

    assert rc == 1
    assert (external / 'store.enc').exists()
    assert (home / '.keystore' / 'windows-dpapi.sealed').exists()
    assert calls['n'] == 0
    journal = read_uninstall_transaction()
    assert journal is not None
    assert str(external.resolve()) in {
        target['physical_path'] for target in journal.intent['store_targets']
    }

    blocked = recover_uninstall_transaction()
    assert blocked.status is RecoveryStatus.FAILED
    assert 'physical store target still exists' in blocked.reason

    shutil.rmtree(external)
    recovered = recover_uninstall_transaction()

    assert recovered.status is RecoveryStatus.UNINSTALLED
    assert not home.exists()


def test_a_failed_purge_never_recovers_into_another_installation_at_its_folder(tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.uninstall_barrier import RecoveryStatus, recover_uninstall_transaction

    home = _make_home(tmp_path)
    logical_store = home / 'projects' / 'default'
    shutil.rmtree(logical_store)
    external = tmp_path / 'external-store'
    external.mkdir()
    (external / 'store.enc').write_bytes(b'ENC')
    if not _make_link(logical_store, external):
        pytest.skip('platform cannot create directory links')
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr('daecore.daemon.activation.request_daemon_stop', lambda: True)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    _stub_key_deletion(monkeypatch, {})
    # The store left behind outside the home fails the purge and keeps it pending.
    assert uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path)) == 1
    shutil.rmtree(external)
    identity = home / '.keystore' / 'home-id.json'
    approved = identity.read_bytes()
    # Before recovery runs, another installation's home is put at the same folder.
    identity.write_text(json.dumps({'version': 1, 'home_id': 'fedcba9876543210fedcba9876543210'}), encoding='utf-8')
    (home / 'workspaces.toml').write_text('[another]', encoding='utf-8')

    blocked = recover_uninstall_transaction()

    assert blocked.status is RecoveryStatus.FAILED
    assert 'another Daecore installation' in blocked.reason
    assert (home / '.keystore' / 'windows-dpapi.sealed').exists() and (home / 'workspaces.toml').exists()
    # The approved home, or one whose identity is already gone, finishes as approved.
    identity.write_bytes(approved)
    assert recover_uninstall_transaction().status is RecoveryStatus.UNINSTALLED
    assert not home.exists()


def test_purge_payload_failure_never_deletes_key_material(
    tmp_path, monkeypatch,
):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.setup.uninstall_types import UninstallItem, UninstallReport

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr(
        'daecore.daemon.activation.request_daemon_stop', lambda: True,
    )
    calls = {'n': 0}
    _stub_key_deletion(monkeypatch, {}, calls=calls)
    monkeypatch.setattr(
        uninstall_home,
        'remove_bundle_payload',
        lambda *_args, **_kwargs: [UninstallReport(
            item=UninstallItem(
                target_path=home / 'projects' / 'default',
                kind='remove-non-bundle',
                rationale='test payload failure',
            ),
            status='error',
            detail='store is busy',
        )],
    )

    rc = uninstall_command.cmd_uninstall(
        _uninstall_args(purge=True, yes=True, tmp=tmp_path),
    )

    assert rc == 1
    assert calls['n'] == 0
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / '.keystore' / 'windows-dpapi.sealed').exists()


def test_purge_preflight_checks_credentials_only_when_the_plan_uses_them(
    tmp_path, monkeypatch, capsys,
):
    import daecore.security.key_material as key_material
    from daecore.cli.commands import uninstall as uninstall_command

    home = _make_home(tmp_path)
    home_id = 'a' * 32
    account = f'daecore.main.{home_id}'
    plan = key_material.KeyDeletionPlan(
        home_id,
        (key_material.KeyDeletionTarget(
            key_material.ProviderId.OS_KEYCHAIN,
            account,
            f'os-keychain:{account}',
            True,
        ),),
    )
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr(key_material, 'plan_key_deletion', lambda **_kwargs: plan)
    monkeypatch.setattr(
        key_material, 'credential_backend_available', lambda: False,
    )

    rc = uninstall_command.cmd_uninstall(
        _uninstall_args(purge=True, yes=True, tmp=tmp_path),
    )

    assert rc == 1
    assert 'credential store is not responding' in capsys.readouterr().out
    assert (home / 'index.db.gen-0001').exists()
    assert (home / 'projects' / 'default' / 'store.enc').exists()


def test_cmd_uninstall_purge_corrupt_home_identity_refuses_before_mutation(
    tmp_path,
    monkeypatch,
    capsys,
    _uninstall_authority,
):
    from daecore.cli.commands import uninstall as uninstall_command

    home = _make_home(tmp_path)
    (home / '.keystore' / 'home-id.json').write_text('{not-json', encoding='utf-8')
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)

    class _FakeKeyring:
        @staticmethod
        def get_password(_service, _account):
            return None

        @staticmethod
        def delete_password(_service, _account):
            raise AssertionError('no namespace was available to delete')

    monkeypatch.setitem(sys.modules, 'keyring', _FakeKeyring())

    rc = uninstall_command.cmd_uninstall(
        _uninstall_args(purge=True, yes=True, tmp=tmp_path),
    )

    out = capsys.readouterr().out
    assert rc == 1
    assert 'Key custody' in out
    assert closing_verdicts(out) == ['Uninstall did not finish — Nothing was removed']
    assert home.exists()
    assert (home / 'projects' / 'default' / 'store.enc').exists()


def test_cmd_uninstall_purge_keychain_failure_fails_run(tmp_path, monkeypatch, capsys):
    # "Nothing survives" is the --purge contract; a keychain entry that could
    # not be deleted breaks it, so the run must exit non-zero and name the
    # surviving account instead of reporting a clean purge.
    from daecore.cli.commands import uninstall as uninstall_command
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    import daecore.security.key_material as _km
    monkeypatch.setattr(_km, 'credential_backend_available', lambda: True)
    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'failed'})
    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))
    assert rc != 0
    out = capsys.readouterr().out
    assert 'key residue remains' in out
    assert 'os-keychain:daecore.main' in out
    # Purge was approved: payload is erased first, then provider failure is
    # reported honestly while the remaining key material stays for retry.
    assert not (home / 'projects' / 'default' / 'store.enc').exists()
    assert (home / '.keystore').exists()
    # A purge that did not complete keeps its lock files.
    from daecore.lifecycle_gate import lifecycle_lock_path

    assert lifecycle_lock_path().is_file()


@pytest.mark.parametrize(('terminal', 'closing'), [
    (True, 'Cancelled — Nothing was removed'),
    (False, 'Uninstall did not finish — Nothing was removed'),
], ids=['answered-no', 'no-terminal'])
def test_cmd_uninstall_default_confirm_abort_removes_nothing(tmp_path, monkeypatch, capsys, terminal, closing):
    """Answering no cancels; with no terminal to ask on and no --yes, the row says how to approve."""
    from daecore.cli.commands import uninstall as uninstall_command
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(sys, 'stdin', types.SimpleNamespace(isatty=lambda: terminal))
    monkeypatch.setattr('builtins.input', lambda prompt='': 'n')
    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=False, tmp=tmp_path))
    assert rc != 0
    assert (home / 'index.db.gen-0001').exists()  # aborted before any removal
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    captured = capsys.readouterr()
    assert closing_verdicts(captured.out) == [closing]
    assert ('pass --yes to approve without asking' in captured.err) is not terminal
    assert 'aborted' not in captured.out


@pytest.mark.parametrize('dry_run', [False, True], ids=['question', 'preview'])
def test_uninstall_says_what_goes_and_what_stays_before_it_asks(tmp_path, monkeypatch, capsys, dry_run):
    """The person decides from a short review above the question, and a preview shows the same review."""
    from daecore import approval
    from daecore.cli.commands import uninstall as uninstall_command

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    _stub_bundle_proof(monkeypatch, record_count=1204)
    shown = []
    monkeypatch.setattr(approval, 'approve_binary', lambda **_kwargs: shown.append(_said(capsys)) or
                        approval.ApprovalDecision(approval.ApprovalStatus.DECLINED))

    uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=False, tmp=tmp_path, dry_run=dry_run))

    review = shown[0] if not dry_run else _said(capsys)
    assert "Removes Daecore's runtime, search index, models, settings and backups" in review
    assert 'Keeps your memory: 1,204 records, encrypted, for a later `daecore setup`' in review
    assert len(shown) == (0 if dry_run else 1)
    assert (home / 'index.db.gen-0001').exists()


def test_uninstall_refuses_before_mutation_when_daemon_stop_is_not_proven(
    tmp_path, monkeypatch,
):
    import daecore.daemon_lock as daemon_lock
    from daecore.cli.commands import uninstall as uninstall_command

    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(
        'daecore.daemon.activation.request_daemon_stop', lambda: False,
    )
    monkeypatch.setattr(
        daemon_lock,
        'read_lock_owner',
        lambda _path: (4242, '2026-07-13T00:00:00+00:00'),
    )
    applied = []
    monkeypatch.setattr(
        uninstall,
        'apply_uninstall',
        lambda _items, *, dry_run: applied.append(dry_run) or [],
    )

    rc = uninstall_command.cmd_uninstall(
        _uninstall_args(purge=False, yes=True, tmp=tmp_path),
    )

    assert rc == 1
    assert applied == []
    assert (home / 'index.db.gen-0001').exists()
    assert (home / 'projects' / 'default' / 'store.enc').exists()


def test_false_stop_is_safe_only_when_the_singleton_lock_is_proven_absent(
    tmp_path, monkeypatch,
):
    import daecore.daemon_lock as daemon_lock

    monkeypatch.setattr(
        'daecore.daemon.activation.request_daemon_stop', lambda: False,
    )
    monkeypatch.setattr(daemon_lock, 'read_lock_owner', lambda _path: None)

    from daecore.setup.uninstall_execution import execute_uninstall
    from daecore.setup.uninstall_types import ApprovedUninstallPlan

    notices = []
    execute_uninstall(
        ApprovedUninstallPlan(items=(), dry_run=False, purge=False, system_home=tmp_path),
        on_notice=notices.append,
    )

    stopped = next(notice for notice in notices if notice.label == 'Stop Daecore')
    assert stopped.level == 'skip'
    assert stopped.detail == 'Daecore was not running'


def test_cmd_uninstall_round_trip_install_adopts(tmp_path, monkeypatch, capsys):
    """The unit of correctness: uninstall → bundle → install adopts it."""
    from daecore.cli.commands import uninstall as uninstall_command
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    monkeypatch.setattr(uninstall_manifest, 'home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    # Uninstall (default) leaves the bundle + manifest.
    uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))
    capsys.readouterr()
    assert uninstall_manifest.read_orphaned_manifest(home) is not None
    # Install announces it but retains recovery evidence until live readiness.
    assert _prepare_bundle_adoption(home, monkeypatch) is not None
    out = capsys.readouterr().out
    assert 'Retained memory store found' in out
    assert uninstall_manifest.read_orphaned_manifest(home) is not None
    assert (home / 'projects' / 'default' / 'store.enc').exists()


# --------------------------------------------------------------------------
# Regression + edge coverage (review follow-ups)
# --------------------------------------------------------------------------

def test_reduce_preserves_multiple_project_stores(tmp_path):
    home = _make_home(tmp_path)
    other = home / 'projects' / 'other'
    other.mkdir()
    (other / 'store.enc').write_bytes(b'ENC2')
    uninstall_home.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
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
    uninstall_home.reduce_home_to_bundle(home, dry_run=False, remove_runtime=_runtime_remover())
    assert (proj / 'store.enc').exists()  # store survives despite the capital P
    assert not (home / 'index.db').exists()  # system still swept


def test_bundle_proof_validates_counts_and_closes_connection(tmp_path, monkeypatch):
    # The proof opens read-only, checks both page and schema integrity, counts,
    # then closes before the destructive reducer can run on Windows.
    home = _make_home(tmp_path)
    closed = []
    modes = []
    validated = []

    class _FakeConn:
        def execute(self, sql):
            assert 'COUNT(*)' in sql and 'records' in sql
            return types.SimpleNamespace(fetchone=lambda: (5,))

        def close(self):
            closed.append(True)

    import daecore.memory.canonical.store_schema as _schema
    import daecore.security.key_material as key_material
    from daecore.storage import database

    monkeypatch.setattr(
        key_material,
        'resolve_master',
        lambda *_args, **_kwargs: key_material.MasterKey(
            b'k' * 32, key_material.ProviderId.OS_KEYCHAIN,
        ),
    )
    monkeypatch.setattr(database, 'verify_page_integrity', lambda _conn: True)
    monkeypatch.setattr(
        _schema, 'validate_encrypted_schema', lambda _conn: validated.append(True),
    )

    def fake_open(_path, _key, *, mode='active'):
        modes.append(mode)
        return _FakeConn()

    monkeypatch.setattr(database, 'open_encrypted_db', fake_open)
    proof = uninstall_bundle_proof.prove_bundle_adoptable(home)

    assert proof.record_count == 5
    assert closed == [True]
    assert modes == ['recovery-ro']
    assert validated == [True]


def test_bundle_proof_opens_with_derived_project_key_not_master(tmp_path, monkeypatch):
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

    import daecore.memory.canonical.store_schema as _schema
    import daecore.security.key_material as key_material
    from daecore.storage import database

    monkeypatch.setattr(
        key_material,
        'resolve_master',
        lambda *_args, **_kwargs: key_material.MasterKey(
            master, key_material.ProviderId.OS_KEYCHAIN,
        ),
    )
    monkeypatch.setattr(database, 'verify_page_integrity', lambda _conn: True)
    monkeypatch.setattr(_schema, 'validate_encrypted_schema', lambda _conn: None)
    monkeypatch.setattr(database, 'open_encrypted_db', fake_open)
    from daecore.security.key_material import derive_project_key
    assert uninstall_bundle_proof.prove_bundle_adoptable(home).record_count == 3
    assert seen['key'] == derive_project_key(master, 'default')
    assert seen['key'] != master
    assert seen['mode'] == 'recovery-ro'


def test_remove_home_root_busy_reports_error(tmp_path, monkeypatch):
    home = _make_home(tmp_path)

    def _boom(path):
        raise OSError('runtime venv in use')

    monkeypatch.setattr(uninstall_home.shutil, 'rmtree', _boom)
    report = uninstall_home.remove_home_root(home, dry_run=False)
    assert report.status == 'error'
    assert 'Review the retained path after Daecore processes exit' in report.detail
    assert home.exists()  # rmtree failed; home survives, receipt surfaces it


def test_cmd_uninstall_manifest_write_failure_fails_run_store_preserved(
    tmp_path, monkeypatch, capsys,
):
    # Adoption is manifest-gated (`daecore setup` reads orphaned.json), so a
    # bundle without a manifest breaks the default uninstall's own contract —
    # the run exits non-zero. The store itself must still be preserved.
    from daecore.cli.commands import uninstall as uninstall_command
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    monkeypatch.setattr(uninstall_manifest, 'write_orphaned_manifest', lambda *a, **kw: (False, 'disk full'))
    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))
    assert rc != 0
    out = capsys.readouterr().out
    assert 'manifest not written' in out
    assert 'uninstall incomplete' in out
    assert (home / 'projects' / 'default' / 'store.enc').exists()


def test_cmd_uninstall_renders_sentinel_skip_line(tmp_path, monkeypatch, capsys):
    # A refused deletion (sentinel missing — the file is not provably ours)
    # must be VISIBLE in the receipt: the file stays behind, and a receipt
    # that says only "uninstalled" would misreport what survived. The
    # conservative refusal itself is designed behavior, so the exit stays 0.
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.setup.uninstall_types import UninstallItem
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    orphan = tmp_path / 'stray-hook.js'
    orphan.write_text('user content without any ownership marker', encoding='utf-8')
    item = UninstallItem(
        target_path=orphan, kind='delete-file',
        sentinels=['example.hook@1'], rationale='hook',
    )
    monkeypatch.setattr(uninstall, 'build_uninstall_plan', lambda *, scope='all': [item])
    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))
    assert rc == 0
    assert orphan.exists()  # refused, not deleted
    out = capsys.readouterr().out
    assert 'refusing to delete' in out  # the skip line reaches the receipt


def test_cmd_uninstall_purge_removes_the_installation_home(
    tmp_path, monkeypatch,
):
    # Runtime, configuration, key material, and memory share DAECORE_HOME;
    # a purge removes that installation root wholesale.
    from daecore.cli.commands import uninstall as uninstall_command
    home = _make_home(tmp_path)
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    import daecore.security.key_material as _km
    monkeypatch.setattr(_km, 'credential_backend_available', lambda: True)
    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'removed'})

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc == 0
    assert not home.exists()
    # Once its leases are released, the purge removes their lock files; its record stays.
    from daecore.lifecycle_gate import lifecycle_control_dir, lifecycle_state_dir

    control = {path.name for directory in (lifecycle_control_dir(), lifecycle_state_dir())
               for path in directory.iterdir()}
    assert 'uninstall-transaction.json' in control
    assert not [name for name in control if name.endswith('.lock')]


def test_cmd_uninstall_purge_removes_owned_keystore_and_manifest(
    tmp_path, monkeypatch,
):
    # Seed a real manifest so purge proves the whole owned bundle disappears,
    # not merely the generated-memory database.
    from daecore.cli.commands import uninstall as uninstall_command
    home = _make_home(tmp_path)
    uninstall_manifest.write_orphaned_manifest(
        home, version='1.0.0', record_count=3,
        created_at='2026-01-01T00:00:00+00:00',
    )
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')
    import daecore.security.key_material as _km
    monkeypatch.setattr(_km, 'credential_backend_available', lambda: True)
    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'removed'})

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc == 0
    assert not home.exists()
def _prepare_bundle_adoption(system_home, monkeypatch):
    """Inspect the bundle through the same preparation interface as install."""
    import io

    from daecore import term
    from daecore.setup import SKIPPABLE_STEPS
    from daecore.setup import bootstrap as install
    from daecore.setup.bootstrap.types import InstallOptions
    from tests._helpers.setup import allow_source_checkout_setup

    monkeypatch.setenv('DAECORE_HOME', str(system_home))
    allow_source_checkout_setup(monkeypatch)
    with term.lifecycle('install test', stream=io.StringIO()) as flow:
        plan = install.prepare_install(InstallOptions(
            skip=frozenset(SKIPPABLE_STEPS), yes=True, refresh_templates=False,
             host=('codex',),
            commands=unreachable_install_commands(),
        ), flow=flow)
        try:
            return plan.orphan_manifest
        finally:
            plan.close()


def _run_from_runtime(monkeypatch, home: Path) -> Path:
    """Enter as a managed runtime whose launcher is waiting outside it."""
    from tests._helpers.handoffs import capture_handoffs

    running = home / 'runtime' / 'daecore-1'
    (running / 'Scripts').mkdir(parents=True)
    (running / 'Scripts' / 'python.exe').write_text('running', encoding='utf-8')
    monkeypatch.setattr(sys, 'prefix', str(running))
    monkeypatch.setenv('DAECORE_LAUNCHER_WAITING', '1')
    capture_handoffs(monkeypatch)
    return running


def _stub_stopped_daemon(monkeypatch, home: Path) -> None:
    monkeypatch.setattr('daecore.paths.home', lambda: home)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: True)
    _stub_bundle_proof(monkeypatch)
    monkeypatch.setattr(daecore, '__version__', '1.2.3')


@pytest.mark.parametrize('purge', [False, True], ids=['uninstall', 'purge'])
def test_cmd_uninstall_leaves_only_its_running_runtime_to_the_waiting_launcher(tmp_path, monkeypatch, capsys, purge):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction
    from daecore.relay_support.environment import REMOVE_HOME_EXIT, REMOVE_RUNTIME_EXIT

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    running = _run_from_runtime(monkeypatch, home)
    if purge:
        import daecore.security.key_material as _km
        monkeypatch.setattr(_km, 'credential_backend_available', lambda: True)
        _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'removed'})

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=purge, yes=True, tmp=tmp_path))

    assert rc == (REMOVE_HOME_EXIT if purge else REMOVE_RUNTIME_EXIT)
    # A process must not delete the code it may still import, so all of it stays.
    assert (running / 'Scripts' / 'python.exe').read_text(encoding='utf-8') == 'running'
    assert (home / 'runtime' / 'current').read_text(encoding='utf-8') == 'daecore-1'
    assert not (home / 'index.db.gen-0001').exists()
    transaction = read_uninstall_transaction()
    assert transaction.phase == 'complete'
    # Neither step may read as done while the runtime is still there, or a recovery would skip it.
    assert not {'home-reduced', 'home-removed'} & set(transaction.completed_steps)
    # Nor may the verdict: the folder still holds the runtime when it prints.
    assert closing_verdicts(capsys.readouterr().out)[0].endswith('once this command exits')
    if purge:
        assert transaction.disposition == 'purged'
        assert [entry.name for entry in home.iterdir()] == ['runtime']
    else:
        assert transaction.disposition == 'uninstalled'
        assert (home / 'projects' / 'default' / 'store.enc').exists()
        assert uninstall_manifest.read_orphaned_manifest(home) is not None


def _command_removal(monkeypatch, tmp_path, *, in_process: bool, outcome: str | None = None) -> list:
    """Pin who may remove the `daecore` command, and record each removal asked of the installer."""
    from daecore.daemon import runtime

    asked = []
    monkeypatch.setattr(runtime, 'launcher_removal_command', lambda: 'pipx uninstall daecore')
    monkeypatch.setattr(runtime, 'recorded_seed_venv', lambda *_a: tmp_path / 'seed')
    monkeypatch.setattr(runtime, 'can_remove_command_in_process', lambda: in_process)
    monkeypatch.setattr(runtime, 'remove_launcher_package', lambda seed: asked.append(seed) or outcome)
    return asked


@pytest.mark.parametrize(('ending', 'expected'), [
    ('launcher', 'Daecore command — removed once this command exits; if it stays, run `pipx uninstall daecore`'),
    ('removed', 'Daecore command removed'),
    ('failed', 'Daecore command remains — pipx did not remove it'),
    ('person', 'Daecore command remains'),
])
def test_the_receipt_ends_with_what_happened_to_the_daecore_command(tmp_path, monkeypatch, capsys, ending, expected):
    """The command is the one thing an uninstall leaves; its own row says what happens to it.

    ``launcher`` is the Windows launcher's job after exit; ``removed`` and ``failed`` are systems
    that delete a running program's files, where the uninstall asks the installer itself.
    """
    from daecore.cli.commands import uninstall as uninstall_command

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    if ending == 'launcher':
        monkeypatch.setenv('DAECORE_LAUNCHER_REMOVES_COMMAND', '1')
    _run_from_runtime(monkeypatch, home)
    asked = _command_removal(monkeypatch, tmp_path, in_process=ending in {'removed', 'failed'},
                             outcome='pipx did not remove it' if ending == 'failed' else None)

    uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))

    out = capsys.readouterr().out
    assert 'Memory kept — a later `daecore setup` adopts it' in out
    assert expected in out
    assert ('fix: pipx uninstall daecore' in out) is (ending in {'failed', 'person'})
    assert asked == ([tmp_path / 'seed'] if ending in {'removed', 'failed'} else [])


def test_a_failed_uninstall_keeps_the_daecore_command_for_its_retry(tmp_path, monkeypatch, capsys):
    from daecore.cli.commands import uninstall as uninstall_command

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    _run_from_runtime(monkeypatch, home)
    asked = _command_removal(monkeypatch, tmp_path, in_process=True)
    monkeypatch.setattr(uninstall_manifest, 'write_orphaned_manifest', lambda *_a, **_kw: (False, 'the disk is full'))

    assert uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path)) == 1
    assert asked == []
    assert 'Daecore command' not in capsys.readouterr().out


def test_retrying_a_failed_uninstall_leaves_the_runtime_to_the_launcher_again(tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction
    from daecore.relay_support.environment import REMOVE_RUNTIME_EXIT

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    running = _run_from_runtime(monkeypatch, home)
    write_manifest = uninstall_manifest.write_orphaned_manifest
    writes = []

    def fails_once(*args, **kwargs):
        writes.append(args)
        return (False, 'the disk is full') if len(writes) == 1 else write_manifest(*args, **kwargs)

    monkeypatch.setattr(uninstall_manifest, 'write_orphaned_manifest', fails_once)
    args = _uninstall_args(purge=False, yes=True, tmp=tmp_path)

    assert uninstall_command.cmd_uninstall(args) == 1
    assert read_uninstall_transaction().phase == 'recovery_failed'
    assert (running / 'Scripts' / 'python.exe').exists()

    assert uninstall_command.cmd_uninstall(args) == REMOVE_RUNTIME_EXIT

    assert read_uninstall_transaction().phase == 'complete'
    assert (running / 'Scripts' / 'python.exe').read_text(encoding='utf-8') == 'running'
    assert (home / 'projects' / 'default' / 'store.enc').exists()
    assert uninstall_manifest.read_orphaned_manifest(home) is not None


def test_retrying_a_failed_purge_leaves_the_runtime_and_clears_the_home(tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction
    from daecore.relay_support.environment import REMOVE_HOME_EXIT

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    running = _run_from_runtime(monkeypatch, home)
    import daecore.security.key_material as _km
    monkeypatch.setattr(_km, 'credential_backend_available', lambda: True)
    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'failed'})
    args = _uninstall_args(purge=True, yes=True, tmp=tmp_path)
    assert uninstall_command.cmd_uninstall(args) == 1

    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'removed'})

    assert uninstall_command.cmd_uninstall(args) == REMOVE_HOME_EXIT

    transaction = read_uninstall_transaction()
    assert transaction.phase == 'complete' and transaction.disposition == 'purged'
    assert [entry.name for entry in home.iterdir()] == ['runtime']
    assert (running / 'Scripts' / 'python.exe').read_text(encoding='utf-8') == 'running'


def test_failed_purge_keeps_its_runtime_and_asks_the_launcher_for_nothing(tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    running = _run_from_runtime(monkeypatch, home)
    import daecore.security.key_material as _km
    monkeypatch.setattr(_km, 'credential_backend_available', lambda: True)
    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'failed'})

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=True, yes=True, tmp=tmp_path))

    assert rc == 1
    assert (running / 'Scripts' / 'python.exe').exists()


def test_a_postcondition_failing_after_removal_asks_the_launcher_for_nothing(tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon import uninstall_transaction
    from daecore.setup import uninstall_intent

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    running = _run_from_runtime(monkeypatch, home)
    monkeypatch.setattr(uninstall_intent, 'verify_host_postimages', lambda _intent: (False, 'a host file changed'))

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))

    assert rc == 1
    assert (running / 'Scripts' / 'python.exe').exists()
    assert uninstall_transaction.read_uninstall_transaction().phase == 'recovery_failed'


@pytest.mark.parametrize('setting', ['no-launcher', 'runs-elsewhere'])
def test_cmd_uninstall_removes_the_runtime_itself_unless_it_runs_from_it(tmp_path, monkeypatch, setting):
    from daecore.cli.commands import uninstall as uninstall_command
    from tests._helpers.handoffs import capture_handoffs

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    _run_from_runtime(monkeypatch, home)
    if setting == 'no-launcher':
        monkeypatch.delenv('DAECORE_LAUNCHER_WAITING', raising=False)
        capture_handoffs(monkeypatch)
    else:
        monkeypatch.setattr(sys, 'prefix', str(tmp_path / 'seed'))

    rc = uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path))

    assert rc == 0
    assert not (home / 'runtime').exists()


def test_recovery_inside_another_command_never_leaves_the_runtime(tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon import uninstall_barrier
    from daecore.setup import uninstall_execution

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    _run_from_runtime(monkeypatch, home)
    original_apply = uninstall_execution.execute_uninstall
    attempts = {'count': 0}

    def crash_once(plan, **kwargs):
        attempts['count'] += 1
        if attempts['count'] == 1:
            kwargs['checkpoint']('host-unwired')
            raise RuntimeError('simulated process death after commit')
        return original_apply(plan, **kwargs)

    monkeypatch.setattr(uninstall_execution, 'execute_uninstall', crash_once)
    assert uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=True, tmp=tmp_path)) == 1

    recovered = uninstall_barrier.recover_uninstall_transaction()

    assert recovered.status is uninstall_barrier.RecoveryStatus.UNINSTALLED
    assert not (home / 'runtime').exists()
