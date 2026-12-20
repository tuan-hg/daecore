"""Explicit developer-source build. Needs the locked Rust compiler and local wheel directory."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

from daecore import package_build, package_install, relay_payload, release_install, source_build
from daecore.daemon import runtime
from daecore.relay_support.runtime_selection import installed_distribution_evidence
from tests.relay._support import ROOT
from tests.relay.contract._native import native_command
from tests.relay.contract._peer import serving
from tests.relay.contract._process import Relay, result


def _source_tree(tmp_path, monkeypatch, checkout):
    root = tmp_path / 'source checkout'
    if checkout:
        # Exercise a normal checkout with the locked published Core. Building
        # Core from source has its own compiler, dependencies and tests.
        root.mkdir()
        for name in ('pyproject.toml', 'README.md', 'LICENSE', 'NOTICE'):
            shutil.copyfile(ROOT / name, root / name)
        for name in ('src', 'relay', 'filesystem', 'scripts'):
            shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns('__pycache__', 'target'))
        return root
    with monkeypatch.context() as imports:
        imports.syspath_prepend(str(ROOT / 'scripts'))
        import build_release
        import relay_distribution

    packages = tmp_path / 'archives'
    packages.mkdir()
    inputs = relay_distribution.inputs(ROOT)
    relay_distribution.build(ROOT, packages, inputs)
    _, archive = build_release.select_artifacts(packages)
    build_release.read_sdist(archive, build_release.package_version(), relay_inputs=inputs)
    with tarfile.open(archive, 'r:gz') as source:
        source.extractall(root, filter='data')
    tree, = root.iterdir()
    return tree


@pytest.mark.parametrize('checkout', [True, False], ids=['checkout', 'archive'])
def test_explicit_source_build_installs_the_relay(pytestconfig, monkeypatch, tmp_path, checkout):
    tools = Path(pytestconfig.getoption('--relay-tools')).resolve(strict=True)
    tree = _source_tree(tmp_path, monkeypatch, checkout)
    fingerprint = package_build.source_tree_hash(str(tree))
    assert fingerprint and package_build.native_relay_identity(tree)
    monkeypatch.setenv('UV_NO_INDEX', '1')
    monkeypatch.setenv('UV_OFFLINE', '1')
    monkeypatch.setenv('UV_FIND_LINKS', tools.as_uri())
    monkeypatch.setenv('UV_LINK_MODE', 'copy')
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('CARGO_NET_OFFLINE', 'true')
    for name in ('HOME', 'USERPROFILE', 'LOCALAPPDATA', 'XDG_DATA_HOME'):
        monkeypatch.setenv(name, str(tmp_path))
    home = tmp_path / 'h'
    home.mkdir(mode=0o700)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    uv = package_install.require_uv(sys.executable)

    def stage(name):
        staging = tmp_path / name
        staging.mkdir()
        # Let the real handover create, verify and select the first runtime.
        # Asking the candidate for help ends the drill before model setup.
        code = release_install.update_from_source({
            'home': str(home), 'staging': str(staging), 'artifact': {'kind': 'source', 'tree': str(tree)},
            'uv': uv, 'python': sys.executable, 'mode': 'update', 'argv': ['update', '--help'],
        })
        assert code == 0
        plan = json.loads((staging / 'update-plan.json').read_bytes())
        return home / 'runtime' / f"daecore-{plan['runtime_name']}", plan.get('wheels', [])

    target, wheels = stage('first')
    assert package_build.source_tree_hash(str(tree)) == fingerprint
    app, = wheels
    assert not app.endswith('none-any.whl')
    expected = relay_payload.from_wheel(Path(app))
    assert runtime.current_target() == target
    evidence = installed_distribution_evidence(target)
    assert relay_payload.installed(*evidence, expected=expected) == expected
    assert stage('repeat') == (target, [])
    program = evidence[0] / '_relay' / relay_payload.PROGRAM
    assert os.access(program, os.X_OK)
    checker = relay_payload.file_checker(evidence[0])
    assert checker is not None and os.access(checker, os.X_OK)
    relay = Relay(native_command(program, evidence[0] / 'relay.py'), tmp_path)
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        assert host.call('tools/list', 1) == result(1, {'echo': 1})

    # Rebuilding either program would fail with an empty offline Cargo cache.
    with (tree / 'src/daecore/__init__.py').open('ab') as stream:
        stream.write(b'\n# another update\n')
    assert package_build.source_tree_hash(str(tree)) != fingerprint
    empty = tmp_path / 'empty'
    empty.mkdir()
    monkeypatch.setenv('CARGO_HOME', str(empty))
    second, next_wheels = stage('another')
    assert second != target and second.exists()
    assert relay_payload.installed(*installed_distribution_evidence(second), expected=expected) == expected
    assert Path(next_wheels[0]).read_bytes() != Path(app).read_bytes()
    assert not list(empty.iterdir())
    # The first-party notices change with the app. Rebuilding Rust is
    # impossible in this empty, offline cache. Its dependency text must
    # nevertheless survive the new package.
    prefix = tree if checkout else tree / 'relay'
    with (prefix / 'NOTICE').open('ab') as stream:
        stream.write(b'\nUpdated application notice\n')
    third, _ = stage('notices')
    proof = installed_distribution_evidence(third)
    revised = relay_payload.installed(*proof)
    assert revised.program == expected.program and revised.helper == expected.helper
    assert revised.notices != expected.notices
    _, previous_text, _ = expected.read(evidence[0])
    _, current_text, _ = revised.read(proof[0])
    assert b'Updated application notice' in current_text
    marker = b'--- Daecore Relay dependency notices ---'
    assert previous_text.split(marker)[1] == current_text.split(marker)[1]
    assert not list(empty.iterdir())
    with (tree / 'relay/src/main.rs').open('ab') as stream:
        stream.write(b'\n// updated relay\n')
    assert source_build.reusable_relay(target, package_build.native_relay_identity(tree)) is None
