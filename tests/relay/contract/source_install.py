"""Explicit developer-source build. Needs the locked Rust compiler and local wheel directory."""
from __future__ import annotations

import os
import sys
import tarfile
from pathlib import Path

from daecore import package_build, package_install, relay_payload, source_build
from daecore.relay_support.runtime_selection import installed_distribution_evidence
from tests.relay._support import ROOT
from tests.relay.contract._native import native_command
from tests.relay.contract._peer import serving
from tests.relay.contract._process import Relay, result


def test_explicit_source_build_installs_the_archived_relay(pytestconfig, monkeypatch, tmp_path):
    tools = Path(pytestconfig.getoption('--relay-tools')).resolve(strict=True)
    with monkeypatch.context() as imports:
        imports.syspath_prepend(str(ROOT / 'scripts'))
        import build_release
        import relay_distribution

    root = tmp_path / 'source'
    packages = tmp_path / 'archives'
    packages.mkdir()
    inputs = relay_distribution.inputs(ROOT)
    relay_distribution.build(ROOT, packages, inputs)
    _, archive = build_release.select_artifacts(packages)
    build_release.read_sdist(archive, build_release.package_version(), relay_inputs=inputs)
    with tarfile.open(archive, 'r:gz') as source:
        source.extractall(root, filter='data')
    tree, = root.iterdir()
    fingerprint = package_build.source_tree_hash(str(tree))
    assert fingerprint and package_build.builds_relay(tree)
    assert not package_build.builds_relay(ROOT)
    monkeypatch.setenv('UV_NO_INDEX', '1')
    monkeypatch.setenv('UV_OFFLINE', '1')
    monkeypatch.setenv('UV_FIND_LINKS', tools.as_uri())
    monkeypatch.setenv('UV_LINK_MODE', 'copy')
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('CARGO_NET_OFFLINE', 'true')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    uv = package_install.require_uv(sys.executable)
    output = tmp_path / 'built'
    output.mkdir()
    built = source_build.build_wheels(tree, output, uv=uv, python=sys.executable, say=print)
    assert package_build.source_tree_hash(str(tree)) == fingerprint
    app, = built.wheels
    assert not app.endswith('none-any.whl')
    expected = relay_payload.from_wheel(Path(app))
    target = tmp_path / 'installed'
    package_install.create_runtime(target, uv=uv)
    python = package_install.runtime_executable(target, 'python')
    package_install.install_runtime(str(python), wheels=built.wheels, uv=uv)
    evidence = installed_distribution_evidence(target)
    assert relay_payload.installed(*evidence, expected=expected) == expected
    program = evidence[0] / '_relay' / relay_payload.PROGRAM
    assert os.access(program, os.X_OK)
    relay = Relay(native_command(program, evidence[0] / 'relay.py'), tmp_path)
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        assert host.call('tools/list', 1) == result(1, {'echo': 1})
