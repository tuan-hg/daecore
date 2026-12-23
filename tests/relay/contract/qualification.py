"""Explicit proof of the permanent host registration from a managed platform wheel."""
from __future__ import annotations

import os
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.relay._support import ROOT
from tests.relay.contract._peer import serving
from tests.relay.contract._qualification import install, run, write_hosts


def test_managed_installation_writes_real_host_files(released_trial, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    from installation_verifier import (
        daemon_readiness,
        host_registrations,
        host_wiring,
        relay_session,
        runner,
        sandbox,
    )
    from installation_verifier.managed_relay import ManagedRelay

    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', tmp_path / 'runs')
    box = sandbox.create(installer='uv')
    try:
        drive = runner.Runner(box, None)
        env = drive.child_environment()
        python = install(released_trial, box, env)
        assert drive.active_runtime_python() == python
        expected = ManagedRelay.for_install(released_trial.wheel, Path(sys._base_executable))
        with serving(SimpleNamespace(home=box.home)) as peer:
            target = replace(box, port=peer.port)
            env['DAECORE_DAEMON_PORT'] = str(peer.port)
            legacy = runner.Runner(target, None)
            native = runner.Runner(target, None, managed_relay=expected)
            sandbox.write_product_authority(target)
            files = write_hosts(target, env, python, legacy=True)
            assert set(files) == {*host_registrations.HOSTS, 'shared'}
            assert not host_wiring._codex_host_readback(legacy)[0]
            assert host_wiring.host_mcp_command(native) is None
            # An already open native connection is independent of the stale
            # saved command. Never execute an unverified script as a fallback.
            command, settings = expected.command(target), {'DAECORE_DAEMON_PORT': str(peer.port)}
            old = relay_session.open_relay(command, legacy.child_environment(environment=settings),
                                           cwd=box.workspace, timeout=20)
            assert old is not None
            with closing(old):
                assert old.answers(timeout=20)
                # Invoke the same command as post-update convergence. The
                # verifier must reject an old entry before launching a host.
                setup = [python, '-I', '-B', '-m', 'daecore.cli', 'setup']
                run([*setup, '--refresh-templates', '--yes'], target, env)
                run([*setup, '--check'], target, env)
                soul = host_registrations.paths(target)['hermes'][0].with_name('SOUL.md')
                assert '# Existing Hermes instructions' in soul.read_text(encoding='utf-8')
                assert host_wiring.host_mcp_command(legacy) is None
                evidence = host_registrations.verify_all(native)
                assert len(evidence['registrations']) == 8 and evidence['registrations']['copilot'] == 2
                assert host_wiring._codex_host_readback(native)[0]
                with relay_session.connected_host(native) as problem:
                    assert not problem
                    assert old.answers(timeout=20)
            with pytest.raises(ValueError, match='running relay'):
                expected.check_process(target, evidence['selection'], os.getpid())
            for host in host_registrations.HOSTS:
                command, environment = host_registrations.registration(target, host)
                relay = relay_session.open_relay(command, native.child_environment(environment=environment),
                                                cwd=box.workspace, timeout=20)
                assert relay is not None, host
                try:
                    expected.check_process(target, evidence['selection'], relay.pid)
                    assert relay.answers(timeout=20), host
                finally:
                    relay.close()
            # Manual MCP clients go through the installed console entry. Its
            # endpoint check and the helper must agree before Rust can send.
            manual = relay_session.open_relay(
                (str(box.mcp_exe),), dict(env, DAECORE_DAEMON_URL=peer.url, DAECORE_DAEMON_MODE='force'),
                cwd=box.workspace, timeout=20,
            )
            assert manual is not None
            with closing(manual):
                assert manual.answers(timeout=20)
            assert len(peer.matching('tools/call')) == 12
            for host, paths in host_registrations.paths(target).items():
                for path in paths:
                    original = path.read_bytes()
                    assert b'--managed' in original
                    path.write_bytes(original.replace(b'--managed', b'--altered'))
                    with pytest.raises(ValueError):
                        host_registrations.registration(target, host)
                    path.write_bytes(original)
        assert daemon_readiness.stable_relay_readback(native, python)[0]
        assert host_wiring.host_mcp_command(native)[0] == expected.command(box)
        wrong_python = runner.Runner(target, None, managed_relay=replace(expected, python_sha256='0' * 64))
        assert host_wiring.host_mcp_command(wrong_python) is None
        stable = Path(expected.command(box)[0]).resolve(strict=True)
        assert not sandbox.stable_relay(box).exists()
        aside = stable.parent.parent / 'withheld'
        stable.rename(aside)
        try:
            assert not daemon_readiness.stable_relay_readback(native, python)[0]
            assert host_wiring.host_mcp_command(native) is None
            with pytest.raises(AssertionError, match='RelayConfigurationError'):
                write_hosts(target, env, python)
        finally:
            aside.rename(stable)
        for name in (stable.name, 'mcp_relay.py', 'install.json', 'THIRD-PARTY.txt'):
            file = stable.with_name(name)
            saved = file.read_bytes()
            file.write_bytes(b'x' * len(saved))
            assert not daemon_readiness.stable_relay_readback(native, python)[0]
            assert host_wiring.host_mcp_command(native) is None
            file.write_bytes(saved)
        assert host_wiring.host_mcp_command(native) is not None
    finally:
        sandbox.remove(box)
