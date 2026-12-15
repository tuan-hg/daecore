"""The verifier accepts shipped host commands and refuses lookalikes."""
import json
import os
from types import SimpleNamespace

from installation_verifier import host_wiring, relay_session, sandbox

from daecore.relay_support.processes import RELAY_IMAGE
from daecore.subprocesses import WINDOWS_RELAY_LOADER
from tests._helpers.relay_install import relay_interpreters


def _base_python(drive, directory):
    active, base = relay_interpreters(directory)
    drive.active_runtime_python = lambda: active
    return base


def test_readback_requires_the_stable_relay_and_an_exact_loader(tmp_path):
    box = SimpleNamespace(profile=tmp_path, seed_daecore_exe=tmp_path / 'cli', port=61234)
    drive = SimpleNamespace(box=box)
    codex = tmp_path / 'codex'
    codex.mkdir()
    (codex / 'AGENTS.md').write_text('Continuity constitution · digest', encoding='utf-8')
    relay = sandbox.stable_relay(box)
    relay.parent.mkdir(parents=True)
    relay.touch()
    script = str(relay)
    base = _base_python(drive, tmp_path)
    named = base.with_name(RELAY_IMAGE)
    named.hardlink_to(base)
    other = tmp_path / 'other.py'
    other.touch()

    def check(image, *args):
        (codex / 'config.toml').write_text(
            f'[mcp_servers.daecore]\ncommand = {json.dumps(str(image))}\nargs = {json.dumps(args)}\n'
            f'[mcp_servers.daecore.env]\nDAECORE_CLI = {json.dumps(str(box.seed_daecore_exe))}\n'
            f'DAECORE_DAEMON_PORT = "{box.port}"\n', encoding='utf-8',
        )
        ok, checks = host_wiring._codex_host_readback(drive)
        assert ok == checks['relay_transport_matches']
        parsed = host_wiring._codex_mcp_server(drive)
        assert (parsed['command'], *parsed['args']) == (str(image), *args)
        assert bool(host_wiring.host_mcp_command(drive)) == ok
        return ok

    assert check(base, script) and check(named, script)
    assert check(named, *WINDOWS_RELAY_LOADER, script) == (os.name == 'nt')
    assert not check(named, '-I', '-c', 'print(1)', script)
    assert not check(base, *WINDOWS_RELAY_LOADER, script)
    assert not check(named, *WINDOWS_RELAY_LOADER, str(other))
    assert not check(named, *WINDOWS_RELAY_LOADER, script, 'extra')
    assert not check(named)
    assert not check(other, script)
    named.unlink()
    named.write_bytes(b'wrong program')
    assert not check(named, script)


def test_host_demand_uses_the_checked_registration_or_stays_closed(tmp_path, monkeypatch):
    box = SimpleNamespace(profile=tmp_path, workspace=tmp_path, port=61234,
                          seed_daecore_exe=tmp_path / 'cli', mcp_exe=tmp_path / 'wrong')
    drive = SimpleNamespace(box=box, child_environment=lambda *, environment: {'HOME': str(tmp_path), **environment})
    config = tmp_path / 'codex' / 'config.toml'
    config.parent.mkdir()
    script = sandbox.stable_relay(box)
    script.parent.mkdir(parents=True)
    script.touch()
    image = _base_python(drive, tmp_path)
    opened = []

    def connect(command, environment, **kwargs):
        opened.append((command, environment))
        return SimpleNamespace(answers=lambda **kwargs: True, close=lambda: None)

    monkeypatch.setattr(relay_session, 'open_relay', connect)
    valid = (f'[mcp_servers.daecore]\ncommand = {json.dumps(str(image))}\n'
             f'args = [{json.dumps(str(script))}]\n[mcp_servers.daecore.env]\n'
             f'DAECORE_CLI = {json.dumps(str(box.seed_daecore_exe))}\nDAECORE_DAEMON_PORT = "61234"\n')
    for invalid in ('', valid + 'PYTHONPATH = "project"\n', valid.replace('61234', '61235'),
                    valid.replace('"61234"', '61234'), valid.replace('args = [', 'args = ["-c", ')):
        config.write_text(invalid, encoding='utf-8')
        with relay_session.connected_host(drive) as problem:
            assert problem
        assert not opened
    config.write_text(valid, encoding='utf-8')
    with relay_session.connected_host(drive) as problem:
        assert problem is None
    assert opened == [((str(image), str(script)), {'HOME': str(tmp_path), 'DAECORE_DAEMON_PORT': '61234',
                                                  'DAECORE_CLI': str(box.seed_daecore_exe)})]
