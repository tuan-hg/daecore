"""The verifier accepts shipped host commands and refuses lookalikes."""
import json
import os
from types import SimpleNamespace

from installation_verifier import host_wiring, sandbox

from daecore.relay_support.processes import RELAY_IMAGE
from daecore.subprocesses import WINDOWS_RELAY_LOADER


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
    named = tmp_path / RELAY_IMAGE
    named.touch()
    base = tmp_path / 'pythonw.exe'
    base.touch()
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
        assert host_wiring.host_mcp_command(drive)[0] == (str(image), *args)
        return ok

    assert check(base, script) and check(named, script)
    assert check(named, *WINDOWS_RELAY_LOADER, script) == (os.name == 'nt')
    assert not check(named, '-I', '-c', 'print(1)', script)
    assert not check(base, *WINDOWS_RELAY_LOADER, script)
    assert not check(named, *WINDOWS_RELAY_LOADER, str(other))
    assert not check(named, *WINDOWS_RELAY_LOADER, script, 'extra')
    assert not check(named)
