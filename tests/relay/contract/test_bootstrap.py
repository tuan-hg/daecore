"""The pilot helper accepts only the two inputs bound together by the build."""
import hashlib
import json
import marshal
import subprocess
import sys
import types
import zlib

from tests.relay._support import RELAY_FILE, ROOT
from tests.relay.contract._process import WAIT


def test_build_outputs_are_independent_of_checkout_and_interpreter_paths(tmp_path):
    outputs = []
    for name in ('first tree', 'other β'):
        root = tmp_path / name
        source = root / 'src' / 'daecore' / 'relay.py'
        source.parent.mkdir(parents=True)
        source.write_bytes(RELAY_FILE.read_bytes())
        contract = root / 'relay' / 'contract.py'
        contract.parent.mkdir()
        if sys.platform == 'win32':
            (contract.parent / 'src').mkdir()
            (contract.parent / 'src/windows.rc').write_bytes((ROOT / 'relay/src/windows.rc').read_bytes())
        contract.write_bytes((ROOT / 'relay' / 'contract.py').read_bytes())
        (contract.parent / 'Cargo.toml').write_bytes((ROOT / 'relay' / 'Cargo.toml').read_bytes())
        wire = root / 'wire.rs'
        subprocess.run([sys.executable, '-I', '-S', str(contract), str(wire)], cwd=tmp_path, check=True, timeout=WAIT)
        packed = (root / 'launcher.bin').read_bytes()
        resource = wire.with_name('relay.rc').read_bytes() if sys.platform == 'win32' else b''
        outputs.append((wire.read_bytes(), packed, resource))
        strings = wire.read_text(encoding='utf-8').replace('\\\\', '\\')
        assert str(root) not in strings and str(sys.base_prefix) not in strings
        code = marshal.loads(zlib.decompress(packed[4:]))
        assert isinstance(code, types.CodeType) and code.co_filename == 'mcp_relay.py'
    assert outputs[0] == outputs[1]


def test_helper_rejects_a_changed_source_or_packed_program(tmp_path, monkeypatch):
    pilot = ROOT / 'relay'
    script = tmp_path / 'relay.py'
    script.write_bytes(RELAY_FILE.read_bytes())
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_DAEMON_URL', 'https://127.0.0.1:12345/mcp')
    python = [sys.executable, '-I', '-S']
    subprocess.run([*python, str(pilot / 'contract.py'), str(tmp_path / 'wire.rs')],
                   cwd=tmp_path, check=True, timeout=WAIT)
    packed = (tmp_path / 'launcher.bin').read_bytes()
    helper = (pilot / 'bootstrap.py').read_text(encoding='utf-8')
    command = [*python, '-c', helper, str(script), hashlib.sha256(script.read_bytes()).hexdigest(),
               'plan', '0']

    def run(payload, *, expected=packed):
        invocation = [*command, hashlib.sha256(expected).hexdigest()]
        return subprocess.run(invocation, input=payload, cwd=tmp_path, capture_output=True, timeout=WAIT)

    valid = run(packed)
    assert valid.returncode == 0
    assert json.loads(valid.stdout)['port'] == 12345
    # A different bytecode version may compile the verified source. Neither
    # an unverified payload nor a changed source may select this fallback.
    other = b'xxxx' + packed[4:]
    compiled = run(other, expected=other)
    assert compiled.returncode == 0 and json.loads(compiled.stdout) == json.loads(valid.stdout)
    changed_payload = run(other)
    script.write_bytes(script.read_bytes() + b'\n# changed\n')
    for refused in (changed_payload, run(packed), run(other, expected=other)):
        assert refused.returncode != 0 and not refused.stdout
        assert b'could not verify' in refused.stderr and b'Traceback' not in refused.stderr
