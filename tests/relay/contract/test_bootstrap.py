"""The pilot helper accepts only the two inputs bound together by the build."""
import hashlib
import json
import subprocess
import sys

from tests.relay._support import RELAY_FILE, ROOT
from tests.relay.contract._process import WAIT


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
               'plan', '0', hashlib.sha256(packed).hexdigest()]

    def run(payload):
        return subprocess.run(command, input=payload, cwd=tmp_path, capture_output=True, timeout=WAIT)

    valid = run(packed)
    assert valid.returncode == 0
    assert json.loads(valid.stdout)['port'] == 12345
    # A different magic number normally selects source compilation. A bad
    # digest must block even that otherwise usable fallback.
    changed_payload = run(b'xxxx' + packed[4:])
    script.write_bytes(script.read_bytes() + b'\n# changed\n')
    for refused in (changed_payload, run(packed)):
        assert refused.returncode != 0 and not refused.stdout
        assert b'could not verify' in refused.stderr and b'Traceback' not in refused.stderr
