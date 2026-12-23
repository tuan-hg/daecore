"""Opt-in pytest drill for the finished program in the unmodified Linux build image."""
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def test_linux_floor(pytestconfig):
    binary = Path(pytestconfig.getoption('--native-relay')).resolve(strict=True)
    launcher = Path(__file__).resolve().parents[3] / 'src/daecore/relay.py'
    image = os.environ['RELAY_LINUX_IMAGE']
    # Download first, so a slow registry cannot use up the probe's time.
    subprocess.run(['docker', 'pull', '--quiet', image], check=True, timeout=600)
    subprocess.run([
        'docker', 'run', '--rm', '--pull=never', '--network=none',
        '-v', f'{binary}:/relay:ro', '-v', f'{launcher}:/launcher.py:ro',
        '-v', f'{Path(__file__).resolve()}:/probe.py:ro', image,
        'python3.14', '-I', '-S', '/probe.py',
    ], check=True, timeout=60)


def _probe():
    # A disabled home still exercises native loading and the verified Python
    # helper. A loader error or a refusal before reading the home must fail.
    assert os.confstr('CS_GNU_LIBC_VERSION') == 'glibc 2.28'
    python = Path(sys.executable).resolve(strict=True)
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory)
        (home / 'disabled').touch()
        launcher = home / 'mcp_relay.py'
        launcher.write_bytes(Path('/launcher.py').read_bytes())
        proc = subprocess.run(
            ['/relay', '--python', str(python), '--python-sha256', hashlib.sha256(python.read_bytes()).hexdigest(),
             '--launcher', str(launcher)],
            cwd=home, env=dict(os.environ, DAECORE_HOME=directory), input=b'', capture_output=True, timeout=30,
        )
        assert proc.returncode == 0 and b'Daecore is turned off' in proc.stderr, (proc.returncode, proc.stderr)


if __name__ == '__main__':
    _probe()
