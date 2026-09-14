"""The request-time breach gate can load independently of proof construction."""

import os
import subprocess
import sys


def test_breach_state_does_not_eagerly_import_the_proof_owner(tmp_path):
    child = subprocess.run([sys.executable, '-c', '''
import sys
from daecore.assurance.integrity.breach import BreachState
assert not BreachState.healthy().active
assert 'daecore.assurance.integrity.proof' not in sys.modules
from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
assert AssuranceIntegrityOwner is not None
'''], env={**os.environ, 'DAECORE_HOME': str(tmp_path)},
        capture_output=True, text=True, timeout=20)
    assert child.returncode == 0, child.stderr
