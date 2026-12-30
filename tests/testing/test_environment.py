"""Child processes inherit the test harness's external-service isolation."""
from __future__ import annotations

import subprocess
import sys

from daecore.relay_support.environment import child_environment
from tests._helpers.processes import PROCESS_START


def test_child_cannot_select_the_real_os_credential_store():
    result = subprocess.run(
        [sys.executable, '-c', PROCESS_START + '''
import keyring
from keyring.backends.null import Keyring

database = keyring.get_keyring()
assert isinstance(database, Keyring), type(database).__module__

from daecore.security import key_material
from daecore.security.key_material import _bootstrap

# Exercise the keychain-only provisioning order used by macOS and Linux.
# The real adapter must find no persistent key and use the admitted test key.
_bootstrap.provisioning_order = lambda: (key_material.ProviderId.OS_KEYCHAIN,)
master = key_material.bootstrap_master()
assert master.provider is key_material.ProviderId.MACHINE_DERIVED
assert len(master.key) == 32
assert not key_material.provider_record_path().exists()
'''],
        env=child_environment(), capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
