"""The harness that the drills share."""
from __future__ import annotations

import pytest

from tests.e2e._drill_harness import result, run_driver

pytestmark = pytest.mark.e2e

_DRIVER = r'''
import json, keyring
print("RESULT " + json.dumps({"credential_store": type(keyring.get_keyring()).__module__}))
'''


def test_a_drill_cannot_reach_the_real_credential_store(tmp_path, monkeypatch):
    """Not even one that a module or session fixture starts, before the suite turns that store off for each test."""
    monkeypatch.delenv('PYTHON_KEYRING_BACKEND')
    assert result(run_driver(_DRIVER, tmp_path / 'home')) == {'credential_store': 'keyring.backends.null'}
