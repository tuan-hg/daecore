"""Opt-in installed qualification: one verifier profile, run under pytest's isolation.

On a development machine, installed lifecycle runs go through pytest, never a
standalone verifier command, so the test home, control directory, host wiring
and children stay isolated from the operator's installation. Set
``DAECORE_QUALIFY_INSTALLED`` to the verifier's arguments as a JSON list,
including ``--receipt``, and run this file alone with ``-p no:xdist``. Without
the variable the test is skipped, and a skip proves nothing.
"""
from __future__ import annotations

import json
import os

import pytest

ARGUMENTS = os.environ.get('DAECORE_QUALIFY_INSTALLED')


@pytest.mark.skipif(not ARGUMENTS, reason='set DAECORE_QUALIFY_INSTALLED to run an installed qualification')
def test_the_requested_installed_profile_passes(verify_installation):
    if os.environ.get('PYTEST_XDIST_WORKER'):
        pytest.fail('an installed qualification runs alone: pass -p no:xdist')
    arguments = json.loads(ARGUMENTS)
    assert isinstance(arguments, list) and '--receipt' in arguments, 'name the receipt the run must leave'
    assert verify_installation.main([str(argument) for argument in arguments]) == 0
