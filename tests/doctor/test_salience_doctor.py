"""Doctor: persistent signal when the Salience pedigree floor is loosened."""
from __future__ import annotations

import types

from daecore.doctor.checks import _check_salience_fire_unverified, find_check


def _cfg(fire_unverified):
    return types.SimpleNamespace(salience=types.SimpleNamespace(fire_unverified=fire_unverified))


def test_warn_when_fire_unverified_enabled():
    finding = _check_salience_fire_unverified(_cfg(True))
    assert finding.status == 'WARN'
    assert 'fire_unverified' in finding.message


def test_ok_when_fire_unverified_disabled():
    assert _check_salience_fire_unverified(_cfg(False)).status == 'OK'


def test_ok_when_salience_config_absent():
    # A config without a salience attr (defensive) is fail-closed → OK/silent.
    assert _check_salience_fire_unverified(types.SimpleNamespace()).status == 'OK'


def test_registered_in_check_registry():
    assert find_check('salience-fire-unverified') is not None
