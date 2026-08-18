"""`reports telemetry --days` has one routing-window meaning.

The retired OCI view leaves no alternate default or dead argument shape.
Omitted and explicit zero both mean the entire retained query log; positive
values request exactly that many days.
"""
from __future__ import annotations

import argparse

import pytest

from daecore.cli import exit_codes
from daecore.cli.retrieval_commands import reports


def _args(**overrides) -> argparse.Namespace:
    base = {
        'days': None,
        'routing': False,
        'reset': False,
        'format': 'text',
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_explicit_zero_means_all_logged():
    since, label = reports._telemetry_window(_args(days=0))
    assert since is None
    assert label == 'all logged'


def test_absent_days_means_all_logged():
    since, label = reports._telemetry_window(_args())
    assert since is None
    assert label == 'all logged'


@pytest.mark.parametrize('days', [1, 3, 30])
def test_a_positive_window_is_exactly_that_many_days(days):
    since, label = reports._telemetry_window(_args(days=days))
    assert since is not None
    assert label == f'last {days}d'


def test_a_negative_window_is_refused_not_clamped(capsys):
    code = reports.cmd_telemetry_report(_args(days=-5, routing=True))
    err = capsys.readouterr().err

    assert code == exit_codes.USAGE
    assert '--days cannot be negative' in err
    assert 'use 0 for the whole log' in err
    assert 'does not apply' not in err


def test_a_negative_window_under_reset_answers_about_reset(capsys):
    code = reports.cmd_telemetry_report(_args(days=-5, reset=True))
    err = capsys.readouterr().err

    assert code == exit_codes.USAGE
    assert '--reset' in err
    assert '--routing' not in err


def test_the_reset_mode_refuses_a_window():
    misapplied = reports._telemetry_flags_outside_mode(_args(reset=True, days=7))
    assert misapplied is not None
    flags, mode, _why = misapplied
    assert flags == ['--days']
    assert mode == 'reset'


def test_coherent_combinations_are_not_refused():
    assert reports._telemetry_flags_outside_mode(_args(routing=True, days=0)) is None
    assert reports._telemetry_flags_outside_mode(_args(reset=True)) is None
