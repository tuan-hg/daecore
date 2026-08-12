"""`reports telemetry --days` means ONE thing on both views.

The verb collapsed three former verbs into modes, so `--days` reaches two
different renderers. Each resolved it with `days or <default>`, an idiom that
cannot distinguish "not given" from "given as 0" — so an explicit `--days 0`
selected a SEVEN DAY window on `--oci` and the entire log on `--routing`.
Same flag, same verb, opposite answers, neither announced.

Sibling of `test_cli_telemetry.py`, which is over its size baseline.
"""
from __future__ import annotations

import argparse

import pytest

from daecore.cli import exit_codes
from daecore.cli.retrieval_commands import reports


def _args(**overrides) -> argparse.Namespace:
    base = {
        'days': None, 'tool': None, 'oci': False, 'routing': False,
        'reset': False, 'format': 'text',
    }
    base.update(overrides)
    return argparse.Namespace(**base)


@pytest.mark.parametrize('default_days', [0, 7])
def test_explicit_zero_means_all_logged_on_every_view(default_days):
    """The defect, stated directly: 0 cannot depend on the view's default."""
    since, label = reports._telemetry_window(_args(days=0), default_days=default_days)
    assert since is None
    assert label == 'all logged'


def test_absent_days_still_honours_each_views_default():
    """Fixing 0 must not flatten the two defaults, which are documented."""
    oci_since, oci_label = reports._telemetry_window(_args(), default_days=7)
    routing_since, routing_label = reports._telemetry_window(_args(), default_days=0)

    assert oci_since is not None and oci_label == 'last 7d'
    assert routing_since is None and routing_label == 'all logged'


@pytest.mark.parametrize('days', [1, 3, 30])
def test_a_positive_window_is_that_many_days_on_both_views(days):
    for default_days in (0, 7):
        since, label = reports._telemetry_window(_args(days=days), default_days=default_days)
        assert since is not None
        assert label == f'last {days}d'


@pytest.mark.parametrize('mode', ['oci', 'routing'])
def test_a_negative_window_is_refused_not_clamped(mode, capsys):
    """Clamping had to invent a meaning; the OCI view read -5 as one day."""
    code = reports.cmd_telemetry_report(_args(days=-5, **{mode: True}))
    err = capsys.readouterr().err

    assert code == exit_codes.USAGE
    assert '--days cannot be negative' in err
    assert 'use 0 for the whole log' in err
    # NOT phrased as a flag-in-the-wrong-mode error: `--days` applies to this
    # view perfectly well. Only the value is wrong.
    assert 'does not apply' not in err


def test_a_negative_window_under_reset_answers_about_reset(capsys):
    """The mode named must be the mode typed.

    `--reset --days -5` is two problems at once, and the flag-versus-mode one
    is the real answer: the reset takes no window at any value. Checking the
    value first named `--oci`, a view the operator never asked for.
    """
    code = reports.cmd_telemetry_report(_args(days=-5, reset=True))
    err = capsys.readouterr().err

    assert code == exit_codes.USAGE
    assert '--reset' in err
    assert '--oci' not in err and '--routing' not in err


def test_the_reset_mode_still_refuses_a_window():
    """The pre-existing refusal must survive the new one being added."""
    misapplied = reports._telemetry_flags_outside_mode(_args(reset=True, days=7))
    assert misapplied is not None
    flags, mode, _why = misapplied
    assert flags == ['--days']
    assert mode == 'reset'


def test_a_coherent_combination_is_not_refused():
    assert reports._telemetry_flags_outside_mode(_args(oci=True, days=7)) is None
    assert reports._telemetry_flags_outside_mode(_args(routing=True, days=0)) is None
    assert reports._telemetry_flags_outside_mode(_args(reset=True)) is None
