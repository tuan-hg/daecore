"""Doctor's grouped human render: section map coverage and rendering shape."""
from __future__ import annotations

from typing import get_args

from daecore.cli.daemon_commands.doctor import (
    _DOCTOR_SECTIONS,
    _SECTION_BY_NAME,
    _doctor_section_for,
)
from daecore.doctor.signals import SignalName


def test_every_signal_name_maps_to_exactly_one_section():
    # The grouped render must never orphan a check into the catch-all merely
    # because a new SignalName was added without a section decision.
    names = set(get_args(SignalName))
    unmapped = sorted(names - set(_SECTION_BY_NAME))
    assert not unmapped, (
        f'SignalName(s) missing a doctor section: {unmapped} — add each to '
        f'_DOCTOR_SECTIONS in cli/daemon_commands/doctor.py'
    )
    listed = [name for members in _DOCTOR_SECTIONS.values() for name in members]
    assert len(listed) == len(set(listed)), 'a check name appears in two sections'


def test_unknown_names_fall_into_the_catch_all():
    # Synthetic/test-fabricated names must still render somewhere visible.
    assert _doctor_section_for('never-registered-check') == 'Other'
