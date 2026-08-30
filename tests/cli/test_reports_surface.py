from __future__ import annotations

import pytest

from daecore.cli.parser import build_parser


def test_reports_requires_an_explicit_leaf() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['reports'])


def test_reports_public_surface_is_stats_sources_memory_and_audit() -> None:
    parser = build_parser()
    assert parser.parse_args(['reports', 'stats', '--all']).reports_cmd == 'stats'
    assert parser.parse_args([
        'reports', 'sources', '--workspace', 'alpha', '--json',
    ]).reports_cmd == 'sources'
    assert parser.parse_args(['reports', 'memory', '--json']).reports_cmd == 'memory'
    assert parser.parse_args(['reports', 'audit']).reports_cmd == 'audit'


@pytest.mark.parametrize('leaf', ['ingestion', 'inspect', 'explain'])
def test_retired_report_spelling_is_unparseable(leaf: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['reports', leaf])


@pytest.mark.parametrize('flag', ['--reset', '--routing', '--include-archive'])
def test_telemetry_has_no_mutating_or_mode_flags(flag: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['reports', 'telemetry', flag])


def test_telemetry_defaults_to_thirty_days_and_accepts_all() -> None:
    default = build_parser().parse_args(['reports', 'telemetry'])
    complete = build_parser().parse_args(['reports', 'telemetry', '--all'])
    assert default.days == 30 and default.all is False
    assert complete.all is True


@pytest.mark.parametrize('value', ['0', '-1', 'not-a-number'])
def test_telemetry_rejects_an_invalid_window_at_parse_time(value: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['reports', 'telemetry', '--days', value])
