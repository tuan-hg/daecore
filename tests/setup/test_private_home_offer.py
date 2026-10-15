"""Setup's first step: make a home this account owns private, once approved.

Only other accounts' access is repaired; a link, another owner or an unsafe
folder above the home keeps its change by hand.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore import exit_codes, private_files
from daecore.approval import ApprovalDecision, ApprovalStatus
from daecore.setup.bootstrap import offer_private_home
from tests._helpers.access import grant_others_write


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    path = tmp_path / 'home'
    path.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(path))
    return path


def _refuse_home_as(monkeypatch, home: Path, kind: str) -> None:
    walk = private_files.control_directory

    def refusing(path, **kwargs):
        if Path(path) == home:
            raise private_files.ControlCustodyError('refused', path, kind)
        return walk(path, **kwargs)

    monkeypatch.setattr(private_files, 'control_directory', refusing)


def test_a_private_home_needs_no_step(home, capsys):
    assert offer_private_home(assume_yes=False) is None
    assert capsys.readouterr().out == ''


def test_an_approved_repair_makes_the_home_private(home, capsys):
    grant_others_write(home)
    assert private_files.control_refusal(home).kind == 'write'

    assert offer_private_home(assume_yes=True) is None

    assert private_files.control_refusal(home) is None
    out = capsys.readouterr().out
    assert str(home) in out
    assert 'now private' in out


def test_a_declined_repair_leaves_the_home_and_names_the_change(home, monkeypatch, capsys):
    grant_others_write(home)
    monkeypatch.setattr('daecore.approval.approve_binary',
                        lambda **_kw: ApprovalDecision(ApprovalStatus.DECLINED, 'declined'))

    assert offer_private_home(assume_yes=False) == exit_codes.FAILED

    assert private_files.control_refusal(home).kind == 'write'
    _problem, remedy = private_files.custody_refusal(private_files.control_refusal(home))
    assert f'fix: {remedy}, then run daecore setup' in capsys.readouterr().err


def test_without_a_terminal_the_repair_asks_for_yes(home, capsys):
    grant_others_write(home)

    assert offer_private_home(assume_yes=False) == exit_codes.USAGE

    assert private_files.control_refusal(home).kind == 'write'
    assert '--yes' in capsys.readouterr().err


@pytest.mark.parametrize('kind', ['owner', 'linked', 'ancestor', 'unopenable'])
def test_other_refusals_keep_their_change_by_hand(home, monkeypatch, capsys, kind):
    _refuse_home_as(monkeypatch, home, kind)
    monkeypatch.setattr(private_files, 'restrict_owned_directory',
                        lambda _path: pytest.fail('only a write refusal is repaired'))
    monkeypatch.setattr('daecore.approval.approve_binary',
                        lambda **_kw: pytest.fail('nothing is offered'))

    assert offer_private_home(assume_yes=True) == exit_codes.FAILED

    problem, remedy = private_files.custody_refusal(private_files.ControlCustodyError('refused', home, kind))
    err = capsys.readouterr().err
    assert problem in err
    assert f'fix: {remedy}, then run daecore setup' in err


def test_a_home_owned_by_a_group_gets_the_owner_change(home, monkeypatch, capsys):
    grant_others_write(home)

    def owned_elsewhere(path):
        raise private_files.ControlCustodyError('private work directory has a foreign owner', path, 'owner')

    monkeypatch.setattr(private_files, 'restrict_owned_directory', owned_elsewhere)

    assert offer_private_home(assume_yes=True) == exit_codes.FAILED

    _problem, remedy = private_files.custody_refusal(
        private_files.ControlCustodyError('refused', home, 'owner'))
    assert f'fix: {remedy}, then run daecore setup' in capsys.readouterr().err


def test_setup_stops_at_the_refusal_before_planning(home, monkeypatch):
    from daecore.setup import bootstrap as install
    from daecore.setup.bootstrap import types as install_types
    from tests._helpers.install_commands import unreachable_install_commands

    _refuse_home_as(monkeypatch, home, 'linked')
    monkeypatch.setattr(install, 'prepare_install', lambda *_a, **_kw: pytest.fail('planning must wait'))
    opts = install_types.InstallOptions(
        skip=frozenset(), yes=True, refresh_templates=False, host=('detected',),
        commands=unreachable_install_commands(),
    )

    assert install.run_install(opts) == exit_codes.FAILED
