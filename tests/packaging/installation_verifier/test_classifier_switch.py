"""The release scenario judges the two-model default and the classifier's opt-in.

A real run drives installed commands. These tests pin the judgment: each state
has to hold in the record, the model files, the label table and the served
contract at once, so a fake installation that gets any one of them wrong must
fail the step it owes.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from installation_verifier import (
    classifier_switch,
    mcp_probe,
    memory_readback,
    profiles,
    relay_session,
)
from installation_verifier.receipt import STATUS_FAILED, STATUS_NOT_RUN, STATUS_PASSED

INSTALL = ('update', '--models', '--classifier', 'install')
REMOVE = ('update', '--models', '--classifier', 'remove', '--yes')


def _outcome(*, returncode=0, stdout=''):
    return SimpleNamespace(ok=returncode == 0, stdout=stdout, receipt_evidence=dict,
                           failure_summary=lambda: f'exit {returncode}')


class Installation:
    """An installed Daecore whose four readings follow the switch unless a test breaks one."""

    def __init__(self, *, wrong=None, offers_focus=None, install_exit=0, remove_exit=0,
                 labels_written=3, labels_left=0):
        self.installed, self.labels = False, 0
        self.wrong = wrong or {}
        self.offers_focus = offers_focus
        self.install_exit, self.remove_exit = install_exit, remove_exit
        self.labels_written, self.labels_left = labels_written, labels_left
        self.commands, self.steps, self.claims, self.retained = [], {}, [], []
        self.interpreters = []
        self.receipt = SimpleNamespace(open_claim=lambda **claim: self.claims.append(claim))
        self.box = SimpleNamespace(mcp_exe=Path('sandbox-mcp'), workspace=Path('sandbox-workspace'),
                                   home=Path('sandbox-home'))
        self.diagnostics = []

    def child_environment(self, *, environment):
        return {'DAECORE_HOME': 'sandbox-home', **environment}

    def active_runtime_python(self):
        return Path('active-runtime')

    def probe_python(self, _script, *, python=None):
        self.interpreters.append(python)
        return _outcome(stdout=json.dumps({
            'installed': self.installed, 'cleanup_pending': False, 'bundle_ready': self.installed,
            'labels': self.labels, **self.wrong,
        }))

    def probe_mcp(self, *, first_call, query):
        assert first_call == 'recall' and query
        offered = self.installed if self.offers_focus is None else self.offers_focus
        return _outcome(), {'first_call_ok': True, 'recall_offers_focus': offered}

    def run(self, *args, timeout):
        assert timeout > 0
        self.commands.append(args)
        if args == INSTALL:
            self.installed = self.install_exit in {0, 4}
            self.labels = self.labels_written if self.installed else 0
            return _outcome(returncode=self.install_exit)
        assert args == REMOVE
        self.installed = self.remove_exit != 0
        self.labels = self.labels if self.installed else self.labels_left
        return _outcome(returncode=self.remove_exit)

    def record(self, name, *, status, **_evidence):
        self.steps[name] = status

    def retain_for_diagnosis(self, outcome):
        self.retained.append(outcome)

    def attach_diagnosis(self, label, source):
        self.diagnostics.append((label, source))


@pytest.fixture(autouse=True)
def readback(monkeypatch):
    """The readback has its own tests; here it records the step it owes."""
    def record(drive, *, name, token, failure_detail):
        assert token and failure_detail
        drive.record(name, status=STATUS_PASSED)
        return True

    monkeypatch.setattr(memory_readback, 'record_memory_readback', record)


@pytest.fixture(autouse=True)
def host(monkeypatch):
    from installation_verifier import host_wiring

    command = ('registered-python', 'mcp_relay.py')
    monkeypatch.setattr(host_wiring, 'host_mcp_command', lambda _: (command, {'DAECORE_DAEMON_PORT': '61234'}))
    session = SimpleNamespace(connected=False, responding=True)

    def connect(server, environment, *, cwd, timeout):
        assert server == command and environment == {'DAECORE_HOME': 'sandbox-home', 'DAECORE_DAEMON_PORT': '61234'}
        assert cwd == Path('sandbox-workspace')
        session.connected = True
        return SimpleNamespace(answers=lambda **_: session.responding,
                               close=lambda: setattr(session, 'connected', False))

    monkeypatch.setattr(relay_session, 'open_relay', connect)
    return session


def test_a_two_model_install_proves_the_default_the_way_in_and_the_way_back(host):
    drive = Installation()
    run = drive.run

    def command(*args, timeout):
        assert host.connected is (args == INSTALL)
        return run(*args, timeout=timeout)

    drive.run = command
    assert classifier_switch.exercise_classifier_switch(drive, index_published=True)
    assert drive.commands == [INSTALL, REMOVE]
    assert set(drive.interpreters) == {Path('active-runtime')}
    assert drive.steps == {
        'two_model_default': STATUS_PASSED, 'classifier_opt_in': STATUS_PASSED,
        'classifier_removal': STATUS_PASSED, 'classifier_removal_keeps_memory': STATUS_PASSED,
    }


def test_classifier_install_requires_a_responsive_host(host):
    host.responding = False
    drive = Installation()
    assert not classifier_switch.exercise_classifier_switch(drive, index_published=True)
    assert not host.connected and not drive.commands
    assert drive.steps['classifier_opt_in'] == STATUS_FAILED


def test_every_step_it_records_is_owed_by_the_release_profile():
    drive = Installation()
    classifier_switch.exercise_classifier_switch(drive, index_published=True)
    assert set(drive.steps) <= set(profiles.resolve(profiles.RELEASE).scenarios)


def test_without_an_index_it_runs_nothing_and_leaves_the_claim_open():
    drive = Installation()
    assert not classifier_switch.exercise_classifier_switch(drive, index_published=False)
    assert drive.commands == [] and drive.steps == {}
    assert [(claim['name'], claim['status']) for claim in drive.claims] == [('classifier_switch', STATUS_NOT_RUN)]


@pytest.mark.parametrize('broken', [
    {'wrong': {'installed': True}},
    {'wrong': {'bundle_ready': True}},
    {'wrong': {'cleanup_pending': True}},
    {'wrong': {'labels': 2}},
    {'wrong': {'labels': None}},
    {'offers_focus': True},
])
def test_a_default_that_disagrees_anywhere_stops_before_the_opt_in(broken):
    drive = Installation(**broken)
    assert not classifier_switch.exercise_classifier_switch(drive, index_published=True)
    assert drive.steps == {'two_model_default': STATUS_FAILED}
    assert drive.commands == []


@pytest.mark.parametrize('broken, retained', [
    ({'install_exit': 1}, True),
    ({'install_exit': 4}, True),
    ({'offers_focus': False}, False),
    ({'labels_written': 0}, False),
])
def test_an_opt_in_that_did_not_widen_the_contract_fails_and_removes_nothing(broken, retained):
    drive = Installation(**broken)
    if 'offers_focus' in broken:
        # The default reads false here too; only the state after installing is wrong.
        drive.wrong = {}
    assert not classifier_switch.exercise_classifier_switch(drive, index_published=True)
    assert drive.steps['classifier_opt_in'] == STATUS_FAILED
    assert drive.commands == [INSTALL]
    assert bool(drive.retained) is retained
    assert drive.diagnostics == ([('classifier install daemon events', drive.box.home / 'daemon_events.jsonl')]
                                  if retained else [])


@pytest.mark.parametrize('broken', [{'remove_exit': 1}, {'labels_left': 2}])
def test_a_removal_that_left_labels_or_failed_is_not_a_return_to_the_default(broken):
    drive = Installation(**broken)
    assert not classifier_switch.exercise_classifier_switch(drive, index_published=True)
    assert drive.steps['classifier_removal'] == STATUS_FAILED
    assert 'classifier_removal_keeps_memory' not in drive.steps


@pytest.mark.parametrize('installed', [True, False])
def test_the_probe_reads_which_contract_the_real_tool_list_offers(installed):
    from daecore.server.application import AgentFeatures, create_application

    tools = asyncio.run(create_application(AgentFeatures(classifier_installed=installed)).list_tools())
    assert mcp_probe._recall_offers_focus(tools) is installed
