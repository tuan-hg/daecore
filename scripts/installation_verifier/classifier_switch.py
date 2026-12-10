"""The two-model default and the classifier's opt-in, through the installed commands.

A fresh installation must run without the classifier and serve the core agent
contract. The opt-in command must then add it, and removing it must return the
installation to where it started with its memory intact. Each state is read
four ways, the record, the model files, the label table and the tool list served
through the real relay, because any one of them could agree while the others do not.
"""
from __future__ import annotations

from contextlib import closing

from installation_verifier import memory_readback, relay_session, runner
from installation_verifier.receipt import STATUS_FAILED, STATUS_NOT_RUN

# Installing downloads the model, then labels everything the installation holds.
_INSTALL_TIMEOUT_SEC = 3600.0
_REMOVE_TIMEOUT_SEC = 900.0
_STATE_PROBE = (
    "import json\n"
    "from daecore.classifier.installation import read_installation\n"
    "from daecore.config import load_daemon_config\n"
    "from daecore.daemon.classifier_setup import label_count\n"
    "from daecore.inference.roles.classifier_artifacts import classifier_bundle_ready\n"
    "state = read_installation()\n"
    "print(json.dumps({'installed': state.installed, 'cleanup_pending': state.cleanup_pending,\n"
    "                  'bundle_ready': classifier_bundle_ready(),\n"
    "                  'labels': label_count(load_daemon_config())}))\n"
)


def _served_contract(drive) -> bool | None:
    """Whether the running installation offers the classifier's argument; None if it did not answer."""
    outcome, payload = drive.probe_mcp(first_call='recall', query=runner.SEEDED_RECALL_QUERY)
    if not outcome.ok or not isinstance(payload, dict) or not payload.get('first_call_ok'):
        return None
    return payload.get('recall_offers_focus')


def _agrees(drive, *, installed: bool) -> tuple[bool, dict]:
    """Whether the record, the model files, the labels and the served contract all say ``installed``."""
    outcome = drive.probe_python(_STATE_PROBE, python=drive.active_runtime_python())
    state = runner.json_object(outcome) if outcome.ok else None
    offers_focus = _served_contract(drive)
    labels = state.get('labels') if isinstance(state, dict) else None
    holds = (type(labels) is int and (labels > 0) is installed and state.get('installed') is installed
             and state.get('cleanup_pending') is False and state.get('bundle_ready') is installed
             and offers_focus is installed)
    return holds, {'state': state, 'offers_focus': offers_focus}


def exercise_classifier_switch(drive: runner.Runner, *, index_published: bool) -> bool:
    """Prove the default, then the one way in and the way back out."""
    if not index_published:
        drive.receipt.open_claim(
            name='classifier_switch', status=STATUS_NOT_RUN,
            reason='no index was published; see index_build_and_recall',
        )
        return False

    default, evidence = _agrees(drive, installed=False)
    runner.check(
        drive, 'two_model_default', default,
        passed='a fresh installation holds no classifier and serves the core agent contract',
        failed='a fresh installation disagrees about the classifier being absent',
        data=evidence,
    )
    if not default:
        return False

    # The command restarts the daemon, then waits for its background labeler.
    # Keep a host connected so the replacement can finish even on a slow machine.
    relay = relay_session.open_relay(
        (str(drive.box.mcp_exe),), drive.child_environment(),
        cwd=drive.box.workspace, timeout=runner.PROBE_TIMEOUT_SEC,
    )
    if relay is None:
        drive.record('classifier_opt_in', status=STATUS_FAILED, detail='the host connection did not initialize')
        return False
    with closing(relay):
        if not relay.answers(timeout=runner.PROBE_TIMEOUT_SEC):
            drive.record('classifier_opt_in', status=STATUS_FAILED, detail='the daemon did not answer the host')
            return False
        installing = drive.run('update', '--models', '--classifier', 'install', timeout=_INSTALL_TIMEOUT_SEC)
        if not installing.ok:
            # Capture this installation's starts and stops before closing the host changes demand.
            drive.attach_diagnosis('classifier install daemon events', drive.box.home / 'daemon_events.jsonl')
    if not installing.ok:
        drive.retain_for_diagnosis(installing)
    adopted, evidence = _agrees(drive, installed=True)
    runner.check(
        drive, 'classifier_opt_in', installing.ok and adopted,
        passed='the opt-in command staged the model, labeled what was owed and widened the served contract',
        failed=f'the opt-in did not leave one installed state; {installing.failure_summary()}',
        data={**installing.receipt_evidence(), **evidence},
    )
    if not (installing.ok and adopted):
        return False

    removing = drive.run('update', '--models', '--classifier', 'remove', '--yes', timeout=_REMOVE_TIMEOUT_SEC)
    if not removing.ok:
        drive.retain_for_diagnosis(removing)
    returned, evidence = _agrees(drive, installed=False)
    removed = removing.ok and returned
    runner.check(
        drive, 'classifier_removal', removed,
        passed='removal purged its labels and returned the installation to the core contract',
        failed=f'removal did not return the installation to its default; {removing.failure_summary()}',
        data={**removing.receipt_evidence(), **evidence},
    )
    return removed and memory_readback.record_memory_readback(
        drive, name='classifier_removal_keeps_memory', token='zarvintel',
        failure_detail='a saved memory could not be read back after the classifier was removed',
    )


__all__ = ['exercise_classifier_switch']
