"""Real process death at normal-update data and reopening boundaries.

Only candidate installation identity and native model inference are fixtures.
The encrypted stores, checkpoint, maintenance/admission locks, selected runtime,
profile records, journal decisions, and recovery adoption are real.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from tests._helpers.processes import PROCESS_START
from tests.daemon.test_update_transaction import installation as _installation_fixture

installation = _installation_fixture

DRIVER = r"""
import json, sys
from pathlib import Path
from daecore.daemon import identity, runtime
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import transaction as tx
from daecore.daemon.update import convergence as update_convergence
from daecore.daemon.update import dispatch as update_dispatch
from daecore.inference import accelerator
from daecore.security.key_material import _bootstrap as key_bootstrap
identity.installed_payload_sha256 = lambda _: 'a' * 64
identity.runtime_fingerprint_for_install = lambda _: 'b' * 32
accelerator.ensure_runtime_provider = lambda *a, **kw: None
from daecore.inference import model_preparation
model_preparation.prepare_models = lambda _config, **_kw: model_preparation.PrepareResult(tuple(
    model_preparation.RolePrepareOutcome(role, 'ready', role + ' proof') for role in ('embedder', 'reranker')))
if sys.argv[1].startswith('bundled'):
    from daecore.testing.crashpoints import crashpoint
    publish = runtime.publish_relay
    def publish_then_stop(target):
        result = publish(target)
        crashpoint("drill-relay-before-pointer")
        return result
    runtime.publish_relay = publish_then_stop
else:
    runtime.publish_relay = lambda _: None
key_bootstrap.provisioning_order = tuple
from daecore.daemon.maintenance import identity as maintenance_identity
maintenance_identity._runtime_fingerprint = lambda: 'c' * 32
original_read = update_journal.read_request
update_journal.read_request = lambda journal_id=None, **kw: original_read(journal_id, executing=False)
request, directory = update_journal.read_request()
if sys.argv[1] in ('fail', 'bundled-fail'):
    update_convergence._converge_data = lambda *a: (_ for _ in ()).throw(RuntimeError('candidate migration failed'))
if sys.argv[1] == 'stuck-after-reopening':
    from daecore.daemon.update import completion as update_completion
    import os
    update_completion.complete_service = lambda *a, **kw: os._exit(97)
if sys.argv[1] in ('hold-in-fence', 'recover-holding-lock'):
    # Hold the update lock as a real updater does; one stays inside the fence, one finishes the update.
    from daecore.daemon.update.ownership import acquire_update_lock, update_lock_path
    lock = acquire_update_lock(update_lock_path())
    print('held', flush=True)
if sys.argv[1] == 'recover-as-executor':
    # A recovery whose candidate runs while no process holds the update lock.
    from daecore.held_lock import acquire_held_lock
    lock = acquire_held_lock(update_journal.executor_lock_path())
    print('held', flush=True)
if sys.argv[1] == 'recovery-lock-briefly':
    # A recovery that still holds the update lock after its maintenance has reopened.
    import time
    from daecore.daemon.update.ownership import recovery_marked, update_lock_path
    from daecore.held_lock import acquire_held_lock
    lock = acquire_held_lock(update_lock_path())
    with recovery_marked():
        print('held', flush=True)
        time.sleep(3)
    lock.release()
    raise SystemExit(0)
if sys.argv[1] == 'hold-in-fence':
    import time
    update_convergence._converge_data = lambda *a: time.sleep(120)
if sys.argv[1] == 'accepted-write':
    from tests._helpers.memory_state import seed_installed_memory
    record_id = seed_installed_memory('Record after reopening chose Postgres for the ledger.')
    print(json.dumps({'record_id':record_id}))
else:
    # Only a starting service runs recovery without restarting the service itself.
    tx._execute(request, directory, restart_service=sys.argv[1] != 'run-as-starting-service')
    print((directory/'result.json').read_text())
"""


def _driver(action, boundary=None):
    env = dict(os.environ)
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root)))
    if boundary:
        env["DAECORE_CRASHPOINT"] = "drill:" + boundary
    else:
        env.pop("DAECORE_CRASHPOINT", None)
    return {"args": [sys.executable, "-c", PROCESS_START + DRIVER, action], "env": env, "cwd": root, "text": True}


def run(item, action, *, boundary=None):
    return subprocess.run(**_driver(action, boundary), capture_output=True, timeout=90)


class _ChildLog:
    """Read-from-start view over an unbounded temporary stderr file."""

    def __init__(self, stream):
        self._stream = stream

    def read(self) -> str:
        self._stream.seek(0)
        return self._stream.read()

    def close(self) -> None:
        self._stream.close()


def start(action):
    """The driver in the background, once it says it holds the update lock."""
    stderr_log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    process = subprocess.Popen(**_driver(action), stdout=subprocess.PIPE, stderr=stderr_log)
    try:
        assert process.stdout is not None
        line = process.stdout.readline().strip()
    except BaseException:
        stderr_log.close()
        raise
    if line != "held":
        stderr_log.seek(0)
        detail = stderr_log.read()
        stderr_log.close()
        raise AssertionError(detail)
    # Drain remaining stdout and keep stderr in an unbounded temp file so a child
    # holding update.lock cannot block on Windows's 4 KiB anonymous pipe buffer.
    drainer = threading.Thread(target=process.stdout.read, daemon=True)
    drainer.start()
    process.stderr = _ChildLog(stderr_log)
    process._stdout_drainer = drainer
    return process


def _close_started(process) -> None:
    drainer = getattr(process, "_stdout_drainer", None)
    if drainer is not None:
        drainer.join(timeout=5)
    if process.stdout is not None:
        process.stdout.close()
    if process.stderr is not None:
        process.stderr.close()


@pytest.mark.parametrize(
    "boundary",
    [
        "update-checkpoint-sealed",
        "update-projection-converged",
        "update-runtime-selected",
        "update-data-verified",
        "maintenance-selected-before-reopen",
        "maintenance-reopened",
    ],
)
def test_interruption_recovers_one_selected_candidate_without_replaying_committed_data(
    installation, boundary
):
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.daemon.update import journal as update_journal
    from tests._helpers.memory_state import read_installed_memory

    item = installation
    crashed = run(item, "run", boundary=boundary)
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    assert read_maintenance_status().active is (boundary != "maintenance-reopened")
    state = update_journal.read_state(item.directory)
    if boundary in {"maintenance-selected-before-reopen", "maintenance-reopened"}:
        assert state["decided"] is True
    accepted = None
    if boundary == "maintenance-reopened":
        written = run(item, "accepted-write")
        assert written.returncode == 0, written.stdout + written.stderr
        accepted = json.loads(written.stdout)["record_id"]
    recovered = run(item, "run")
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert json.loads((item.directory / "result.json").read_text())["status"] == "committed"
    assert runtime.current_target() == item.candidate
    assert not read_maintenance_status().active
    assert not update_journal.active_path().exists()
    if accepted:
        assert read_installed_memory(accepted).id == accepted


@pytest.mark.parametrize(('first', 'action', 'boundary'), [
    ('update-projection-converged', 'run', 'update-data-verified'),
    ('maintenance-reopened', 'stuck-after-reopening', None),
], ids=['before-reopening', 'after-reopening'])
def test_a_later_release_finishes_what_a_stuck_recovery_left(installation, first, action, boundary):
    """The journal outlasts the release that wrote it, and keeps its request and decision.

    The second run stands for a recovery that hangs until someone kills it. The third is a later
    release: it runs this journal with its own code, outside the candidate.
    """
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.daemon.update import journal as update_journal
    from daecore.daemon.update import protocol as update_protocol

    item = installation
    assert run(item, "run", boundary=first).returncode == 97
    stuck = run(item, action, boundary=boundary)
    assert stuck.returncode == 97, stuck.stdout + stuck.stderr
    request = json.loads((item.directory / "request.json").read_text())
    assert update_journal.read_state(item.directory)["decision"] == "forward"

    recovered = run(item, "run")

    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert json.loads((item.directory / "result.json").read_text())["status"] == "committed"
    assert update_protocol.digest(json.loads((item.directory / "request.json").read_text())) == (
        update_protocol.digest(request))
    assert runtime.current_target() == item.candidate
    assert not read_maintenance_status().active


def test_recovery_stops_a_search_process_the_interrupted_update_left(installation):
    from daecore.daemon.update import journal as update_journal
    from daecore.daemon.update import protocol as update_protocol
    from daecore.relay_support.processes import process_start_token
    from daecore.subprocesses import no_window_kwargs

    item = installation
    crashed = run(item, "run", boundary="update-projection-converged")
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    survivor = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(120)"], **no_window_kwargs())
    try:
        state = update_journal.read_state(item.directory)
        state["proof_process"] = {"pid": survivor.pid, "start": process_start_token(survivor.pid)}
        update_protocol.write_record(item.directory / "state.json", state)
        recovered = run(item, "run")
        assert recovered.returncode == 0, recovered.stdout + recovered.stderr
        assert survivor.wait(timeout=10) is not None
        assert update_journal.read_state(item.directory)["proof_process"] is None
    finally:
        survivor.kill()
        survivor.wait()


def test_interrupted_rollback_adopts_the_frozen_predecessor(installation):
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.status import read_maintenance_status

    item = installation
    crashed = run(item, "fail", boundary="update-predecessor-data-restored")
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    assert read_maintenance_status().active
    recovered = run(item, "run")
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert json.loads((item.directory / "result.json").read_text())["status"] == "failed-restored"
    assert runtime.current_target() == item.old
    assert not read_maintenance_status().active


def test_interrupted_preparation_recovers_without_requiring_a_snapshot(installation):
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.status import read_maintenance_status

    item = installation
    crashed = run(item, "run", boundary="update-before-checkpoint")
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    assert read_maintenance_status().active
    recovered = run(item, "run")
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert json.loads((item.directory / "result.json").read_text())["status"] == "failed-restored"
    assert runtime.current_target() == item.old
    assert not read_maintenance_status().active


@pytest.mark.parametrize("boundary", ["update-checkpoint-sealed", "update-projection-converged"])
def test_a_starting_service_rolls_back_an_undecided_update_instead_of_finishing_it(installation, boundary):
    """Finishing forward can take minutes, longer than a start may wait; a person's command still finishes it."""
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.daemon.update import artifacts as update_artifacts
    from daecore.daemon.update import journal as update_journal

    item = installation
    crashed = run(item, "run", boundary=boundary)
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    state = update_journal.read_state(item.directory)
    assert state.get("preimage_sha256") and not state.get("decided")

    recovered = run(item, "run-as-starting-service")

    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    result = json.loads((item.directory / "result.json").read_text())
    assert result["status"] == "failed-restored"
    assert "run `daecore update` to try again" in result["detail"]
    assert runtime.current_target() == item.old
    assert not read_maintenance_status().active
    assert not update_journal.active_path().exists()
    assert update_artifacts.last_update_problem(item.home)["detail"] == result["detail"]


@pytest.mark.parametrize('installation', ['bundled'], indirect=True)
@pytest.mark.parametrize('recover', ['bundled', 'bundled-fail'])
def test_recover_between_relay_publication_and_pointer_switch(installation, recover):
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.status import read_maintenance_status

    item = installation
    binary = Path(runtime.native_relay_command()[0])
    assert binary.read_bytes() == b'old'
    crashed = run(item, 'bundled', boundary='drill-relay-before-pointer')
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    assert runtime.current_target() == item.old and binary.read_bytes() == b'new'
    assert read_maintenance_status().active
    recovered = run(item, recover)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    target, status = ((item.old, 'failed-restored') if recover == 'bundled-fail' else (item.candidate, 'committed'))
    assert json.loads((item.directory / 'result.json').read_text())['status'] == status
    assert runtime.current_target() == target and runtime.artifact_currency(target).relay.current
    assert not read_maintenance_status().active


def test_failed_forward_recovery_selects_a_new_rollback_adjudication(installation):
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.status import read_maintenance_status

    item = installation
    crashed = run(item, "run", boundary="update-runtime-selected")
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    recovered = run(item, "fail")
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert json.loads((item.directory / "result.json").read_text())["status"] == "failed-restored"
    assert runtime.current_target() == item.old
    assert not read_maintenance_status().active


@pytest.mark.parametrize("torn", ["intent", "manifest"])
@pytest.mark.parametrize("boundary", ["update-projection-converged", "maintenance-selected-before-reopen"])
def test_a_torn_maintenance_record_is_read_from_its_copy_and_recovered(installation, boundary, torn):
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.intent import maintenance_intent_path
    from daecore.daemon.maintenance.manifest import maintenance_manifest_path
    from daecore.daemon.maintenance.status import read_maintenance_status

    item = installation
    crashed = run(item, "run", boundary=boundary)
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    record = maintenance_intent_path() if torn == "intent" else maintenance_manifest_path()
    record.write_bytes(record.read_bytes()[:40])
    assert read_maintenance_status().integrity == "ok"

    recovered = run(item, "run")

    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert json.loads((item.directory / "result.json").read_text())["status"] == "committed"
    assert runtime.current_target() == item.candidate
    assert not read_maintenance_status().active
    assert not record.exists() and not record.with_name(record.name + ".copy").exists()


@pytest.mark.parametrize("recovery", ["recover-holding-lock", "recover-as-executor"])
def test_update_waits_while_another_process_finishes_the_interrupted_update(installation, recovery):
    """The daemon can start recovering a dead update a moment before the person runs `update` again."""
    from daecore.daemon.automatic_recovery import (
        AutomaticRecoveryState,
        attempt_automatic_maintenance_recovery,
    )
    from daecore.daemon.maintenance.status import read_maintenance_status

    item = installation
    crashed = run(item, "run", boundary="update-checkpoint-sealed")
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    recovering = start(recovery)
    try:
        result = attempt_automatic_maintenance_recovery(restart_daemon=False, wait_for_update_recovery=True)
        assert recovering.wait(timeout=10) == 0, recovering.stderr.read()
    finally:
        recovering.kill()
        recovering.wait()
        _close_started(recovering)

    assert result.state is AutomaticRecoveryState.NOT_NEEDED
    assert json.loads((item.directory / "result.json").read_text())["status"] == "committed"
    assert not read_maintenance_status().active


def test_update_does_not_wait_for_an_update_a_person_is_running(installation):
    import time

    from daecore.daemon.automatic_recovery import (
        AutomaticRecoveryState,
        attempt_automatic_maintenance_recovery,
    )
    from daecore.daemon.maintenance.status import read_maintenance_status

    running = start("hold-in-fence")
    try:
        deadline = time.monotonic() + 60
        while not read_maintenance_status().active:
            assert running.poll() is None and time.monotonic() < deadline, running.stderr.read()
            time.sleep(0.2)
        started = time.monotonic()
        result = attempt_automatic_maintenance_recovery(restart_daemon=False, wait_for_update_recovery=True)
        assert time.monotonic() - started < 10
    finally:
        running.kill()
        running.wait()
        _close_started(running)

    assert result.state is AutomaticRecoveryState.LIVE_OWNER


def test_a_refused_update_says_why_its_automatic_recovery_stopped(installation):
    from daecore.operations.admission import admit_operation
    from daecore.operations.contract import Initiator
    from daecore.operations.errors import OperationRefusedError
    from daecore.operations.registry import UPDATE_OPERATION_TYPE

    crashed = run(installation, "run", boundary="update-checkpoint-sealed")
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    # This stand-in candidate has no interpreter, so the recovery the admission tries cannot start.
    with pytest.raises(OperationRefusedError) as refused:
        admit_operation(UPDATE_OPERATION_TYPE, initiator=Initiator.CLI)

    assert refused.value.refusal.code == "operation.maintenance_active"
    assert "Automatic recovery stopped: " in refused.value.refusal.recovery_action


def test_update_waits_for_a_recovery_that_still_holds_the_update_lock_after_reopening(installation):
    import time

    from daecore.daemon.automatic_recovery import (
        AutomaticRecoveryState,
        attempt_automatic_maintenance_recovery,
    )

    recovering = start("recovery-lock-briefly")
    try:
        started = time.monotonic()
        result = attempt_automatic_maintenance_recovery(restart_daemon=False, wait_for_update_recovery=True)
        waited = time.monotonic() - started
        assert recovering.wait(timeout=10) == 0, recovering.stderr.read()
    finally:
        recovering.kill()
        recovering.wait()
        _close_started(recovering)

    assert result.state is AutomaticRecoveryState.NOT_NEEDED
    assert waited > 1


def test_a_reused_process_id_in_a_crashed_update_lock_is_not_waited_for(installation):
    """The lock file still names the crashed updater, whose number now belongs to a live process."""
    import os
    import time

    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.daemon.update.ownership import update_lock_path

    crashed = run(installation, "run", boundary="update-checkpoint-sealed")
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    update_lock_path().write_text(json.dumps({"pid": os.getpid(), "state": "active"}), encoding="utf-8")

    started = time.monotonic()
    attempt_automatic_maintenance_recovery(restart_daemon=False, wait_for_update_recovery=True)

    assert time.monotonic() - started < 10


def test_a_recovery_holds_the_update_lock_as_every_candidate_expects(installation, monkeypatch):
    """A candidate of any release accepts its parent only through an ordinary update lock record."""
    import os

    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update.ownership import recovery_holds_update_lock, update_owner_is_live
    from daecore.lifecycle_gate import process_start_identity

    seen = []

    def dispatch(*, update_lock, restart_service):
        seen.append((update_owner_is_live(os.getpid(), process_start_identity(os.getpid())),
                     recovery_holds_update_lock()))

    monkeypatch.setattr(update_dispatch, "dispatch", dispatch)
    update_dispatch.recover_pending()

    assert seen == [(True, True)]
    assert not recovery_holds_update_lock()
