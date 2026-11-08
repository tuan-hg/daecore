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
from pathlib import Path

import pytest

from tests.daemon.test_update_transaction import installation as _installation_fixture

installation = _installation_fixture

DRIVER = r"""
import json, sys
from pathlib import Path
from daecore.daemon import identity, runtime, update_journal
from daecore.daemon import update_transaction as tx
from daecore.inference import accelerator
from daecore.security import key_material
identity.installed_payload_sha256 = lambda _: 'a' * 64
identity.runtime_fingerprint_for_install = lambda _: 'b' * 32
accelerator.ensure_runtime_provider = lambda *a, **kw: None
from daecore.inference import model_preparation
model_preparation.prepare_models = lambda _config, **_kw: model_preparation.PrepareResult(tuple(
    model_preparation.RolePrepareOutcome(role, 'ready', role + ' proof') for role in ('embedder', 'reranker')))
runtime.publish_relay = lambda _: None
key_material.provisioning_order = tuple
from daecore.daemon.maintenance import identity as maintenance_identity
maintenance_identity._runtime_fingerprint = lambda: 'c' * 32
original_read = update_journal.read_request
update_journal.read_request = lambda journal_id=None, **kw: original_read(journal_id, executing=False)
request, directory = update_journal.read_request()
if sys.argv[1] == 'fail':
    tx._converge_data = lambda *a: (_ for _ in ()).throw(RuntimeError('candidate migration failed'))
if sys.argv[1] == 'stuck-after-reopening':
    from daecore.daemon import update_completion
    import os
    update_completion.complete_service = lambda *a, **kw: os._exit(97)
if sys.argv[1] == 'accepted-write':
    from tests._helpers.memory_state import seed_installed_memory
    record_id = seed_installed_memory('Record after reopening chose Postgres for the ledger.')
    print(json.dumps({'record_id':record_id}))
else:
    tx._execute(request, directory)
    print((directory/'result.json').read_text())
"""


def run(item, action, *, boundary=None):
    env = dict(os.environ)
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root)))
    if boundary:
        env["DAECORE_CRASHPOINT"] = "drill:" + boundary
    else:
        env.pop("DAECORE_CRASHPOINT", None)
    return subprocess.run(
        [sys.executable, "-c", DRIVER, action],
        env=env,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=90,
    )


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
    from daecore.daemon import runtime, update_journal
    from daecore.daemon.maintenance.status import read_maintenance_status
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
    from daecore.daemon import runtime, update_journal, update_protocol
    from daecore.daemon.maintenance.status import read_maintenance_status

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
    from daecore.daemon import update_journal, update_protocol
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


@pytest.mark.parametrize("boundary", ["update-projection-converged", "maintenance-selected-before-reopen"])
def test_a_torn_maintenance_record_is_read_from_its_copy_and_recovered(installation, boundary):
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.manifest import maintenance_manifest_path
    from daecore.daemon.maintenance.status import read_maintenance_status

    item = installation
    crashed = run(item, "run", boundary=boundary)
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    record = maintenance_manifest_path()
    record.write_bytes(record.read_bytes()[:40])
    assert read_maintenance_status().integrity == "ok"

    recovered = run(item, "run")

    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert json.loads((item.directory / "result.json").read_text())["status"] == "committed"
    assert runtime.current_target() == item.candidate
    assert not read_maintenance_status().active
    assert not record.exists() and not record.with_name(record.name + ".copy").exists()
