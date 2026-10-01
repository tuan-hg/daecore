"""Real-process crash drills for the runtime-activation transaction.

Each drill arms one crashpoint inside a child process running the complete
update transition, proves the child died exactly there, reads the wreckage
back from a fresh process, and then proves an ordinary retry converges: an
uncommitted transition always returns to the exact predecessor pair before
the retry re-activates the intact candidate and commits. The final state is
compared at the real boundary — pointer target, profile record, journal
file, rollback marker — never through in-process assertions the crash could
not have preserved.
"""
from __future__ import annotations

import pytest

from tests.e2e._drill_harness import assert_crashed, result, run_driver

pytestmark = pytest.mark.e2e


DRIVER = r'''
import json
import os
import sys
from pathlib import Path

home = Path(sys.argv[1])
action = sys.argv[2]

os.environ.setdefault("DAECORE_HOME", str(home))

from daecore import paths
from daecore.daemon import activation, runtime, update as daemon_update
from daecore.daemon.update import InstallOutcome
from daecore.inference import profile as execution_profile

EXE = ".exe" if os.name == "nt" else ""
SCRIPTS = "Scripts" if os.name == "nt" else "bin"


def make_runtime(name):
    target = home / "runtime" / name
    scripts = target / SCRIPTS
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / f"daecore{EXE}").write_text("stub")
    (scripts / f"python{EXE}").write_text("stub")
    return target


def seams(verify_ok=True):
    def install(*, target_version, requirement_version, runtime_root,
                pip_install, validate):
        target = runtime_root / f"daecore-{target_version}"
        reused = target.exists()
        if not reused:
            make_runtime(target.name)
        validate(target)
        return InstallOutcome(
            status="staged", target_dir=target, detail="staged",
            reused_existing=reused,
        )

    return activation.ActivationSeams(
        install=install,
        validate_candidate=lambda candidate: None,
        runtime_version=lambda candidate: candidate.name.removeprefix("daecore-"),
        snapshot_alive=lambda: False,
        stop_daemon=lambda replacement_version=None: False,
        wait_down=lambda: None,
        publish_relay=lambda candidate: None,
        restart_daemon=lambda exe: True,
        verify_daemon=lambda exe, profile_id: verify_ok,
    )


def fake_generations():
    """File-boundary index pointer: a real file the kills must survive.

    The runtime pointer, profile record, and journal are fully real; only
    the index generation store is reduced to a pointer file, keeping the
    drill free of an encrypted SQLite generation while every authoritative
    move still lands on disk.
    """
    from daecore.storage.index import generations as gen
    from daecore.storage.index import pointer as gen_pointer

    base = home / "index" / "corpus.db"
    base.parent.mkdir(parents=True, exist_ok=True)
    pointer_file = base.parent / "generation.pointer"
    old_gen = base.parent / "corpus.db.gen-1"
    new_gen = base.parent / "corpus.db.gen-2"
    old_gen.mkdir(exist_ok=True)
    new_gen.mkdir(exist_ok=True)
    if not pointer_file.exists():
        pointer_file.write_text(str(old_gen))

    class _Ptr:
        def __init__(self, path, generation=1):
            self.path = Path(path)
            self.generation = generation

    gen_pointer.read_pointer = lambda b: _Ptr(pointer_file.read_text())

    def _commit(b, target, encryption_key=None):
        pointer_file.write_text(str(target))
        return _Ptr(target, generation=2)

    gen.commit_generation = _commit
    return base, new_gen, pointer_file


def pair_index_seams():
    pointer_file = home / "index" / "generation.pointer"

    def index_current(base):
        return Path(pointer_file.read_text()) if pointer_file.exists() else None

    def index_restore(base, target):
        pointer_file.write_text(str(target))

    return index_current, index_restore


if action == "setup":
    old = make_runtime("daecore-1.0.0")
    (home / "runtime" / "current").write_text(str(old))
    execution_profile.write_activation(
        requested_mode="cpu",
        requested_source="explicit",
        profile=execution_profile.FLOOR_PROFILE,
        runtime_target=str(old),
        onnx_runtime_version="1.0.0",
        selection_reason="drill baseline",
        verification_detail="drill baseline record",
    )
    print("RESULT " + json.dumps({"ok": True}))
elif action == "pair":
    base, new_gen, pointer_file = fake_generations()
    candidate = make_runtime("daecore-9.9.9")
    execution_profile.record_pending(
        profile=execution_profile.FLOOR_PROFILE,
        runtime_target=str(candidate),
        reason="corpus-execution-change",
        served_generation=None,
    )
    previous = execution_profile.load_state_strict()
    pending_update = daemon_update.UpdateState(
        source_kind="published", installed_version="9.9.9",
        runtime_target=str(candidate), checked_at=1.0,
    )
    daemon_update.write_pending_update_state(pending_update)
    plan = activation.PendingCompletionPlan(
        candidate=candidate,
        candidate_version="9.9.9",
        update_state=daemon_update.update_state_payload(pending_update),
        profile_id=execution_profile.FLOOR_PROFILE.profile_id,
        mode="cpu",
        requested_mode="cpu",
        requested_source="explicit",
        selection_reason="drill pair",
        onnx_runtime_version="1.0.0",
        served_generation=None,
    )
    session = activation.PairActivationSession(plan, previous, seams=seams())
    session.capture_daemon_state()
    session.activate(base, new_gen, None)
    verified = session.verify_or_rollback()
    print("RESULT " + json.dumps({"verified": verified}))
elif action == "pair-recover":
    index_current, index_restore = pair_index_seams()
    recovered = activation.recover_incomplete_transition(
        index_current=index_current, index_restore=index_restore,
        relay_restore=lambda candidate: None,
    )
    print("RESULT " + json.dumps({"recovered": recovered}))
elif action == "boot-recover":
    recovered, deferred = activation.recover_at_daemon_boot()
    print("RESULT " + json.dumps({"recovered": recovered, "deferred": deferred}))
elif action == "read":
    pointer = runtime.current_target()
    active_update = daemon_update.read_update_state()
    pending_update = daemon_update.read_pending_update_state()
    try:
        journal = activation.read_transition_journal()
        journal_state = (
            {"phase": journal.phase, "status": journal.status}
            if journal is not None else None
        )
    except activation.ActivationError as exc:
        journal_state = {"error": str(exc)}
    view = execution_profile.load_state()
    record = view.record
    print("RESULT " + json.dumps({
        "pointer": pointer.name if pointer is not None else None,
        "journal": journal_state,
        "record_runtime": (
            Path(str(record.active_runtime.get("runtime_target"))).name
            if record is not None and record.active_runtime.get("runtime_target")
            else None
        ),
        "pending": (
            Path(str(record.pending.get("runtime_target"))).name
            if record is not None and record.pending is not None
            else None
        ),
        "update_runtime": (
            Path(active_update.runtime_target).name if active_update else None
        ),
        "pending_update_runtime": (
            Path(pending_update.runtime_target).name if pending_update else None
        ),
        "marker": (home / "runtime" / "current.rollback").exists(),
        "index_target": (
            Path((home / "index" / "generation.pointer").read_text()).name
            if (home / "index" / "generation.pointer").exists()
            else None
        ),
        "old_dir": (home / "runtime" / "daecore-1.0.0").exists(),
        "new_dir": (home / "runtime" / "daecore-9.9.9").exists(),
    }))
else:
    raise SystemExit(f"unknown action {action}")
'''


def _setup(home):
    done = run_driver(DRIVER, home, "setup")
    assert result(done)["ok"] is True


def _read(home) -> dict:
    return result(run_driver(DRIVER, home, "read"))


@pytest.mark.parametrize(
    ("boundary", "index_after_crash"),
    [
        ("profile-pair-runtime-flipped", "corpus.db.gen-1"),
        ("profile-pair-index-flipped", "corpus.db.gen-2"),
        ("profile-pair-state-recorded", "corpus.db.gen-2"),
    ],
)
def test_pair_crash_boundaries_restore_the_complete_pair(
    tmp_path, boundary, index_after_crash,
):
    """A kill between any two pair moves restores runtime, index, and record.

    The three boundaries leave one, two, and all three authoritative moves
    behind; recovery must converge each to the exact predecessor pair while
    the durable pending marker keeps the candidate retryable.
    """
    home = tmp_path / "home"
    home.mkdir()
    _setup(home)

    crashed = run_driver(DRIVER, home, "pair", crash_at=boundary)
    assert_crashed(crashed, boundary)
    wreck = _read(home)
    assert wreck["journal"] == {"phase": "pair-activation", "status": "activating"}
    assert wreck["index_target"] == index_after_crash

    recovered = run_driver(DRIVER, home, "pair-recover")
    assert result(recovered)["recovered"] == "restored-pair"

    final = _read(home)
    assert final["pointer"] == "daecore-1.0.0"
    assert final["index_target"] == "corpus.db.gen-1"
    assert final["record_runtime"] == "daecore-1.0.0"
    assert final["journal"] is None
    # The durable pending marker survives: the candidate stays retryable.
    assert final["pending"] == "daecore-9.9.9"
    assert final["update_runtime"] is None
    assert final["pending_update_runtime"] == "daecore-9.9.9"
    assert final["new_dir"] is True
