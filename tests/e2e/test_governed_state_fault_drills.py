"""Crash drills over the durable boundaries of governed assurance state.

The assurance ledger is a hash chain whose head, rows and projections must
agree after any interruption, and the repair engine drives real world-changing
actions between two separate ledger commits. Both make durability claims that
only survive being stopped between two syscalls: an exception unwinds the
stack, closes the SQLite connection and rolls the transaction back on the way
out, so what a fault-injection test observes is an orderly abort, not a power
cut.

These drills kill the writer outright. Each arms one named crashpoint
(``daecore.testing.crashpoints``), performs a real append, admission or repair
step in a child process, and that child dies via ``os._exit`` — no unwinding,
no ``finally``, no flush. The parent then reopens the store independently and
reads the wreckage: chain integrity is re-verified from the rows, the head
pointers are compared against the last row, and the repair projection is read
back through the ordinary accessor.

Every drill proves one of exactly two outcomes at its boundary:

  * Daecore converges without losing or duplicating governed state — the chain
    is whole, an interrupted admission is queued exactly once, and an applied
    repair step is never applied twice; or
  * Daecore refuses safely and the refusal names the recovery action.

Isolation: every child runs with ``DAECORE_HOME`` and the platform control
roots redirected under the test's own temp directory, and with every other
``DAECORE_*`` variable stripped, so no drill can observe or touch a real
installation. The master key is supplied to ``open_meta_store`` directly, so
no drill reaches the host keychain.
"""
from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import pytest

from daecore.testing.crashpoints import CRASH_EXIT_CODE
from tests.e2e._drill_harness import (
    assert_crashed,
    describe,
    result,
    run_driver,
)

pytestmark = pytest.mark.e2e

# Chosen once and shared by every child so a drill's second process reads the
# same store its first process wrote. Never reaches a keychain: it is handed to
# `open_meta_store` directly.
_MASTER_KEY_BYTE = 'd'


# --- child driver -----------------------------------------------------------

# One driver for every step of every drill. Keeping seed, mutate and inspect in
# a single program means the crashed run and the recovery run rebuild the same
# ledger, engine and repair binding from identical code — a second program
# could drift and quietly prove nothing.
_DRIVER = textwrap.dedent(
    '''
    import json
    import sys
    from pathlib import Path

    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.repair.contracts import (
        FindingPredicate,
        RepairClassification,
        RepairPresentation,
        RepairRecipe,
        RepairRecovery,
        RepairSafety,
        RepairStep,
        StepObservation,
        VerificationResult,
        VerificationVerdict)
    from daecore.assurance.repair.engine import RepairEngine, RepairSource
    from daecore.assurance.repair.registry import (
        PreconditionAdapter,
        RepairBinding,
        RepairRegistry,
        StepAdapter,
        VerifierAdapter)
    from daecore.operations.contract import (
        Authority,
        AuthorityClaim,
        Effect,
        Initiator)
    from daecore.operations.registry import (
        INTERNAL_OPERATION_TYPES,
        REPAIR_OPERATION_TYPES)
    from daecore.operations.runtime import operation_scope
    from daecore.storage.meta_store import open_meta_store

    HOME = Path(sys.argv[1])
    ACTION = sys.argv[2]
    ARGS = sys.argv[3:]
    KEY = b"KEYBYTE" * 32
    DIGEST = "e" * 64
    ISSUE_KEY = "runtime.configuration:global"
    OCCURRENCE = "occ-drill-1"
    RECIPE_ID = "runtime.current-pointer.repair"

    # The repair step's real-world effect, observable from outside the process
    # that performed it. The counter is what proves a resumed repair did not
    # apply the action a second time; the probe reads the same file, so
    # recovery observes the world rather than trusting the ledger.
    APPLY_LOG = HOME / "applied.count"


    def _apply_count():
        if not APPLY_LOG.exists():
            return 0
        return int(APPLY_LOG.read_text(encoding="ascii").strip() or "0")


    def _binding():
        def probe(_invocation):
            return (
                StepObservation.APPLIED
                if _apply_count() > 0
                else StepObservation.NOT_APPLIED
            )

        def apply(_invocation):
            APPLY_LOG.parent.mkdir(parents=True, exist_ok=True)
            APPLY_LOG.write_text(str(_apply_count() + 1), encoding="ascii")

        def verify(_invocation):
            passed = _apply_count() > 0
            return VerificationResult(
                VerificationVerdict.PASS if passed else VerificationVerdict.FAIL,
                DIGEST,
                "condition_repaired" if passed else "condition_persists",
            )

        step = RepairStep(
            step_id="flip-pointer",
            adapter_id="runtime.pointer.step",
            authorities=(AuthorityClaim(Authority.RUNTIME, Effect.REPLACE),),
            commit_boundary=True,
            replay_guarded=True,
            rollback_supported=False,
        )
        recipe = RepairRecipe(
            recipe_id=RECIPE_ID,
            owner="daecore.daemon.runtime",
            predicate=FindingPredicate(
                health_id="runtime.configuration.health",
                issue_namespace="runtime.configuration",
                reason_codes=frozenset({"runtime_pointer_broken"}),
            ),
            operation_type=REPAIR_OPERATION_TYPES[RECIPE_ID],
            authorities=(
                AuthorityClaim(Authority.CANONICAL_STORE, Effect.MUTATE),
                AuthorityClaim(Authority.RUNTIME, Effect.REPLACE),
            ),
            classification=RepairClassification.AUTOMATIC_SAFE,
            safety=RepairSafety.automatic_pointer_swap(),
            precondition_adapter_id="runtime.pointer.precondition",
            steps=(step,),
            recovery=RepairRecovery.RESUME_OR_BLOCK,
            recovery_owner="assurance.repair-engine",
            max_attempts=2,
            verifier_id="runtime.pointer.verifier",
            presentation=RepairPresentation(
                "Repair the active runtime pointer",
                "Restore the package-owned runtime pointer.",
                ("Select the valid target.", "Verify the selected target."),
                "Only the runtime pointer changes.",
                "Verification failure leaves the finding open.",
            ),
        )
        return RepairBinding(
            recipe=recipe,
            precondition=PreconditionAdapter(
                "runtime.pointer.precondition",
                lambda _invocation: DIGEST,
            ),
            steps={
                step.step_id: StepAdapter(
                    "runtime.pointer.step", probe, apply, None
                )
            },
            verifier=VerifierAdapter("runtime.pointer.verifier", verify),
        )


    def _engine(ledger):
        return RepairEngine(
            ledger,
            RepairRegistry((_binding(),)),
            worker_lock_path=HOME / "repair-worker.lock",
        )


    def _emit(payload):
        print("RESULT " + json.dumps(payload, sort_keys=True))


    store = open_meta_store(HOME, KEY)
    try:
        ledger = store.assurance_ledger()
        if ACTION == "inspect":
            # Read-only, and deliberately outside any mutation scope: an
            # inspection that needed write authority could not observe the
            # wreckage a crashed writer left behind.
            events = ledger.events()
            try:
                ledger.verify_integrity()
                integrity = "intact"
            except Exception as exc:
                integrity = f"broken: {type(exc).__name__}: {exc}"
            repairs = [
                {
                    "work_id": str(row["work_id"]),
                    "state": str(row["state"]),
                    "attempt": int(row["attempt"]),
                    "last_step": (
                        None if row["last_step"] is None else str(row["last_step"])
                    ),
                }
                for row in ledger.repairs()
            ]
            _emit({
                "integrity": integrity,
                "count": len(events),
                "sequences": [event.sequence for event in events],
                "event_ids": [event.event_id for event in events],
                "head_hash": events[-1].event_hash if events else None,
                "repairs": repairs,
                "applied": _apply_count(),
                "findings": [
                    {"occurrence_id": str(row["occurrence_id"]),
                     "state": str(row["state"])}
                    for row in ledger.findings()
                ],
            })
        else:
            with operation_scope(
                INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
                initiator=Initiator.INTERNAL):
                if ACTION == "seed-finding":
                    ledger.append(
                        AssuranceEventType.FINDING_OPENED,
                        {
                            "issue_key": ISSUE_KEY,
                            "occurrence_id": OCCURRENCE,
                            "health_id": "runtime.configuration.health",
                            "state": "open",
                            "reason_code": "runtime_pointer_broken",
                            "evidence_digest": DIGEST,
                        },
                        correlation_id="corr-drill-finding",
                    )
                    _emit({"seeded": True})
                elif ACTION == "append":
                    event = ledger.append(
                        AssuranceEventType.DECISION_COMMITTED,
                        {"decision_kind": "drill", "outcome": "accepted"},
                        correlation_id="corr-drill-decision",
                        event_id=ARGS[0],
                    )
                    _emit({"sequence": event.sequence, "event_id": event.event_id})
                elif ACTION == "admit":
                    work = _engine(ledger).admit(
                        RECIPE_ID,
                        issue_key=ISSUE_KEY,
                        occurrence_id=OCCURRENCE,
                        scope_ref="global",
                        source=RepairSource.STANDARD,
                    )
                    _emit({"work_id": work.work_id, "state": work.state})
                elif ACTION == "run":
                    work = _engine(ledger).run(ARGS[0])
                    _emit({"work_id": work.work_id, "state": work.state})
                else:
                    raise SystemExit(f"unknown action {ACTION!r}")
    finally:
        store.close()
    '''
).replace('b"KEYBYTE" * 32', f'b"{_MASTER_KEY_BYTE}" * 32')


def _child(
    home: Path,
    action: str,
    *args: str,
    crash_at: str | None = None) -> subprocess.CompletedProcess:
    """Drive one governed-state action, optionally armed to die."""
    return run_driver(_DRIVER, home, action, *args, crash_at=crash_at)


# --- fixtures ---------------------------------------------------------------

@pytest.fixture
def drill_home(tmp_path: Path) -> Path:
    """An empty encrypted home, plus its sibling control root."""
    home = tmp_path / 'home'
    home.mkdir()
    (tmp_path / 'control').mkdir()
    return home


def _inspect(home: Path) -> dict:
    return result(_child(home, 'inspect'))


def _seed_chain(home: Path, count: int) -> dict:
    """Append *count* ordinary events so a drill starts from a real chain."""
    for index in range(count):
        done = _child(
            home, 'append', f'AE-seed-{index}'
        )
        assert done.returncode == 0, describe(done)
    return _inspect(home)


# --- assurance-ledger append ------------------------------------------------

def test_crash_before_the_ledger_commit_leaves_the_chain_exactly_as_it_was(
    drill_home: Path) -> None:
    """The row, projection and both head pointers are written but uncommitted.

    SQLite's transaction is the only thing standing between that and a chain
    whose head names an event the rows do not contain. Killing the process here
    proves the guarantee is the database's, not a cleanup handler's.
    """
    before = _seed_chain(drill_home, 2)

    done = _child(
        drill_home,
        'append',
        'AE-torn-append',
        crash_at='assurance-append-pre-commit',
    )
    assert_crashed(done, 'assurance-append-pre-commit')

    after = _inspect(drill_home)
    assert after['integrity'] == 'intact', after['integrity']
    assert after['count'] == before['count'], (
        'an uncommitted append survived the crash'
    )
    assert after['head_hash'] == before['head_hash']
    assert 'AE-torn-append' not in after['event_ids']

    # The chain is not merely unchanged: it is still writable, which is what an
    # operator needs after a power cut.
    recovered = _child(
        drill_home, 'append', 'AE-after-torn'
    )
    assert result(recovered)['sequence'] == before['count'] + 1


def test_crash_after_the_ledger_commit_leaves_a_whole_durable_event(
    drill_home: Path) -> None:
    """Past the commit the event is durable and its head must already agree.

    The head sequence and hash are updated inside the same transaction as the
    row, so a crash immediately after the commit is the case that would expose
    a two-phase head update.
    """
    before = _seed_chain(drill_home, 2)

    done = _child(
        drill_home,
        'append',
        'AE-committed',
        crash_at='assurance-append-committed',
    )
    assert_crashed(done, 'assurance-append-committed')

    after = _inspect(drill_home)
    assert after['integrity'] == 'intact', after['integrity']
    assert after['count'] == before['count'] + 1
    assert after['event_ids'][-1] == 'AE-committed'
    assert after['sequences'] == list(range(1, after['count'] + 1))


def test_replaying_an_interrupted_append_is_idempotent_not_duplicated(
    drill_home: Path) -> None:
    """The caller cannot know whether its append landed; retrying must be safe.

    A writer killed at the commit boundary has no way to report which side of
    it the process died on. The event id is the caller's idempotency key, so
    the identical retry must converge on one event rather than appending a
    second copy of the same fact.
    """
    _seed_chain(drill_home, 1)

    done = _child(
        drill_home,
        'append',
        'AE-retried',
        crash_at='assurance-append-committed',
    )
    assert_crashed(done, 'assurance-append-committed')
    committed = _inspect(drill_home)
    assert 'AE-retried' in committed['event_ids']

    retry = _child(
        drill_home, 'append', 'AE-retried'
    )
    assert result(retry)['sequence'] == committed['count']

    after = _inspect(drill_home)
    assert after['count'] == committed['count'], (
        'the identical retry appended a duplicate event'
    )
    assert after['integrity'] == 'intact'
    assert after['event_ids'].count('AE-retried') == 1


# --- repair admission -------------------------------------------------------

def test_crash_between_admission_and_queue_is_queued_exactly_once(
    drill_home: Path) -> None:
    """Admission and queue publication are two separate ledger commits.

    The engine documents that the durable admission is authoritative and is
    queued exactly once on recovery. That claim is about a process that
    disappears in the window between the two commits, so only a kill can test
    it: the admitted work must survive, the queue transition must happen once,
    and the repair must still be able to run to a terminal state.
    """
    seeded = _child(drill_home, 'seed-finding')
    assert seeded.returncode == 0, describe(seeded)

    done = _child(
        drill_home,
        'admit',
        crash_at='repair-admitted-pre-queue',
    )
    assert_crashed(done, 'repair-admitted-pre-queue')

    stranded = _inspect(drill_home)
    assert stranded['integrity'] == 'intact', stranded['integrity']
    assert len(stranded['repairs']) == 1, stranded['repairs']
    work = stranded['repairs'][0]
    assert work['state'] == 'admitted', (
        'the durable admission did not survive the interruption'
    )
    assert stranded['applied'] == 0, 'a repair step ran before it was queued'

    # Recovery: rerunning admission is idempotent, and the run converges.
    readmit = _child(drill_home, 'admit')
    readmitted = result(readmit)
    assert readmitted['work_id'] == work['work_id']

    after_admit = _inspect(drill_home)
    assert len(after_admit['repairs']) == 1, 'recovery admitted a second repair'

    ran = result(
        _child(
            drill_home,
            'run',
            work['work_id'])
    )
    assert ran['state'] == 'verified', ran

    final = _inspect(drill_home)
    assert final['integrity'] == 'intact'
    assert final['applied'] == 1, 'the recovered repair applied its step twice'
    assert len(final['repairs']) == 1


# --- repair commit ----------------------------------------------------------

def test_crash_after_a_repair_step_applies_never_applies_it_twice(
    drill_home: Path) -> None:
    """The world has changed; the ledger does not say so yet.

    This is the boundary where a naive resume double-applies: the engine has no
    record that the step ran, so only re-probing the world can tell it. The
    apply counter lives on disk and is incremented by the real adapter, so a
    second application is directly observable rather than inferred.
    """
    seeded = _child(drill_home, 'seed-finding')
    assert seeded.returncode == 0, describe(seeded)
    admitted = result(
        _child(drill_home, 'admit')
    )
    work_id = admitted['work_id']

    done = _child(
        drill_home,
        'run',
        work_id,
        crash_at='repair-step-applied-pre-commit',
    )
    assert_crashed(done, 'repair-step-applied-pre-commit')

    stranded = _inspect(drill_home)
    assert stranded['integrity'] == 'intact', stranded['integrity']
    assert stranded['applied'] == 1, 'the step did not actually apply'
    work = stranded['repairs'][0]
    assert work['state'] not in {'verified', 'failed', 'blocked'}, (
        'the ledger reached a terminal state for a step whose commit never ran'
    )

    resumed = result(
        _child(drill_home, 'run', work_id)
    )
    assert resumed['state'] == 'verified', resumed

    final = _inspect(drill_home)
    assert final['integrity'] == 'intact'
    assert final['applied'] == 1, (
        'the resumed repair applied its step a second time — the probe did not '
        'observe the world the crashed process left behind'
    )
    assert final['repairs'][0]['state'] == 'verified'


def test_repeated_crashes_at_the_step_boundary_still_converge_once(
    drill_home: Path) -> None:
    """One survived interruption is not evidence; an accumulating defect needs
    repetition to surface.

    Each iteration kills the engine at the same boundary. A resume that
    re-applied on any pass, or a chain that drifted, shows up as a counter
    above one or a broken integrity check at the end.
    """
    seeded = _child(drill_home, 'seed-finding')
    assert seeded.returncode == 0, describe(seeded)
    work_id = result(
        _child(drill_home, 'admit')
    )['work_id']

    crashes = 0
    for iteration in range(5):
        done = _child(
            drill_home,
            'run',
            work_id,
            crash_at='repair-step-applied-pre-commit',
        )
        crashes += done.returncode == CRASH_EXIT_CODE
        state = _inspect(drill_home)
        assert state['integrity'] == 'intact', (
            f'iteration {iteration}: {state["integrity"]}'
        )
        assert state['applied'] == 1, (
            f'iteration {iteration}: step applied {state["applied"]} times'
        )
        if done.returncode != CRASH_EXIT_CODE:
            # Once the step is recorded as applied the engine skips the
            # boundary entirely and runs to a terminal state — that is
            # convergence, not a missed drill.
            assert done.returncode == 0, describe(done)
            break

    # Convergence is only evidence if something was interrupted: a crashpoint
    # that stopped firing would let every iteration exit zero and leave this
    # drill green having exercised nothing.
    assert crashes, 'no iteration reached the crashpoint'

    final = result(
        _child(drill_home, 'run', work_id)
    )
    assert final['state'] == 'verified', final
    assert _inspect(drill_home)['applied'] == 1
