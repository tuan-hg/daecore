"""Crash and damage drills over canonical checkpoint publication and restore.

A checkpoint is published by building a whole directory beside the ring and
renaming it into place; a restore replaces the live canonical home file by
file, holding a rollback snapshot for the window in which the home is torn.
Both sequences claim that an interruption leaves either the old state or the
new one, never a half-state that a later read mistakes for success. Neither
claim survives being tested by an exception: the restore's own ``except``
clause runs the rollback, so a fault-injection test measures the handler, not
the boundary.

These drills kill the writer outright at named crashpoints
(``daecore.testing.crashpoints``) and then observe the wreckage from a fresh
process: the ring is listed from the directory, manifests are re-verified
independently, records are read back through the ordinary backend, and the
assurance chain is re-verified from its rows.

Each drill proves one of exactly two outcomes:

  * Daecore converges without losing or duplicating governed state — the
    predecessor is restored, the record set is exactly what it was, and the
    chain is whole; or
  * Daecore refuses safely and names the recovery action, and the refusal is
    followed by a real recovery that restores the prior state.

The torn-home boundary additionally proves that an in-flight restore journal
outranks a coarse frozen-identity match; otherwise metadata from one side and
memory projects from the other can be mistaken for a completed operation.

The final two drills use damage rather than interruption: a byte-flipped
manifest and a wrong master key. Those are the failure modes an operator hits
without any crash at all, and the required behavior is a loud refusal that
leaves the live home untouched.

Isolation: every child runs with ``DAECORE_HOME`` and the platform control
roots redirected under the test's own temp directory, with every other
``DAECORE_*`` variable stripped. The master key is passed explicitly, so no
drill reaches the host keychain.
"""
from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

from tests.e2e._drill_harness import assert_crashed, result, run_driver

pytestmark = pytest.mark.e2e

_WORKSPACE = 'ws-drill'


# --- child driver -----------------------------------------------------------

# One driver for every step: the crashed run, the recovery run and the
# observation run all rebuild the same home, engine and config from identical
# code, so a drill cannot pass because two programs disagreed about the shape
# of the state under test.
_DRIVER = textwrap.dedent(
    '''
    import json
    import sys
    from datetime import UTC, datetime
    from pathlib import Path
    from types import SimpleNamespace

    from daecore.assurance.events import AssuranceEventType
    from daecore.backup.checkpoint import CanonicalCheckpointEngine
    from daecore.memory.coordinates import Origin
    from daecore.memory.schema import (
        MemoryEvent, MemoryEventType, MemoryRecord, TierMode, memory_id,
    )
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.security.keys import derive_project_key
    from daecore.storage.meta_store import open_meta_store

    HOME = Path(sys.argv[1])
    ACTION = sys.argv[2]
    ARGS = sys.argv[3:]
    KEY = b"KEYBYTE" * 32
    WORKSPACE = "WORKSPACE_ID"
    NOW = datetime(2026, 8, 19, tzinfo=UTC)


    def _config():
        return SimpleNamespace(
            repo_root=HOME / "workspace",
            memory_root=HOME / "memory",
            index_path=HOME / "index.db",
        )


    def _reference(label):
        content = {
            "memory-alpha": "the first governed record",
            "memory-beta": "a record written after the checkpoint",
        }[label]
        return memory_id(content)


    def _record(record_id, content):
        return MemoryRecord(
            id=record_id,
            content=content,
            tier_mode=TierMode.PINNED_LONG,
            origin=Origin.AUTHORED,
            origin_subtype="drill",
            content_types=["observation"],
            facet_posteriors={"observation": 1.0},
            classifier_version="recovery-drill",
            tau_version="recovery-drill",
            workspace_id="default",
            created_at=NOW,
            updated_at=NOW,
            observed_at=NOW,
            zone="unanchored",
        )


    def _backend():
        return SqlcipherBackend(
            HOME / "projects" / WORKSPACE,
            derive_project_key(KEY, WORKSPACE),
        )


    def _write_record(record_id, content):
        # Seed through the ordinary atomic remember transaction.
        backend = _backend()
        try:
            backend.commit_remember(
                _record(record_id, content),
                MemoryEvent(
                    record_id=record_id, created_at=NOW,
                    event_type=MemoryEventType.CREATED, reason='drill seed',
                ),
            )
        finally:
            backend.close()

    def _read_records():
        store = HOME / "projects" / WORKSPACE
        if not store.exists():
            return None
        backend = _backend()
        try:
            return sorted(backend.read_records())
        finally:
            backend.close()


    def _append(kind, payload, correlation):
        store = open_meta_store(HOME, KEY)
        try:
            store.assurance_ledger().append(
                kind, payload, correlation_id=correlation
            )
        finally:
            store.close()


    def _emit(payload):
        print("RESULT " + json.dumps(payload, sort_keys=True, default=str))


    def _canonical():
        return operation_scope(
            INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
            initiator=Initiator.INTERNAL,
        )


    if ACTION == "inspect":
        # Deliberately outside every mutation scope: an observation that needed
        # write authority could not read the state a crashed writer left.
        result = {"records": _read_records()}
        if (HOME / "meta.enc").exists():
            store = open_meta_store(HOME, KEY)
            try:
                ledger = store.assurance_ledger()
                events = ledger.events()
                try:
                    ledger.verify_integrity()
                    result["integrity"] = "intact"
                except Exception as exc:
                    result["integrity"] = f"broken: {type(exc).__name__}: {exc}"
                result["events"] = [event.event_type.value for event in events]
            finally:
                store.close()
        else:
            result["integrity"] = "absent"
            result["events"] = []
        _emit(result)
    elif ACTION == "seed":
        with _canonical():
            _write_record(_reference("memory-alpha"), "the first governed record")
            _append(
                AssuranceEventType.DECISION_COMMITTED,
                {"decision_kind": "drill-seed", "outcome": "accepted"},
                "corr-drill-seed",
            )
        _emit({"records": _read_records()})
    elif ACTION == "mutate":
        with _canonical():
            _write_record(_reference(ARGS[0]), "a record written after the checkpoint")
        _emit({"records": _read_records()})
    elif ACTION == "checkpoint":
        with _canonical():
            result = CanonicalCheckpointEngine(HOME, KEY).create_explicit(
                Path(ARGS[0]), force=len(ARGS) > 1 and ARGS[1] == "force"
            )
        _emit({
            "checkpoint_id": result.checkpoint_id,
            "record_count": result.record_count,
        })
    elif ACTION == "verify-checkpoint":
        from daecore.backup.checkpoint import verify_checkpoint

        try:
            verify_checkpoint(Path(ARGS[0]), master_key=KEY)
            _emit({"verified": True, "error": None})
        except Exception as exc:
            _emit({"verified": False, "error": f"{type(exc).__name__}: {exc}"})
    elif ACTION == "restore":
        from daecore.backup.checkpoint.restore import restore_checkpoint

        key = None if len(ARGS) > 1 and ARGS[1] == "wrong-key" else KEY
        if key is None:
            key = b"w" * 32
        try:
            result = restore_checkpoint(
                _config(), Path(ARGS[0]), home=HOME, master_key=key, force=True
            )
            _emit({"restored": True, "records": result.record_count, "error": None})
        except Exception as exc:
            _emit({
                "restored": False,
                "error": f"{type(exc).__name__}: {exc}",
                "records": None,
            })
    elif ACTION == "recover":
        # The production recovery entry point the maintenance CLI wraps. A
        # drill that called the rollback helper directly would prove the helper
        # works, not that an operator can reach it.
        from daecore.daemon.maintenance.recovery import recover_offline_maintenance

        try:
            decision = recover_offline_maintenance(_config(), apply=True)
            _emit({"recovered": True, "kind": str(decision.kind), "error": None})
        except Exception as exc:
            _emit({
                "recovered": False,
                "kind": None,
                "error": f"{type(exc).__name__}: {exc}",
            })
    else:
        raise SystemExit(f"unknown action {ACTION!r}")
    '''
).replace('b"KEYBYTE" * 32', 'b"k" * 32').replace('"WORKSPACE_ID"', f'"{_WORKSPACE}"')


def _child(
    home: Path,
    action: str,
    *args: str,
    crash_at: str | None = None,
) -> subprocess.CompletedProcess:
    """Drive one checkpoint or restore action, optionally armed to die."""
    return run_driver(_DRIVER, home, action, *args, crash_at=crash_at)


# --- on-disk observation ----------------------------------------------------

def _ring_names(ring: Path) -> list[str]:
    """List the ring from the directory, not from the producer's inventory."""
    if not ring.is_dir():
        return []
    return sorted(item.name for item in ring.iterdir())


def _parked_predecessors(ring: Path, target_name: str) -> list[str]:
    prefix = f'.{target_name}.replace-'
    return sorted(
        name for name in _ring_names(ring) if name.startswith(prefix)
    )


def _manifest_id(checkpoint: Path) -> str:
    payload = json.loads((checkpoint / 'manifest.json').read_text(encoding='utf-8'))
    return str(payload['checkpoint_id'])


# The two sides a restore can legitimately land on. Each drill seeds the same
# shape: the checkpoint captures one record and a chain that does not yet name
# the checkpoint, and the live home then gains a second record and the
# checkpoint's own created/verified events. Pairing the record set with the
# chain contents is what makes tearing visible — a home holding the
# predecessor's records under the checkpoint's chain, or the reverse, is
# neither side and no read of one alone would catch it.
def _reference(label: str) -> str:
    from daecore.memory.schema import memory_id

    return memory_id({
        'memory-alpha': 'the first governed record',
        'memory-beta': 'a record written after the checkpoint',
    }[label])


_CHECKPOINT_SIDE = 'checkpoint'
_PREDECESSOR_SIDE = 'predecessor'


def _restore_side(state: dict) -> str:
    """Name the side this home is on, or fail if it is on neither."""
    records = state['records']
    chain_names_checkpoint = 'checkpoint.created' in state['events']
    if records == [_reference('memory-alpha')] and not chain_names_checkpoint:
        return _CHECKPOINT_SIDE
    if records == sorted(
        [_reference('memory-alpha'), _reference('memory-beta')]
    ) and chain_names_checkpoint:
        return _PREDECESSOR_SIDE
    raise AssertionError(
        'the canonical home is a mixture of both sides of the restore: '
        f'records={records!r} events={state["events"]!r}'
    )


# --- fixtures ---------------------------------------------------------------

@pytest.fixture
def seeded(tmp_path: Path) -> Path:
    """A canonical home holding one record and one governed decision."""
    home = tmp_path / 'home'
    home.mkdir()
    (tmp_path / 'control').mkdir()
    (tmp_path / 'ring').mkdir()
    seeded = result(_child(home, 'seed'))
    assert seeded['records'] == [_reference('memory-alpha')], seeded
    return home


def _inspect(home: Path) -> dict:
    return result(_child(home, 'inspect'))


# --- checkpoint creation and publication ------------------------------------

def test_crash_before_publication_leaves_the_previous_ring_untouched(
    seeded: Path,
) -> None:
    """A fully built and independently verified checkpoint, never published.

    The stage directory is complete at this point, so the risk is that a later
    reader treats staging debris as a checkpoint or that the debris blocks the
    next create. Both are observable from the directory listing.
    """
    ring = seeded.parent / 'ring'
    first = ring / 'checkpoint-one'
    result(_child(seeded, 'checkpoint', str(first)))
    established = _manifest_id(first)

    second = ring / 'checkpoint-two'
    done = _child(
        seeded,
        'checkpoint',
        str(second),
        crash_at='checkpoint-verified-pre-publish',
    )
    assert_crashed(done, 'checkpoint-verified-pre-publish')

    assert not second.exists(), 'an unpublished checkpoint became visible'
    assert _manifest_id(first) == established, 'the established ring changed'
    assert result(_child(seeded, 'verify-checkpoint', str(first)))['verified']

    # Staging debris must not block the retry — an operator's next attempt is
    # the whole recovery path for this boundary.
    retried = result(_child(seeded, 'checkpoint', str(second)))
    assert retried['record_count'] == 1, retried
    assert result(_child(seeded, 'verify-checkpoint', str(second)))['verified']


def test_crash_while_the_predecessor_is_parked_restores_it(seeded: Path) -> None:
    """The target name is momentarily unoccupied during a forced replacement.

    This is the only window in which a checkpoint an operator already has can
    disappear. Recovery is name-based lineage: the parked sibling carries the
    target's name, and the next create restores it before doing anything else.
    """
    ring = seeded.parent / 'ring'
    target = ring / 'checkpoint-replaceable'
    result(_child(seeded, 'checkpoint', str(target)))
    established = _manifest_id(target)

    result(_child(seeded, 'mutate', 'memory-beta'))
    done = _child(
        seeded,
        'checkpoint',
        str(target),
        'force',
        crash_at='checkpoint-predecessor-parked',
    )
    assert_crashed(done, 'checkpoint-predecessor-parked')

    assert not target.exists(), (
        'the crash was armed at the wrong side of the rename'
    )
    parked = _parked_predecessors(ring, target.name)
    assert len(parked) == 1, _ring_names(ring)

    # The predecessor is recovered by the ordinary next create, which runs
    # `_recover_interrupted_replacement` before it resolves its own target.
    recreated = result(_child(seeded, 'checkpoint', str(target), 'force'))
    assert target.exists()
    assert _parked_predecessors(ring, target.name) == [], _ring_names(ring)
    assert recreated['record_count'] == 2, recreated
    assert result(_child(seeded, 'verify-checkpoint', str(target)))['verified']
    assert _manifest_id(target) != established, (
        'the forced replacement did not actually replace anything'
    )


def test_a_published_checkpoint_without_its_event_is_not_reported_verified(
    seeded: Path,
) -> None:
    """The directory is live but no ledger event names it.

    Publication and its assurance events are separate commits, so a crash
    between them is the state in which the bytes exist and the governed record
    does not. The checkpoint must not be readable back as verified evidence,
    because a verified-checkpoint claim is what the recovery-freshness gate
    consumes.
    """
    ring = seeded.parent / 'ring'
    target = ring / 'checkpoint-unrecorded'
    done = _child(
        seeded,
        'checkpoint',
        str(target),
        crash_at='checkpoint-published-pre-event',
    )
    assert_crashed(done, 'checkpoint-published-pre-event')

    assert target.exists(), 'publication had not happened at this boundary'
    state = _inspect(seeded)
    assert state['integrity'] == 'intact', state['integrity']
    assert 'checkpoint.verified' not in state['events'], state['events']
    assert 'checkpoint.created' not in state['events'], state['events']

    # The bytes are genuinely sound — the missing evidence is the ledger's, not
    # the archive's — so an operator's rerun records it without rebuilding.
    assert result(_child(seeded, 'verify-checkpoint', str(target)))['verified']
    result(_child(seeded, 'checkpoint', str(target), 'force'))
    after = _inspect(seeded)
    assert 'checkpoint.verified' in after['events'], after['events']


# --- restore ----------------------------------------------------------------

def test_crash_with_the_home_torn_mid_restore_is_recovered_not_reported_done(
    seeded: Path,
) -> None:
    """A proven restore journal outranks an incomplete frozen identity match.

    The metadata half has been replaced while the project stores are still the
    predecessor's. The installation identity does not cover that metadata, so
    it still equals the frozen identity. The restore's bound rollback snapshot
    is the stronger evidence: recovery must apply it and settle the whole home
    on the predecessor side.
    """
    ring = seeded.parent / 'ring'
    checkpoint = ring / 'checkpoint-before-mutation'
    result(_child(seeded, 'checkpoint', str(checkpoint)))
    result(_child(seeded, 'mutate', 'memory-beta'))

    before = _inspect(seeded)
    assert before['records'] == sorted(
        [_reference('memory-alpha'), _reference('memory-beta')]
    ), before
    assert _restore_side(before) == _PREDECESSOR_SIDE, before

    done = _child(
        seeded,
        'restore',
        str(checkpoint),
        crash_at='restore-meta-replaced',
    )
    assert_crashed(done, 'restore-meta-replaced')

    torn = _inspect(seeded)
    assert torn['integrity'] == 'intact', torn['integrity']
    with pytest.raises(AssertionError, match='mixture of both sides'):
        _restore_side(torn)

    recovered = result(_child(seeded, 'recover'))
    assert recovered['recovered'], recovered
    assert 'APPLY_OPERATION_JOURNAL' in recovered['kind'], (
        'the incomplete frozen identity pre-empted the restore journal: '
        f'{recovered["kind"]}'
    )

    after = _inspect(seeded)
    assert after['integrity'] == 'intact', after['integrity']
    assert _restore_side(after) == _PREDECESSOR_SIDE
    assert after['records'] == before['records']
    assert 'checkpoint.created' in after['events']

    # The damage is settled, not transient: an operator rerunning recovery is
    # given the same adopted home rather than a second chance at the rollback.
    # The rerun's own outcome is asserted, or an unrelated crash would leave
    # the state below unchanged and the claim unproven.
    rerun = result(_child(seeded, 'recover'))
    assert rerun['recovered'] or 'no maintenance recovery intent' in (
        rerun['error'] or ''
    ), rerun
    final = _inspect(seeded)
    assert _restore_side(final) == _PREDECESSOR_SIDE
    assert final == after


def test_crash_before_restore_verification_does_not_report_success(
    seeded: Path,
) -> None:
    """Every declared file is in place but nothing has verified the result.

    Publication finished here, so rolling forward is a legitimate outcome —
    but only if recovery reaches it through its own adjudication and
    verification rather than by assuming the crashed process succeeded. The
    caller must not be told the restore completed, the home must land wholly
    on one side, and the chain that arrives with it must be the chain that
    belongs to that side.
    """
    ring = seeded.parent / 'ring'
    checkpoint = ring / 'checkpoint-pre-verify'
    result(_child(seeded, 'checkpoint', str(checkpoint)))
    result(_child(seeded, 'mutate', 'memory-beta'))

    done = _child(
        seeded,
        'restore',
        str(checkpoint),
        crash_at='restore-published-pre-verify',
    )
    assert_crashed(done, 'restore-published-pre-verify')

    recovered = result(_child(seeded, 'recover'))
    assert recovered['recovered'], recovered

    after = _inspect(seeded)
    assert after['integrity'] == 'intact', after['integrity']
    # Either side is defensible here — publication finished, so adopting the
    # restored state and reverting to the predecessor are both coherent. What
    # is not defensible is a mixture, which is exactly what `_restore_side`
    # refuses to name.
    side = _restore_side(after)

    # Convergence is a property of the home, not of the second call's return:
    # a recovery that settled the state also cleared the intent, so a rerun
    # reporting nothing left to recover is the correct answer.
    settled = result(_child(seeded, 'recover'))
    assert settled['recovered'] or 'no maintenance recovery intent' in (
        settled['error'] or ''
    ), settled
    assert _restore_side(_inspect(seeded)) == side, (
        'a second recovery moved a home that had already settled'
    )


# --- damaged artifacts and wrong keys ---------------------------------------

def test_a_damaged_checkpoint_is_refused_and_the_live_home_is_untouched(
    seeded: Path,
) -> None:
    """One flipped byte in a sealed archive.

    No crash is involved: this is what an operator meets after bit rot or a
    truncated copy. The restore must refuse before it touches the live home,
    because a restore that starts and then discovers the damage has already
    destroyed the state the operator still had.
    """
    ring = seeded.parent / 'ring'
    checkpoint = ring / 'checkpoint-damaged'
    result(_child(seeded, 'checkpoint', str(checkpoint)))
    result(_child(seeded, 'mutate', 'memory-beta'))
    before = _inspect(seeded)

    payload = (checkpoint / 'manifest.json').read_bytes()
    (checkpoint / 'manifest.json').write_bytes(
        payload.replace(b'"schema_version"', b'"schema_versioX"', 1)
    )

    verified = result(_child(seeded, 'verify-checkpoint', str(checkpoint)))
    assert not verified['verified'], verified

    attempt = result(_child(seeded, 'restore', str(checkpoint)))
    assert not attempt['restored'], attempt
    assert attempt['error'], attempt

    after = _inspect(seeded)
    assert after['integrity'] == 'intact', after['integrity']
    assert after['records'] == before['records'], (
        'a refused restore still changed the live home'
    )


def test_restoring_with_the_wrong_key_refuses_without_mutating_the_home(
    seeded: Path,
) -> None:
    """The archive is sound; the key is not.

    A wrong key must fail as a refusal rather than as a partially applied
    restore of undecryptable bytes — the operator's existing home is the only
    readable copy left, so it has to survive the attempt intact.
    """
    ring = seeded.parent / 'ring'
    checkpoint = ring / 'checkpoint-keyed'
    result(_child(seeded, 'checkpoint', str(checkpoint)))
    result(_child(seeded, 'mutate', 'memory-beta'))
    before = _inspect(seeded)

    attempt = result(_child(seeded, 'restore', str(checkpoint), 'wrong-key'))
    assert not attempt['restored'], attempt
    assert attempt['error'], attempt

    after = _inspect(seeded)
    assert after['integrity'] == 'intact', after['integrity']
    assert after['records'] == before['records'], (
        'a wrong-key restore still changed the live home'
    )
