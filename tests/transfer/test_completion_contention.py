"""An active maintenance reader must not turn a completed transfer into a missing import."""
import json
from contextlib import ExitStack, contextmanager

import pytest

from daecore._exclusive_lock import LockHeldError
from daecore.daemon.maintenance import completion
from daecore.transfer.journal import ROLLBACK_FAMILY
from tests.transfer.test_completion import _collect, _population, _published


def _hold_once(monkeypatch):
    original = completion.open_completed_work
    contended = []

    @contextmanager
    def competing(home, **identity):
        with ExitStack() as leases:
            if not contended:
                leases.enter_context(original(home, **identity))
            try:
                value = leases.enter_context(original(home, **identity))
            except LockHeldError:
                contended.append(identity)
                raise
            yield value

    monkeypatch.setattr(completion, 'open_completed_work', competing)
    return contended


@pytest.mark.parametrize('resuming', [False, True])
def test_short_contention_reopens_the_same_proof_without_republishing(homes, monkeypatch, resuming):
    if resuming:
        exported, code, *_ = _published(homes)
    else:
        homes.seed_source()
        homes.prepare_destination()
        exported, code = homes.export()
    published = _population(homes) if resuming else None
    contended = _hold_once(monkeypatch)
    approvals = []
    result = homes.import_file(exported.path, code, approve=lambda preview: approvals.append(preview) or True)
    assert len(contended) == 1
    assert result.verified, result.to_dict()
    assert len(approvals) == (0 if resuming else 1)
    assert json.loads(result.path.read_bytes())['export_id'] == exported.export_id
    assert not homes.pending_imports()
    before = _population(homes)
    assert not resuming or before == published
    replay = homes.import_file(exported.path, code, approve=lambda _: pytest.fail('approved again'))
    assert replay.verified and not any(replay.counts.values())
    assert _population(homes) == before


def test_persistent_contention_keeps_the_job_and_gives_a_retry(homes, monkeypatch):
    monkeypatch.setattr('daecore.transfer.completion._COMPLETION_WAIT_SEC', 0.2)
    exported, code, _, _, seal, state, proof = _published(homes)
    before = _population(homes)
    with homes.as_destination(), completion.open_completed_work(
        homes.destination, operation_id=seal.operation_id, journal_id=seal.journal_id,
    ):
        blocked = homes.import_file(exported.path, code, offer_delete=lambda *_: pytest.fail('offered deletion'))
        assert not blocked.ok and blocked.refusal_code == 'import_job_pending'
        assert 'in use' in blocked.detail and 'retry' in blocked.detail
        assert proof.is_file() and state.is_file() and exported.path.is_file()
    retry = homes.import_file(exported.path, code, approve=lambda _: pytest.fail('approved again'))
    assert retry.verified
    assert not homes.pending_imports() and _population(homes) == before


def _reader_of_working_files(homes, seal) -> ExitStack:
    """Read the import's working files, as background cleanup does, until closed."""
    reader = ExitStack()
    with homes.as_destination():
        reader.enter_context(ROLLBACK_FAMILY.read(homes.destination, seal.journal_id))
    return reader


def test_tidying_up_waits_for_a_reader_and_leaves_nothing_behind(homes, monkeypatch):
    exported, code, _, _, seal, _, _ = _published(homes)
    reader, release, tries = _reader_of_working_files(homes, seal), completion.release_completed_work, []

    def observed(home, group):
        results = release(home, group)
        tries.append([item.status for item in results])
        reader.close()
        return results

    monkeypatch.setattr(completion, 'release_completed_work', observed)
    offered = []
    result = homes.import_file(exported.path, code, offer_delete=lambda *_: offered.append(True))
    # The reader removes the released files as it leaves, so the second try can find them gone.
    assert tries[0] == ['deferred'] and len(tries) == 2 and tries[1][0] in {'absent', 'removed'}
    # Leftover files would also skip the offer to delete the export.
    assert result.verified and result.cleanup_incomplete == () and offered == [True]


def test_working_files_that_stay_busy_are_named_and_removed_later(homes, monkeypatch):
    monkeypatch.setattr('daecore.transfer.completion._COMPLETION_WAIT_SEC', 0.2)
    exported, code, _, _, seal, _, proof = _published(homes)
    reader = _reader_of_working_files(homes, seal)
    result = homes.import_file(exported.path, code)
    assert result.verified and result.cleanup_incomplete
    reader.close()
    assert all(item.status in {'absent', 'removed'} for item in _collect(homes))
    assert not proof.exists() and not list((homes.destination / 'work').glob('transfer-rollback-*'))
