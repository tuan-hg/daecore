"""Operator approval and final publication of a saved-memory file."""
import pytest

from tests.transfer._harness import DESTINATION_USER


def _forget_state(homes):
    from daecore.config import load_config
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority

    with homes.as_source(), ErasureAuthority.open(homes.source, key_config=load_config(), read_only=True) as ledger:
        return ledger.requests(include_closed=True), ledger.generation(), ledger.marker_count()


def interrupt_forget_export(folder, boundary):
    """Child entry point: stop on a real owner boundary without running cleanup."""
    import os
    from pathlib import Path
    from unittest.mock import patch

    from daecore.config import load_config
    from daecore.daemon import operation_hooks
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority
    from daecore.transfer.export import export_memories
    from tests.transfer._harness import cli_operation

    operation_hooks.install()

    def stop(*_args, **_kwargs):
        os._exit(97)

    def report(label, _total):
        if boundary == 'answered' and label == 'Running forget requests':
            stop()

    original = ErasureAuthority.begin_execution

    def seal(*args, **kwargs):
        receipt = original(*args, **kwargs)
        if boundary == 'sealed':
            stop()
        return receipt

    finish = ErasureAuthority.complete_request

    def complete(*args, **kwargs):
        if boundary == 'erased':
            stop()
        receipt = finish(*args, **kwargs)
        if boundary == 'completed':
            stop()
        return receipt

    with (cli_operation('memory export'), patch.object(ErasureAuthority, 'begin_execution', seal),
          patch.object(ErasureAuthority, 'complete_request', complete)):
        export_memories(load_config(), folder=Path(folder), approve=lambda _: False, approve_forget=lambda _: True,
                        progress=report, show_code=lambda *_: None)


@pytest.mark.parametrize('boundary', ['answered', 'sealed', 'erased', 'completed'])
def test_interrupted_early_forget_keeps_its_exact_durable_boundary(homes, boundary):
    import subprocess
    import sys

    from daecore.config import load_config
    from daecore.memory.store import MemoryStore

    doomed, kept = homes.seed_source(imported=False, owned=2)['records']
    homes.schedule_source_forget(doomed.id)
    child = subprocess.run([sys.executable, '-c',
                            'import sys; from tests.transfer.test_export import interrupt_forget_export; '
                            'interrupt_forget_export(*sys.argv[1:])', str(homes.exchange), boundary],
                           env=homes.env_for(homes.source, homes.source_user), capture_output=True, timeout=60)
    assert child.returncode == 97, child.stderr
    (request,), generation, count = _forget_state(homes)
    assert not list(homes.exchange.glob('*.daecore'))
    assert request.status == {'answered': 'pending', 'sealed': 'executing',
                              'erased': 'executing', 'completed': 'completed'}[boundary]
    assert generation == (boundary != 'answered') and count == generation * 2
    assert (request.early_approved_at is None) == (boundary == 'answered')
    records = homes.read_store(homes.source, homes.source_user)['records']
    assert (doomed.id in records) == (boundary in {'answered', 'sealed'})
    if boundary in {'answered', 'erased'}:
        # An ordinary live open respects an unsealed deadline, and resumes a sealed
        # operation even if its original deadline is still in the future.
        with homes.as_source():
            MemoryStore(load_config(), create=False).close()
        assert _forget_state(homes)[0][0].status == ('pending' if boundary == 'answered' else 'completed')
    prompts = []
    result, _ = homes.export(approve_forget=lambda r: prompts.append(r.status) or True)
    assert result.ok, result.detail
    assert prompts == {'answered': ['pending'], 'sealed': ['executing'], 'erased': [], 'completed': []}[boundary]
    assert set(homes.read_store(homes.source, homes.source_user)['records']) == {kept.id}
    assert _forget_state(homes)[1:] == (1, 2)


@pytest.mark.parametrize('accept_all', [False, True])
def test_export_asks_about_each_forget_before_starting_any(homes, accept_all):
    records = homes.seed_source(imported=False, owned=3)['records']
    ids = [homes.schedule_source_forget(r.id) for r in records[:2]]
    before = _forget_state(homes)
    offers = []

    def answer(request):
        assert _forget_state(homes) == before
        offers.append(request.request_id)
        return accept_all or len(offers) == 1

    steps = []
    result, code = homes.export(approve_forget=answer, progress=lambda label, position: steps.append((label, position)))
    assert offers == ids
    assert [p for label, p in steps if label == 'Running forget requests'] == (
        [(0, 2), (1, 2), (2, 2)] if accept_all else []
    )
    if not accept_all:
        assert result.refusal_code == 'source_erasure_pending'
        assert code is None and not list(homes.exchange.iterdir())
        assert _forget_state(homes) == before
        return
    assert result.ok, result.detail
    assert result.offered_counts['records'] == 1
    receipts, generation, markers = _forget_state(homes)
    assert generation == 2 and markers == 4
    for prior, receipt in zip(before[0], receipts, strict=True):
        assert receipt.execute_after == prior.execute_after
        assert receipt.status == 'completed'
        assert receipt.created_at <= receipt.early_approved_at <= receipt.started_at < receipt.execute_after
    homes.prepare_destination()
    added = homes.import_file(result.path, code)
    assert added.ok, added.detail
    assert set(homes.read_store(homes.destination, DESTINATION_USER)['records']) == {records[2].id}


def test_new_forget_during_prompt_invalidates_all_answers(homes):
    records = homes.seed_source(imported=False, owned=2)['records']
    homes.schedule_source_forget(records[0].id)

    def answer(request):
        homes.schedule_source_forget(records[1].id)
        return True

    result, code = homes.export(approve_forget=answer)
    assert result.refusal_code == 'source_erasure_pending' and code is None
    requests, generation, markers = _forget_state(homes)
    assert len(requests) == 2 and all(r.status == 'pending' for r in requests)
    assert generation == markers == 0


def test_export_needs_its_key_before_offering_to_shorten_a_forget(homes, monkeypatch):
    from daecore.security import key_material

    record, = homes.seed_source(imported=False, owned=1)['records']
    homes.schedule_source_forget(record.id)
    before = _forget_state(homes)

    def unavailable(**kwargs):
        raise key_material.KeyMaterialUnavailableError('key unavailable')

    with monkeypatch.context() as patch:
        patch.setattr(key_material, 'resolve_master', unavailable)
        result, code = homes.export(approve_forget=lambda _: pytest.fail('asked before key resolution'))
    assert result.refusal_code == 'key_material_unavailable' and code is None
    assert _forget_state(homes) == before


def test_undo_during_the_offer_wins_and_requires_a_fresh_export(homes):
    from daecore.config import load_config
    from daecore.memory.forget import undo_forget
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    record, = homes.seed_source(imported=False, owned=1)['records']
    request_id = homes.schedule_source_forget(record.id)

    def answer(request):
        with operation_scope('daecore.cli.forget.undo', initiator=Initiator.CLI):
            undo_forget(load_config(), request.request_id)
        return True

    result, code = homes.export(approve_forget=answer)
    assert result.refusal_code == 'source_erasure_pending' and code is None
    assert 'changed during approval' in result.detail
    (receipt,), generation, markers = _forget_state(homes)
    assert receipt.request_id == request_id and receipt.status == 'undone'
    assert receipt.early_approved_at is None and generation == markers == 0
    result, _ = homes.export(approve_forget=lambda _: pytest.fail('an undone request was offered'))
    assert result.ok and result.offered_counts['records'] == 1


@pytest.mark.parametrize('later_forget', [False, True])
def test_finishing_a_forget_precedes_the_export_decision(homes, later_forget):
    doomed, kept = homes.seed_source(imported=False, owned=2)['records']
    initial = homes.schedule_source_forget(doomed.id)
    shown = []

    def approve_file(preview):
        assert preview.manifest.counts['records'] == 1
        if later_forget:
            homes.schedule_source_forget(kept.id)
        return later_forget

    result, code = homes.export(approve_forget=lambda r: shown.append(r.request_id) or True, approve=approve_file)
    assert result.refusal_code == ('source_erasure_pending' if later_forget else 'declined')
    assert code is None and not list(homes.exchange.glob('*.daecore'))
    requests, generation, markers = _forget_state(homes)
    assert shown == [initial] and generation == 1 and markers == 2
    assert [r.status for r in requests] == (['completed', 'pending'] if later_forget else ['completed'])
    assert set(homes.read_store(homes.source, homes.source_user)['records']) == {kept.id}


def test_running_a_forget_applies_older_sealed_exclusions_before_advancing_the_store(homes):
    older, scheduled, kept = homes.seed_source(imported=False, owned=3)['records']
    homes.schedule_source_forget(scheduled.id)
    homes.seal_source_erasure(older.id, older.incarnation_id)
    assert older.id in homes.read_store(homes.source, homes.source_user)['records']
    outcome, _ = homes.export(approve_forget=lambda _: True)
    assert outcome.ok, outcome.detail
    assert outcome.offered_counts['records'] == 1
    assert set(homes.read_store(homes.source, homes.source_user)['records']) == {kept.id}


@pytest.mark.parametrize('scope', ['user', 'project'])
@pytest.mark.parametrize('at_prompt', [False, True])
def test_disabled_device_cannot_end_a_forget_window(homes, scope, at_prompt):
    from pathlib import Path

    from daecore.enablement import sentinel_path

    record, = homes.seed_source(imported=False, owned=1)['records']
    homes.schedule_source_forget(record.id)
    before = _forget_state(homes)
    with homes.as_source():
        sentinel = sentinel_path(scope, Path.cwd())
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    if not at_prompt:
        sentinel.write_text('{}')
    asked = []

    def answer(request):
        asked.append(request.request_id)
        sentinel.write_text('{}')
        return True

    result, code = homes.export(approve_forget=answer)
    assert result.refusal_code == 'source_erasure_pending' and code is None
    assert len(asked) == int(at_prompt)
    assert _forget_state(homes) == before


@pytest.mark.parametrize('unreadable', ['project', 'user'])
def test_unreadable_enablement_at_admission_preserves_the_undo_window(homes, monkeypatch, unreadable):
    from daecore import enablement

    record, = homes.seed_source(imported=False, owned=1)['records']
    homes.schedule_source_forget(record.id)
    before = _forget_state(homes)
    probe = enablement.sentinel_state

    def answer(request):
        def read(*, scope, project_root=None):
            return 'indeterminate' if scope == unreadable else probe(scope=scope, project_root=project_root)
        monkeypatch.setattr(enablement, 'sentinel_state', read)
        return True

    result, code = homes.export(approve_forget=answer)
    assert result.refusal_code == 'source_erasure_pending' and code is None
    assert _forget_state(homes) == before


def test_successful_export_leaves_only_the_file_and_allows_relocation(homes):
    from daecore.operation_files import observation
    from daecore.operation_files.work_area import WorkArea

    homes.seed_source()
    exported, _ = homes.export()

    assert exported.ok, exported.detail
    assert list(homes.exchange.iterdir()) == [exported.path]
    assert exported.path.is_file()
    assert WorkArea(homes.source).external_areas() == ()
    observation.require_no_work(homes.source)


def test_source_staging_io_failure_is_a_typed_refusal(homes, monkeypatch) -> None:
    homes.seed_source()

    def _disk_full(_self, _kind, **_fields):
        raise OSError('simulated staging write failure')

    monkeypatch.setattr(
        'daecore.transfer.snapshot.ExportStaging.append_member',
        _disk_full,
    )
    outcome, code = homes.export()
    assert code is None
    assert outcome.ok is False
    assert outcome.refusal_code == 'source_not_ready'
    assert '(system error)' in outcome.detail
    assert outcome.recovery_command == 'daecore doctor -v'
    assert (not homes.source_staging_paths())


def test_forget_ordered_during_approval_prevents_file_publication(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    doomed = seeded['records'][0].id

    def approve(_preview):
        homes.schedule_source_forget(doomed)
        return True

    exported, code = homes.export(approve=approve)
    assert exported.refusal_code == 'source_erasure_pending'
    assert exported.recovery_command == 'daecore forget status'
    assert code is None and not list(homes.exchange.glob('*.daecore'))
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False


def test_decline_discards_staging_without_writing_a_file(homes):
    homes.seed_source()
    previews = []
    exported, code = homes.export(approve=lambda preview: previews.append(preview) or False)
    preview, = previews
    assert preview.converted_kinds == ('codex',)
    assert preview.manifest.counts['records'] > 0
    assert exported.refusal_code == 'declined' and code is None
    assert not list(homes.exchange.iterdir())
    assert not homes.source_staging_paths()


def test_export_uses_production_derivation_cost_by_default(homes):
    from daecore.config import load_config
    from daecore.transfer.export import export_memories
    from daecore.transfer.export_file import DEFAULT_KDF_COST, read_header
    from tests.transfer._harness import cli_operation

    homes.seed_source(imported=False)
    with homes.as_source(), cli_operation('memory export'):
        result = export_memories(load_config(), folder=homes.exchange, approve=lambda _: True, show_code=lambda *_: None)
    assert result.ok, result.detail
    with result.path.open('rb') as stream:
        assert read_header(stream).cost == DEFAULT_KDF_COST


def test_a_forget_during_file_writing_prevents_final_publication(homes, monkeypatch):
    from daecore.transfer.export_file import ExportFileWriter

    record = homes.seed_source()['records'][0]
    write_chunk = ExportFileWriter.write
    checks = []
    def schedule_during_write(writer, data):
        write_chunk(writer, data)
        if not checks:
            checks.append(homes.schedule_source_forget(record.id))

    monkeypatch.setattr(ExportFileWriter, 'write', schedule_during_write)
    outcome, code = homes.export()
    assert len(checks) == 1
    assert outcome.refusal_code == 'source_erasure_pending'
    assert code is None and not list(homes.exchange.glob('*.daecore'))
    assert not homes.source_staging_paths()


def test_a_completed_forget_invalidates_staged_native_memory(homes):
    seeded = homes.seed_source()
    identity = homes.converted_id(seeded['native_contents'][0])

    def approve(preview):
        assert preview.manifest.counts['converted_native_records'] == 1
        homes.seal_source_erasure(identity, 'f' * 64)
        homes.converge_source_erasure()
        return True

    result, code = homes.export(approve=approve)
    assert result.refusal_code == 'source_erasure_pending'
    assert code is None and not list(homes.exchange.glob('*.daecore'))


def test_file_publication_checks_erasure_once_after_all_output(homes, monkeypatch):
    from daecore.transfer import snapshot

    homes.seed_source()
    prove = snapshot.refuse_erasure_after_snapshot
    calls = []
    def observe(*args, **options):
        calls.append(True)
        return prove(*args, **options)
    monkeypatch.setattr(snapshot, 'refuse_erasure_after_snapshot', observe)
    exported, _ = homes.export()
    assert exported.ok and calls == [True]


def test_changes_after_staging_do_not_change_the_file_members(homes):
    from contextlib import closing

    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from tests.transfer._harness import canonical_mutation

    seeded = homes.seed_source()
    homes.prepare_destination()
    previews = []
    later = []

    def approve(preview):
        assert not list(homes.exchange.iterdir())
        previews.append(preview)
        with canonical_mutation(), closing(MemoryStore(load_config())) as store:
            later.append(store.remember('Written while deciding whether to export.').record.id)
        return True

    exported, code = homes.export(approve=approve)
    assert exported.ok and len(previews) == 1
    added = homes.import_file(exported.path, code)
    assert added.verified and added.offered_counts == previews[0].manifest.counts
    records = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert sorted(records) == homes.destination_record_ids(seeded) and later[0] not in records


def test_an_invalid_destination_is_refused_before_reading_the_store(homes, monkeypatch):
    from daecore.config import load_config
    from daecore.transfer import snapshot
    from daecore.transfer.export import export_memories
    from tests.transfer._harness import cli_operation

    def unexpected(*args, **kwargs):
        raise AssertionError('source capture preceded destination preflight')

    monkeypatch.setattr(snapshot, 'capture_source_snapshot', unexpected)
    with homes.as_source(), cli_operation('memory export'):
        for folder in (homes.source, homes.exchange / 'absent'):
            refused = export_memories(load_config(), folder=folder, approve=unexpected,
                                      approve_forget=unexpected, show_code=unexpected)
            assert refused.refusal_code == 'export_folder_invalid'
    assert not homes.source_staging_paths()


def test_next_export_collects_an_interrupted_stream_in_its_destination_folder(homes):
    import subprocess
    import sys

    from daecore.operation_files.work_area import WorkArea
    from tests.transfer._harness import ROOT, SOURCE_USER

    homes.seed_source()
    # Die with the leased stream open, before assigning a final name.
    program = """
import os, sys
from pathlib import Path
from daecore.operation_files import publication
from daecore.operation_files.work_area import WorkArea
from daecore.transfer.export_file import ExportCode, ExportFileWriter, KdfCost
home, folder = map(Path, sys.argv[1:])
area = WorkArea.for_publication(home, folder / 'move.daecore', in_destination=True)
with publication.staged_file(area) as staged:
    writer = ExportFileWriter(staged.handle, ExportCode.generate(), cost=KdfCost(64, 1, 1), chunk_bytes=1024)
    writer.write(b'x' * 2048)
    staged.handle.flush()
    os._exit(71)
"""
    child = subprocess.run([sys.executable, '-c', program, str(homes.source), str(homes.exchange)],
                           env=homes.env_for(homes.source, SOURCE_USER), cwd=ROOT, timeout=30)
    assert child.returncode == 71
    area = WorkArea.for_publication(homes.source, homes.exchange / 'move.daecore', in_destination=True)
    orphan, = area.root.glob('atomic-file-*.tmp')
    assert orphan.stat().st_size and not list(homes.exchange.glob('*.daecore'))
    exported, _ = homes.export()
    assert exported.ok and exported.path.parent == homes.exchange
    assert not orphan.exists()


@pytest.mark.parametrize('change', ['none', 'replacement', 'timestamp'])
def test_failed_code_display_withdraws_only_this_export(homes, change):
    import os

    from daecore.config import load_config
    from daecore.transfer.export import export_memories
    from daecore.transfer.export_file import KdfCost
    from tests.transfer._harness import cli_operation

    homes.seed_source()
    first, _ = homes.export()
    assert first.ok
    original = first.path.read_bytes()
    visible = []

    def display(code, outcome):
        new, = set(homes.exchange.glob('*.daecore')) - {first.path}
        visible.append((new, new.read_bytes()))
        if change == 'replacement':
            replacement = homes.exchange / 'replacement'
            replacement.write_bytes(b'a different file')
            replacement.replace(new)
        elif change == 'timestamp':
            info = new.stat()
            os.utime(new, ns=(info.st_atime_ns, info.st_mtime_ns + 10_000_000_000))
        raise BrokenPipeError(code.reveal())

    with homes.as_source(), cli_operation('memory export'):
        outcome = export_memories(load_config(), folder=homes.exchange, approve=lambda _: True,
                                  show_code=display, kdf_cost=KdfCost(64, 1, 1))
    assert outcome.refusal_code == 'code_display_failed' and not outcome.ok
    reason = 'The terminal could not show the code (connection lost).'
    assert first.path.read_bytes() == original
    (path, encrypted), = visible
    if change == 'none':
        assert outcome.path is None
        assert outcome.detail == f'{reason} No export file was saved.'
        assert not path.exists()
    else:
        assert outcome.path == path
        assert outcome.detail == f'{reason} The file changed or moved. Check {path} and export again.'
        assert path.read_bytes() == (b'a different file' if change == 'replacement' else encrypted)
    assert not list(homes.exchange.rglob('.withdrawn'))
