"""Operator approval and final publication of a saved-memory file."""
import pytest

from tests.transfer._harness import DESTINATION_USER


def test_successful_export_leaves_only_the_file_and_allows_relocation(homes):
    from daecore.operation_files import WorkArea

    homes.seed_source()
    exported, _ = homes.export()

    assert exported.ok, exported.detail
    assert list(homes.exchange.iterdir()) == [exported.path]
    assert exported.path.is_file()
    work = WorkArea(homes.source)
    assert work.publication_areas() == ()
    work.require_relocation_ready()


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
            refused = export_memories(load_config(), folder=folder, approve=unexpected, show_code=unexpected)
            assert refused.refusal_code == 'export_folder_invalid'
    assert not homes.source_staging_paths()


def test_next_export_collects_an_interrupted_stream_in_its_destination_folder(homes):
    import subprocess
    import sys

    from daecore.operation_files import WorkArea
    from tests.transfer._harness import ROOT, SOURCE_USER

    homes.seed_source()
    # Die with the leased stream open, before assigning a final name.
    program = """
import os, sys
from pathlib import Path
from daecore.operation_files import WorkArea
from daecore.transfer.export_file import ExportCode, ExportFileWriter, KdfCost
home, folder = map(Path, sys.argv[1:])
area = WorkArea.for_publication(home, folder / 'move.daecore', in_destination=True)
with area.atomic_file() as staged:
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

@pytest.mark.parametrize('replaced', [False, True])
def test_failed_code_display_withdraws_only_this_export(homes, replaced):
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
        visible.append(new)
        if replaced:
            replacement = homes.exchange / 'replacement'
            replacement.write_bytes(b'a different file')
            replacement.replace(new)
        raise BrokenPipeError(code.reveal())

    with homes.as_source(), cli_operation('memory export'):
        outcome = export_memories(load_config(), folder=homes.exchange, approve=lambda _: True,
                                  show_code=display, kdf_cost=KdfCost(64, 1, 1))
    assert outcome.refusal_code == 'code_display_failed' and outcome.path is None
    assert outcome.detail == 'The terminal could not show the code (connection lost). No export file was saved.'
    assert first.path.read_bytes() == original
    if replaced:
        assert visible[0].read_bytes() == b'a different file'
    else:
        assert not visible[0].exists()
    assert not list(homes.exchange.rglob('withdrawn-*'))
