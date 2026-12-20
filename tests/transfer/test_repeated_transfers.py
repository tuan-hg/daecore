"""Fresh snapshots and exact retries between independently evolving stores."""
from tests.transfer._harness import DESTINATION_USER, TransferHomes


def devices(tmp_path):
    desktop = TransferHomes(tmp_path / 'out', source_user=DESTINATION_USER)
    laptop = TransferHomes(tmp_path / 'back', source_user=DESTINATION_USER)
    laptop.source, laptop.destination = desktop.destination, desktop.source
    laptop.source_codex_root, laptop.destination_codex_root = desktop.destination_codex_root, desktop.source_codex_root
    desktop.prepare_destination()
    laptop.prepare_destination()
    return desktop, laptop


def send(device, *, new, existing, **options):
    exported, code = device.export()
    assert exported.ok, exported.detail
    outcome = device.import_file(exported.path, code, **options)
    assert outcome.ok and outcome.verified, outcome.to_dict()
    assert (outcome.counts['records'], outcome.already_here, outcome.skipped_records) == (new, existing, 0)
    return exported, code


def records(device):
    return device.read_store(device.source, device.source_user)['records']


def test_a_new_snapshot_each_way_carries_only_the_other_devices_new_work(tmp_path):
    desktop, laptop = devices(tmp_path)
    shared = desktop.remember_on_source('We release on a Monday.')
    first, code = send(desktop, new=1, existing=0)
    left = desktop.remember_on_source('Desktop work captured separately.')
    right = laptop.remember_on_source('Laptop work captured separately.')
    before = desktop.store_sha256(laptop.source)
    retry = desktop.import_file(first.path, code)
    assert retry.verified and retry.counts['records'] == 0
    assert desktop.store_sha256(laptop.source) == before
    assert set(records(laptop)) == {shared, right}
    second, _ = send(desktop, new=1, existing=1)
    assert second.export_id != first.export_id
    assert set(records(laptop)) == {shared, left, right}
    send(laptop, new=1, existing=2)
    assert set(records(desktop)) == {shared, left, right}


def test_independent_replacements_are_both_current_by_default(tmp_path):
    desktop, laptop = devices(tmp_path)
    shared = desktop.remember_on_source('Release on Monday.')
    send(desktop, new=1, existing=0)
    left = desktop.supersede_on_source(shared, 'Release on Wednesday.')
    right = laptop.supersede_on_source(shared, 'Release on Friday.')
    other = desktop.remember_on_source('Keep an unrelated desktop update.')
    send(desktop, new=2, existing=1)
    after = records(laptop)
    assert set(after) == {shared, left, right, other}
    assert after[shared].superseded_by == right
    assert all(not after[k].invalid_at and not after[k].superseded_by for k in (left, right))
    assert records(desktop)[shared].superseded_by == left
