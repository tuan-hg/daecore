"""Publication keeps canonical dates while a clock refusal can render locally."""
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from daecore import time_utils
from daecore.local_zone import tzinfo_zone
from daecore.transfer import publish
from daecore.transfer.contracts import ChunkEntry, TransferManifest, sha256_hex
from daecore.transfer.members import MEMBER_EVENT, MEMBER_RECORD, encode_member
from daecore.transfer.publication import SourceClockSkewRefusal
from daecore.transfer.wire import refusal_frame_fields
from tests._helpers.records import make_created_event, make_record


def test_publication_clock_check_retains_the_instants_for_display(monkeypatch, tmp_path):
    from daecore.daemon import fence
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION
    from daecore.workspace import registry

    now = datetime(2026, 10, 22, 2, 52, tzinfo=UTC)
    written = now + timedelta(days=2)
    record = make_record('A future-dated statement.', created_at=written, updated_at=written)
    event = make_created_event(record.id, at=written)
    body = encode_member(MEMBER_RECORD, record.to_dict()) + encode_member(MEMBER_EVENT, event.to_dict())
    manifest = TransferManifest(
        'a' * 64, 'b' * 64, MEMORY_SCHEMA_VERSION, ENCRYPTED_SCHEMA_VERSION,
        dict(records=1, preserved_records=1, converted_native_records=0, combined_native_duplicates=0,
             events=1, exclusion_families=0, exclusion_markers=0, cancellations=0),
        (ChunkEntry(0, len(body), sha256_hex(body)),), sha256_hex(body),
    )
    state = SimpleNamespace(
        bound_manifest=lambda: (manifest, manifest.digest()),
        request=lambda: SimpleNamespace(request_id=manifest.request_id),
        iter_chunks=lambda: iter([(0, sha256_hex(body), body)]),
    )
    reopened = []

    class Fence(AbstractContextManager):
        manifest = SimpleNamespace(phase=MaintenancePhase.FENCED)

        def __exit__(self, *_args):
            return False

        def verify_current_and_reopen(self, *, evidence):
            reopened.append(evidence['outcome'])

    # The publication's preflight is real; no daemon is fenced for this presentation test.
    monkeypatch.setattr(fence, 'enter_offline_maintenance', lambda *_a, **_k: Fence())
    monkeypatch.setattr(publish, 'utc_now', lambda: now)
    monkeypatch.setattr(registry, 'load_registry', lambda: registry.Registry((
        registry.WorkspaceEntry('ws-test', 'test', str(tmp_path)),
    )))
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    config = SimpleNamespace(memory_root=home / 'memory', repo_root=tmp_path)
    with pytest.raises(SourceClockSkewRefusal) as caught:
        publish.publish_received_transfer(config, state=state, master_key=b'k' * 32)
    refusal = caught.value
    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    assert '2026-10-23T21:52:00-05:00' in refusal.describe(local.show)
    assert '2026-10-21T21:52:00-05:00' in refusal.describe(local.show)
    assert '2026-10-24T02:52:00Z' in refusal_frame_fields(refusal)['reason']
    assert (refusal.horizon, refusal.now) == (written, now)
    assert reopened == ['preflight-refused']
    assert not (home / 'projects' / 'default' / 'store.enc').exists()
