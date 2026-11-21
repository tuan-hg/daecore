"""Prepare an export from one read transaction on this device's memory store.

Eligible agent memories become saved memories in encrypted staging. There,
memories with the same saved identity are combined, their references are
rewritten, and the ordered member lines are checked and hashed for the manifest.
An enabled installation may finish an interrupted correction undo before the
read transaction begins.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from daecore import disk_capacity, file_probe, term
from daecore.memory.records.correction_history.undone_effects import UndoneEffects
from daecore.transfer.citations import CitationConversion, OwnedCopy
from daecore.transfer.contracts import (
    DISK_SAFETY_MARGIN_BYTES,
    MAX_TOTAL_BYTES,
    TransferRefusal,
)
from daecore.transfer.convert import (
    NativeTarget,
    absorbed_native_event,
    build_converted_record,
    converted_creation_event,
    lifecycle_input_event_types,
    merge_native_into_owned,
    native_target_id,
    owned_event_metadata,
    sort_key,
)
from daecore.transfer.event_policy import owned_event_transfers, require_local_native_event
from daecore.transfer.members import (
    MEMBER_CORRECTION,
    MEMBER_EVENT,
    MEMBER_RECORD,
    REPAIR_DOCTOR,
    REPAIR_SOURCES,
    MemberValidator,
    carried_correction,
    decode_member,
    encode_member,
    rewrite_event_references,
    rewrite_record_references,
)
from daecore.workspace.project_links import ProjectView

_STAGING_DDL = (
    'CREATE TABLE IF NOT EXISTS members ('
    'seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, target_id TEXT NOT NULL, '
    'source_key TEXT NOT NULL, sort_key TEXT NOT NULL, line BLOB NOT NULL)',
    'CREATE INDEX IF NOT EXISTS members_by_group ON members (kind, target_id)',
    'CREATE INDEX IF NOT EXISTS members_by_order ON members (kind, sort_key, target_id, seq)',
    'CREATE TABLE final_members (line BLOB NOT NULL)',
)

# A native record may travel only while its source family is a live consent
# unit on this machine. A family mid-disconnect is a decision in progress, and
# converting its records would carry away memory the operator is removing.
_TRANSFERABLE_FAMILY_LIFECYCLES = frozenset({'current', 'pending'})


class ExportStaging:
    """Encrypted, bounded staging for serialized members and final member lines."""

    def __init__(self, path: Path, key: bytes) -> None:
        from daecore.storage.database import open_encrypted_db

        self.path = Path(path)
        self._conn = open_encrypted_db(self.path, key)
        try:
            for statement in _STAGING_DDL:
                self._conn.execute(statement)
            self.citations = CitationConversion(self._conn)
            self._conn.commit()
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup_failure:  # noqa: BLE001 - the original failure is raised with this one noted
                exc.add_note(f'staging setup cleanup failed ({term.error_kind(cleanup_failure)})')
            raise

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def append_member(
        self,
        kind: str,
        *,
        target_id: str,
        source_key: str,
        key: str,
        line: bytes,
    ) -> None:
        self._conn.execute(
            'INSERT INTO members(kind, target_id, source_key, sort_key, line) '
            'VALUES (?,?,?,?,?)',
            (kind, target_id, source_key, key, line),
        )

    def align_record_groups(self) -> None:
        """Order each identity natives fold onto by its canonical record.

        An owned record with that identity orders the group by its own
        creation instant; otherwise the earliest native does. Groups without
        a native member are untouched, so an all-owned store pays for one
        statement that matches nothing.
        """
        self._conn.execute(
            'UPDATE members SET sort_key = COALESCE('
            '  (SELECT peer.sort_key FROM members AS peer'
            '   WHERE peer.kind = members.kind AND peer.target_id = members.target_id'
            '   AND peer.source_key = peer.target_id),'
            '  (SELECT MIN(peer.sort_key) FROM members AS peer'
            '   WHERE peer.kind = members.kind AND peer.target_id = members.target_id)'
            ') WHERE kind = ? AND target_id IN ('
            '  SELECT target_id FROM members WHERE kind = ? AND source_key != target_id)',
            (MEMBER_RECORD, MEMBER_RECORD),
        )

    def iter_owned_target_ids(self) -> Iterator[str]:
        """Stream the identities the source already owns, in one scan.

        A record staged under its own identity is one the source owned; a
        native record was staged under the identity its body derives. The
        caller tests each against the identities natives resolved to, so
        nothing is materialized and no lookup runs per identity.
        """
        cursor = self._conn.execute(
            'SELECT target_id FROM members WHERE kind = ? AND source_key = target_id',
            (MEMBER_RECORD,),
        )
        while True:
            row = cursor.fetchone()
            if row is None:
                return
            yield str(row[0])

    def commit(self) -> None:
        self._conn.commit()

    def iter_groups(self, kind: str) -> Iterator[list[tuple[str, dict[str, Any]]]]:
        """Stream one ordered scan, yielding the members of each identity."""
        cursor = self._conn.execute(
            'SELECT target_id, source_key, line FROM members WHERE kind = ? '
            'ORDER BY sort_key, target_id, seq',
            (kind,),
        )
        current: str | None = None
        group: list[tuple[str, dict[str, Any]]] = []
        while True:
            row = cursor.fetchone()
            if row is None:
                break
            target_id = str(row[0])
            if target_id != current and group:
                yield group
                group = []
            current = target_id
            group.append((str(row[1]), decode_member(bytes(row[2]))[1]))
        if group:
            yield group

    def iter_events(
        self, event_types: frozenset[str], *, target_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Decode only requested event types, using the target index when scoped."""
        if not event_types:
            return
        conditions = ['kind = ?']
        parameters: list[Any] = [MEMBER_EVENT]
        if target_id is not None:
            conditions.append('target_id = ?')
            parameters.append(target_id)
        conditions.append(
            "json_extract(CAST(line AS TEXT), '$.event.event_type') IN ("
            + ','.join('?' for _ in event_types) + ')'
        )
        parameters.extend(sorted(event_types))
        index = 'members_by_group' if target_id is not None else 'members_by_order'
        cursor = self._conn.execute(
            f'SELECT line FROM members INDEXED BY {index} WHERE ' + ' AND '.join(conditions)
            + ' ORDER BY sort_key, target_id, seq', parameters,
        )
        try:
            for row in cursor:
                yield decode_member(bytes(row[0]))[1]
        finally:
            cursor.close()

    def append_line(self, line: bytes) -> None:
        self._conn.execute('INSERT INTO final_members VALUES (?)', (line,))

    def discard_members(self) -> None:
        self._conn.execute('DELETE FROM members')
        self.citations.discard()
        self._conn.commit()

    def member_lines(self) -> Iterator[bytes]:
        for (line,) in self._conn.execute('SELECT line FROM final_members ORDER BY rowid'):
            yield line


def _staging_refusal(exc: BaseException) -> TransferRefusal | None:
    """Translate only expected filesystem/database staging failures."""
    from daecore.storage.database import EncryptedDbUnavailable
    from daecore.storage.index.connections import is_database_error

    if isinstance(exc, OSError | EncryptedDbUnavailable) or is_database_error(exc):
        return TransferRefusal(
            'source_not_ready',
            f'the encrypted snapshot on this device could not be read or staged '
            f'({term.error_kind(exc)})',
            repair=REPAIR_DOCTOR,
        )
    return None


@dataclass(frozen=True)
class SourceSnapshot:
    export_id: str
    created_at: datetime
    counts: dict[str, int]
    payload_sha256: str
    total_bytes: int
    staging: ExportStaging
    incarnations: dict[str, str]
    withheld_native_records: int
    """Native records kept back because this device permanently forgot that memory."""
    project_view: ProjectView
    project_ids: frozenset[str]
    converted_kinds: tuple[str, ...] = ()
    native_identities: frozenset[str] = frozenset()
    erasure_generation: int = 0
    source_store_present: bool = True

    def member_lines(self) -> Iterator[bytes]:
        """Read the validated member stream in its original order."""
        return self.staging.member_lines()


@dataclass
class _Conversion:
    """Everything pass one decided, before anything is packed.

    Only native memory needs a decision, so only native identities are held
    here; an installation with no native memory carries an empty mapping and
    pass two publishes every row unchanged.
    """

    mapping: dict[str, str]
    natives: dict[str, NativeTarget]
    withheld: set[str]
    # Every owned record by incarnation: the source identity a converted
    # citation edge, active or historical, is derived from.
    citing_incarnations: dict[str, str] = field(default_factory=dict)

    def offered_targets(self) -> Iterator[NativeTarget]:
        return (
            native for target_id, native in self.natives.items()
            if target_id not in self.withheld
        )

    @property
    def converted_native_records(self) -> int:
        """Native records that become owned memory or fold into it."""
        return sum(native.count for native in self.offered_targets())

    @property
    def minted_records(self) -> int:
        """Owned identities that exist only because native memory converted."""
        return sum(1 for native in self.offered_targets() if not native.owned_canonical)

    @property
    def withheld_native_records(self) -> int:
        return sum(self.natives[target_id].count for target_id in self.withheld)


REPAIR_FORGET_STATUS = 'daecore forget status'


def _refuse_scheduled_erasure(config: Any) -> None:
    """Refuse export while a forget request is scheduled or executing."""
    from daecore.memory.canonical.erasure_ledger import ErasureAuthorityError
    from daecore.memory.erasure_selection import ForgetError
    from daecore.memory.forget import unresolved_forget_requests

    try:
        unresolved = unresolved_forget_requests(config)
    except (ErasureAuthorityError, ForgetError) as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'this device’s forget decisions cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    if unresolved:
        raise pending_forget_refusal(len(unresolved))


def pending_forget_refusal(count: int) -> TransferRefusal:
    if not count:
        return TransferRefusal('source_erasure_pending', 'forget requests changed during approval. '
                               'Run `daecore memory export` again', repair=REPAIR_FORGET_STATUS)
    return TransferRefusal(
        'source_erasure_pending',
        f'this device has {term.count(count, "unfinished forget request")}. '
        'Once all requests have run or been undone, run `daecore memory export` again',
        repair=REPAIR_FORGET_STATUS,
    )


def _refuse_unapplied_erasure(config: Any, store: Any) -> None:
    """Sealed markers the store has not applied yet would travel as live rows."""
    from daecore.memory.erasure_selection import ForgetError
    from daecore.memory.forget import erasure_convergence_required

    try:
        owed = erasure_convergence_required(config, store=store)
    except ForgetError as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'this device’s forget decisions cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    if owed:
        raise TransferRefusal(
            'source_erasure_pending',
            'permanent erasure markers have not been applied to this device’s memory store '
            'yet; open it normally (for example `daecore status`) so it converges, '
            'then run `daecore memory export` again',
            repair=REPAIR_FORGET_STATUS,
        )


def _complete_source_cancellations(config, master_key):
    """Finish admitted cancellations through normal active-store admission.

    Recovery-only homes may still export already-converged state. They cannot
    export an unresolved cancellation or silently authorize active writes.
    Scheduled privacy forgetting retains its separate wait/undo boundary.
    """

    from daecore.enablement import sentinel_state_any
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, daecore_home_for
    from daecore.memory.forget import erasure_convergence_required
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.security.key_material import derive_memory_key
    from daecore.storage.database import StoreFsUnsafeError

    with ErasureAuthority.open(daecore_home_for(config), master_key=master_key, read_only=True) as authority:
        if not authority.exclusions().cancellations:
            return
    try:
        with closing(MemoryStore(config, create=False, recovery_ro=True, encryption_key=derive_memory_key(master_key))) as observed:
            if not erasure_convergence_required(config, store=observed):
                return
        # Completing the undo opens the canonical store for writes.
        if sentinel_state_any(project_root=Path.cwd()) != 'enabled':
            raise TransferRefusal(
                'source_erasure_pending',
                'this device must apply pending forget or correction decisions before exporting. '
                'Check that Daecore is enabled, then export again',
                repair='daecore status',
            )
        with closing(MemoryStore(config, create=False)) as recovered:
            _refuse_unapplied_erasure(config, recovered)
    except (StoreFsUnsafeError, StoreNotProvisionedError) as exc:
        raise TransferRefusal('source_erasure_pending',
                              'this device cannot finish recovering an undone correction in its current home. '
                              'Restore the store to a supported local home and complete recovery before exporting',
                              repair=REPAIR_DOCTOR) from exc


def capture_source_snapshot(
    config: Any,
    *,
    export_id: str,
    created_at: datetime,
    staging_path: Path,
    transfer_key: bytes,
    master_key: bytes,
) -> SourceSnapshot:
    """Read one coherent snapshot into encrypted staging and describe it.

    Refuses, before any byte leaves the machine, when the store holds held or
    malformed rows, when a native record names a family that is missing,
    disconnecting, or disconnected, when a combined record cannot satisfy the
    current bounded contract, or when references do not close. Native
    memory whose owned identity this installation permanently forgot is kept
    back rather than converted, so a move never re-owns forgotten text.
    """
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.security.key_material import derive_memory_key

    _refuse_scheduled_erasure(config)
    _complete_source_cancellations(config, master_key)
    staging_path = Path(staging_path)
    if file_probe.path_exists(staging_path):
        raise TransferRefusal(
            'source_busy',
            'the export staging path on this device is already in use. Retry after the other export finishes',
        )
    _require_source_staging_space(config, staging_path.parent)
    try:
        staging = ExportStaging(staging_path, transfer_key)
    except Exception as exc:
        refusal = _staging_refusal(exc)
        if refusal is not None:
            raise refusal from exc
        raise
    try:
        conversion = _Conversion(mapping={}, natives={}, withheld=set())
        project_view = ProjectView(None)
        try:
            store = MemoryStore(config, create=False, recovery_ro=True, encryption_key=derive_memory_key(master_key))
        except StoreNotProvisionedError:
            store = None
        try:
            floor = store.database.erasure_generation_floor() if store is not None else 0
            admission = _source_erasure_admission(config, floor, master_key)
            if store is not None:
                _refuse_unapplied_erasure(config, store)
                conversion, project_view = _stage_body_members(store, staging, admission)
                # An erasure sealed while the snapshot was read would have
                # travelled as live rows; the read is one transaction, so a
                # second look after it closes the window.
                _refuse_unapplied_erasure(config, store)
                _refuse_scheduled_erasure(config)
            else:
                _source_consent()
        except MemoryStoreIntegrityError as exc:
            raise TransferRefusal(
                'source_state_inconsistent',
                f'the memory store on this device cannot be read completely: {exc}',
                repair=REPAIR_DOCTOR,
            ) from exc
        finally:
            if store is not None:
                store.close()
        if conversion.natives:
            staging.align_record_groups()
        staging.commit()

        validator = MemberValidator(export_id=export_id)
        payload_hash = hashlib.sha256()
        payload_bytes = 0
        with validator.checking(staging_path.parent):
            for kind, data in _published_members(staging, conversion, export_id=export_id, created_at=created_at):
                validator.observe(kind, data)
                line = encode_member(kind, data)
                payload_bytes += len(line)
                if payload_bytes > MAX_TOTAL_BYTES:
                    raise TransferRefusal('limit_exceeded', 'this device’s memory snapshot exceeds the total-byte limit')
                staging.append_line(line)
                payload_hash.update(line)
        staging.discard_members()
        counts = validator.published_counts()
        converted = conversion.converted_native_records
        minted = conversion.minted_records
        offered = {
            'records': counts['records'],
            'preserved_records': counts['records'] - minted,
            'converted_native_records': converted,
            'combined_native_duplicates': converted - minted,
            'events': counts['events'],
            'corrections': counts['corrections'],
        }
        validator.require_counts(offered)
        return SourceSnapshot(
            export_id=export_id,
            created_at=created_at,
            counts=offered,
            payload_sha256=payload_hash.hexdigest(),
            total_bytes=payload_bytes,
            staging=staging,
            incarnations=validator.incarnations,
            withheld_native_records=conversion.withheld_native_records,
            project_view=project_view,
            project_ids=frozenset(validator.project_ids),
            converted_kinds=tuple(sorted({kind for native in conversion.offered_targets() for kind in native.kinds})),
            native_identities=frozenset(target_id for target_id, native in conversion.natives.items()
                                        if not native.owned_canonical and target_id not in conversion.withheld),
            erasure_generation=admission.generation,
            source_store_present=store is not None,
        )
    except BaseException as exc:
        # The caller owns the scratch lifetime; this function owns only its
        # connection. Preserve the original failure if connection close fails.
        try:
            staging.close()
        except Exception as cleanup_failure:  # noqa: BLE001 - the original failure is raised with this one noted
            exc.add_note(f'closing the export snapshot failed ({term.error_kind(cleanup_failure)})')
        if isinstance(exc, RecursionError):
            raise TransferRefusal(
                'source_state_inconsistent',
                'a saved item on this device is nested too deeply for an export file',
                repair=REPAIR_DOCTOR,
            ) from exc
        if isinstance(exc, Exception):
            refusal = _staging_refusal(exc)
            if refusal is not None:
                raise refusal from exc
        raise


def _require_source_staging_space(config: Any, parent: Path) -> None:
    """Bound the temporary encrypted copy before reading the canonical store."""
    from daecore.artifact_cleanup import prepare_capacity
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.paths import home

    location = resolve_memory_store_location(config)

    def inspect():
        source_bytes = 0
        try:
            if file_probe.path_is_dir(location.store_dir):
                for candidate in file_probe.path_rglob(location.store_dir, '*'):
                    if file_probe.path_is_file(candidate):
                        source_bytes += candidate.stat().st_size
        except OSError as exc:
            raise TransferRefusal('source_not_ready',
                                  f'free space for encrypted staging on this device cannot be measured ({term.error_kind(exc)})',
                                  repair=REPAIR_DOCTOR) from exc
        # Serialized members and final member lines coexist in encrypted staging.
        needed = source_bytes * 3 + DISK_SAFETY_MARGIN_BYTES
        return disk_capacity.assess_capacity(((parent, needed),))

    result = prepare_capacity(home(), inspect=inspect, fits=lambda plan: plan.sufficient,
                              index_path=Path(config.index_path))
    capacity = result.after.shortfall
    if capacity is not None:
        raise TransferRefusal(
            'insufficient_space',
            f'this device needs {term.format_bytes(capacity.required_bytes)} free for encrypted staging and has '
            f'{term.format_bytes(capacity.free_bytes)}',
        )
    if not result.allowed:
        error = result.after.error
        raise TransferRefusal(
            'source_not_ready',
            ('free space for encrypted staging on this device cannot be measured'
             + (f' ({term.error_kind(error.cause)})' if error is not None else '')),
            repair=REPAIR_DOCTOR,
        ) from (error.cause if error is not None else None)


def refuse_erasure_after_snapshot(
    config: Any,
    snapshot: SourceSnapshot,
    *,
    master_key: bytes,
) -> None:
    """Refuse if source erasure authority advanced after staging.

    Check both owned incarnations and newly derived native identities before publishing the file.
    """
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.security.key_material import derive_memory_key

    _refuse_scheduled_erasure(config)
    try:
        store = MemoryStore(config, create=False, recovery_ro=True, encryption_key=derive_memory_key(master_key))
    except StoreNotProvisionedError as exc:
        if snapshot.source_store_present:
            raise TransferRefusal(
                'source_state_inconsistent',
                'the memory store on this device disappeared after its snapshot was prepared',
                repair=REPAIR_DOCTOR,
            ) from exc
        store = None
    try:
        floor = store.database.erasure_generation_floor() if store is not None else snapshot.erasure_generation
        admission = _source_erasure_admission(config, floor, master_key)
        refused = [
            record_id
            for record_id, incarnation_id in snapshot.incarnations.items()
            if admission.is_refused(record_id, incarnation_id)
        ]
        if (refused or admission.generation > floor or admission.generation != snapshot.erasure_generation
                or any(admission.is_identity_refused(identity) for identity in snapshot.native_identities)):
            raise TransferRefusal(
                'source_erasure_pending',
                'forget decisions on this device changed after the snapshot was prepared; '
                'run `daecore memory export` again',
                repair=REPAIR_FORGET_STATUS,
            )
    finally:
        if store is not None:
            store.close()


def _source_erasure_admission(config: Any, floor: int, master_key: bytes) -> Any:
    """This installation's permanent erasure authority, proven against its store."""
    from daecore.memory.canonical.erasure_ledger import (
        ErasureAuthorityError,
        daecore_home_for,
        erasure_admission,
    )

    try:
        return erasure_admission(
            daecore_home_for(config),
            generation_floor=floor,
            master_key=master_key,
        )
    except ErasureAuthorityError as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'this device’s forget decisions cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc


# ---------------------------------------------------------------------------
# Pass one: stage every row and decide what each native identity becomes
# ---------------------------------------------------------------------------


def _source_consent():
    from daecore.memory.consent import NativeConsentError, consent_state

    try:
        return consent_state()
    except NativeConsentError as exc:
        raise TransferRefusal(
            'source_state_inconsistent', f'agent memory connections on this device cannot be read: {exc}', repair=REPAIR_SOURCES,
        ) from exc


def _stage_body_members(
    store: Any,
    staging: ExportStaging,
    admission: Any,
) -> tuple[_Conversion, ProjectView]:
    from daecore.memory.mirrored_documents import MirroredFiles
    from daecore.memory.records.coordinates import Origin
    from daecore.workspace.registry import Registry, load_registry

    mapping: dict[str, str] = {}
    natives: dict[str, NativeTarget] = {}
    withheld: set[str] = set()
    citing_incarnations: dict[str, str] = {}
    note_files = MirroredFiles()
    admission_finalized = False

    def _finalize_native_admission() -> None:
        nonlocal admission_finalized
        if admission_finalized:
            return
        for owned_id in staging.iter_owned_target_ids():
            native = natives.get(owned_id)
            if native is not None:
                native.owned_canonical = True
        withheld.update(
            target_id for target_id, native in natives.items()
            if not native.owned_canonical and admission.is_identity_refused(target_id)
        )
        admission_finalized = True

    def retained(event):
        return event.record_id not in mapping and owned_event_transfers(event)

    registry = load_registry() or Registry()
    with closing(store.database.iter_transfer_snapshot(retained_event=retained, project_registry=registry)) as members:
        kind, metadata = next(members, (None, None))
        if kind != 'meta':
            raise TransferRefusal('source_state_inconsistent', 'this device’s memory snapshot has no opening metadata',
                                  repair=REPAIR_DOCTOR)
        # Read consent after the first store read pins the view containing these native records.
        ledger = _source_consent()
        project_view, places = metadata['projects'], metadata['file_places']
        for sequence, (kind, item) in enumerate(members, start=1):
            if kind == 'meta':
                raise TransferRefusal('source_state_inconsistent', 'this device’s memory snapshot repeated its opening metadata',
                                      repair=REPAIR_DOCTOR)
            if kind != 'record':
                # The database emits all records before their events.
                # Resolve the owned/native overlap and erasure fence before an
                # event is interpreted, because a withheld native's event does not
                # need (and must not be allowed) to veto the rest of the transfer.
                _finalize_native_admission()
            if kind == 'record':
                data = item.to_dict()
                if item.origin is Origin.IMPORTED:
                    _require_live_family(item, ledger)
                    target_id = native_target_id(item.content)
                    mapping[item.id] = target_id
                    # Citations of this record convert only against its note file as it is now, while that file
                    # still holds the accepted version placing the memory, and only inside the memory's own words.
                    place = places.get(item.id)
                    staging.citations.capture(item.id, note_files.of(item, place.digest) if place else None,
                                              place.words if place else None)
                    native = natives.get(target_id)
                    if native is None:
                        native = natives[target_id] = NativeTarget(target_id)
                    native.observe(record=item, kind=str(item.origin_subtype or ''),
                                   placed_at=place.imported_at if place is not None else None)
                else:
                    target_id = item.id
                    # Every owned record's citation history follows the record's
                    # re-binding, whether or not it still cites anything.
                    citing_incarnations[item.id] = str(item.incarnation_id)
                staging.append_member(
                    MEMBER_RECORD,
                    target_id=target_id,
                    source_key=item.id,
                    key=sort_key(item.created_at, target_id),
                    line=encode_member(MEMBER_RECORD, data),
                )
            elif kind == 'event':
                if item.record_id in mapping:
                    # A mirror's events are its old machine's syncs and custody: none
                    # crosses, and one a mirror cannot earn refuses the transfer.
                    if mapping[item.record_id] not in withheld:
                        require_local_native_event(item.event_type.value, item.record_id)
                    continue
                # Authored history crosses without local lifecycle credit.
                # Deliveries and classifier work stay on their installation;
                # the destination anchors its attention on arrival.
                if not owned_event_transfers(item):
                    continue
                data = item.to_dict()
                data['metadata'] = owned_event_metadata(item)
                target_id = item.record_id
                staging.append_member(
                    MEMBER_EVENT,
                    target_id=target_id,
                    source_key=item.event_id,
                    # Preserve causal receipt boundaries even when source clocks
                    # differ. Sorting events by wall time would move a carried
                    # future-dated edit after the destination's later local edit.
                    key=f'{sequence:020d}',
                    line=encode_member(MEMBER_EVENT, data),
                )
            elif kind == MEMBER_CORRECTION:
                key = f'{sequence:020d}'
                staging.append_member(MEMBER_CORRECTION, target_id=key, source_key=key, key=key,
                                      line=encode_member(MEMBER_CORRECTION, item.to_dict()))
    _finalize_native_admission()
    return _Conversion(
        mapping=mapping,
        natives=natives,
        withheld=withheld,
        citing_incarnations=citing_incarnations,
    ), project_view


def _require_live_family(record: Any, ledger: dict[str, dict[str, Any]]) -> None:
    consent_key = (record.metadata or {}).get('_daecore_source_consent_key')
    family = ledger.get(consent_key) if isinstance(consent_key, str) else None
    if family is None:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'agent memory {record.id} names a source this device '
            'does not know',
            repair=REPAIR_SOURCES,
        )
    if record.metadata.get('_daecore_source_id') != family['source_id']:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'agent memory {record.id} does not belong to its connected source on this device',
            repair=REPAIR_SOURCES,
        )
    lifecycle = str(family.get('lifecycle'))
    if lifecycle not in _TRANSFERABLE_FAMILY_LIFECYCLES:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'agent memory {record.id} belongs to a source on this device that is '
            f'{lifecycle}. Finish that transition before exporting',
            repair=f'daecore sync disconnect {family.get("source_ref")}',
        )


# ---------------------------------------------------------------------------
# Pass two: emit the published members
# ---------------------------------------------------------------------------


def _published_members(
    staging: ExportStaging,
    conversion: _Conversion,
    *,
    export_id: str,
    created_at: datetime,
) -> Iterator[tuple[str, dict[str, Any]]]:
    from daecore.memory.canonical.reference_cleanup import (
        scrub_event_fields,
        scrub_record_references,
    )
    from daecore.memory.records.schema import MemoryEvent

    mapping = conversion.mapping
    natives = conversion.natives
    withheld = conversion.withheld
    # A citation of native memory this device forgot goes with it, as erasure
    # takes it: it names the forgotten record and quotes its words.
    erased = withheld | {native_id for native_id, target_id in mapping.items() if target_id in withheld}
    # Later events name citations added earlier, so every citation of native
    # memory is decided before anything is emitted.
    citations = _citation_conversion(staging, conversion)

    for group in staging.iter_groups(MEMBER_RECORD):
        source_key, payload = group[0]
        target_id = mapping.get(source_key, source_key)
        native = natives.get(target_id)
        if native is None:
            if len(group) != 1:
                raise TransferRefusal(
                    'source_state_inconsistent',
                    f'two owned memories share the identity {target_id}',
                    repair=REPAIR_DOCTOR,
                )
            published = payload
        elif target_id in withheld:
            continue
        else:
            contributors = [item for key, item in group if key in mapping]
            if native.owned_canonical:
                published = merge_native_into_owned(
                    _owned_payload(group, target_id), native, contributors=contributors,
                )
            else:
                published = build_converted_record(
                    native,
                    winner=_winner(group, native),
                    contributors=contributors,
                    export_id=export_id,
                )
        published = citations.record(published)
        published = rewrite_record_references(published, mapping)
        if erased:
            published, _changed = scrub_record_references(published, erased)
        published = _restamp_lifecycle(
            published, staging, export_id=export_id, created_at=created_at,
            native=natives.get(str(published['id'])),
        )
        yield (MEMBER_RECORD, published)

    # A converted record's birth precedes the history of its imported source.
    # Absorption into an existing owned record is a new assertion on receipt;
    # it must follow the carried history so undo sees that later work.
    for target_id in sorted(natives):
        native = natives[target_id]
        if target_id in withheld or native.owned_canonical:
            continue
        yield (
            MEMBER_EVENT,
            converted_creation_event(native, export_id=export_id),
        )

    for group in staging.iter_groups(MEMBER_EVENT):
        for _source_key, payload in group:
            payload = dict(payload)
            record_id = str(payload['record_id'])
            record_id = mapping.get(record_id, record_id)
            if record_id in withheld:
                continue
            payload['record_id'] = record_id
            payload = citations.event(payload)
            payload = rewrite_event_references(payload, mapping)
            if erased:
                event = MemoryEvent.from_dict(payload)
                if scrub_event_fields(event, erased):
                    payload = event.to_dict()
            yield (MEMBER_EVENT, payload)

    for target_id in sorted(natives):
        native = natives[target_id]
        if target_id in withheld or not native.owned_canonical:
            continue
        yield (
            MEMBER_EVENT,
            absorbed_native_event(native, export_id=export_id, occurred_at=created_at),
        )
    for group in staging.iter_groups(MEMBER_CORRECTION):
        for _key, data in group:
            yield MEMBER_CORRECTION, carried_correction(data, mapping, erased)


def _owned_payload(
    group: list[tuple[str, dict[str, Any]]],
    target_id: str,
) -> dict[str, Any]:
    for source_key, payload in group:
        if source_key == target_id:
            return payload
    raise TransferRefusal(
        'source_state_inconsistent',
        'an owned memory disappeared while preparing the export file',
        repair=REPAIR_DOCTOR,
    )


def _winner(
    group: list[tuple[str, dict[str, Any]]],
    native: NativeTarget,
) -> dict[str, Any]:
    for source_key, payload in group:
        if source_key == native.winner_id:
            return payload
    raise TransferRefusal(
        'source_state_inconsistent',
        'a native memory disappeared while preparing the export file',
        repair=REPAIR_DOCTOR,
    )


__all__ = [
    'ExportStaging',
    'SourceSnapshot',
    'capture_source_snapshot',
    'pending_forget_refusal',
    'refuse_erasure_after_snapshot',
]


def _restamp_lifecycle(payload, staging, *, export_id, created_at, native):
    """Re-derive one owned record's lifecycle from the events that CROSS.

    A stored lifecycle projection is only as true as the events behind it, and
    the deliveries that earned this one stay on the machine that made them.
    Sending the old projection would both overstate the memory's standing on a
    device that never served it and leave ``dormancy_basis_event_id`` naming an
    event the destination never receives.

    Only the derived projections are replaced. The caller has already re-keyed
    this payload's citations and rewritten its references, and a
    ``from_dict``/``to_dict`` round trip normalizes a payload rather than
    preserving it, so the rest is copied through untouched.
    """
    from daecore.memory.records.lifecycle import LIFECYCLE_RECORD_FIELDS, materialize_lifecycle
    from daecore.memory.records.schema import MemoryEvent, MemoryRecord

    record = MemoryRecord.from_dict(payload)
    if not record.is_owned:
        return payload
    # The existing (kind, target_id) index bounds this read to one record's
    # lifecycle events. Notes and citation bodies are not decoded or retained.
    events = []
    if native is not None and not native.owned_canonical:
        events.append(MemoryEvent.from_dict(
            converted_creation_event(native, export_id=export_id),
        ))
    events.extend(
        MemoryEvent.from_dict({**event, 'record_id': record.id})
        for event in staging.iter_events(lifecycle_input_event_types(), target_id=record.id)
    )
    # Creation and arrival are the only inputs here. Carried assertions grant no
    # credit, so there are no assertion effects for a correction undo to withdraw.
    # Include a source clock ahead of the export time. Receipt resets the local timer.
    horizon = max([created_at, *(event.created_at for event in events)])
    materialize_lifecycle(record, events=events, undone=UndoneEffects(), now=horizon)
    stamped = record.to_dict()
    return {**payload, **{key: stamped[key] for key in LIFECYCLE_RECORD_FIELDS}}


def _citation_conversion(staging: ExportStaging, conversion: _Conversion) -> CitationConversion:
    """Decide every citation of the native memory this snapshot offers.

    A minted record keeps its winner's incarnation and derives its content
    revision from the owned identity; a native folded onto an owned record is
    bound exactly as that record already is. Nothing is read when no native
    memory is offered.
    """
    citations = staging.citations
    offered = set(conversion.mapping.values()) - conversion.withheld
    if not offered:
        return citations
    from daecore.memory.records.contracts import correction_revision_identity

    natives_of: dict[str, list[str]] = {}
    for native_id, target_id in conversion.mapping.items():
        natives_of.setdefault(target_id, []).append(native_id)
    for group in staging.iter_groups(MEMBER_RECORD):
        for _source_key, payload in group:
            citations.observe_record(payload)
        source_key, _payload = group[0]
        target_id = conversion.mapping.get(source_key, source_key)
        if target_id not in offered:
            continue
        native = conversion.natives[target_id]
        if native.owned_canonical:
            owned = _owned_payload(group, target_id)
            copy = OwnedCopy(target_id, {
                'incarnation_id': str(owned['incarnation_id']),
                'content_revision': str(owned['correction_revision_identity']),
            }, str(owned['content']))
        else:
            winner = _winner(group, native)
            copy = OwnedCopy(target_id, {
                'incarnation_id': str(winner['incarnation_id']),
                'content_revision': correction_revision_identity(target_id, str(winner['content'])),
            }, str(winner['content']))
        for native_id in natives_of[target_id]:
            citations.offer(native_id, copy)
    for payload in staging.iter_events(frozenset({'citations_changed', 'superseded'})):
        citations.observe_event(payload, incarnations=conversion.citing_incarnations)
    citations.decide()
    return citations
