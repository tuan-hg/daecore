"""Receive requests: the public receive file and the destination's private state.

The public file is content-free and published atomically without clobbering.
The private half — the request's TLS private key, the bound manifest, the
staged chunks, and the phase — lives in one SQLCipher database under a
transfer-domain key derived from the destination's installation master, so
the request key is never written in the clear except for the millisecond a
TLS server context needs a key file.
"""
from __future__ import annotations

import base64
import contextlib
import ipaddress
import json
import os
import secrets
import stat
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError
from daecore.digests import is_sha256
from daecore.operation_files import WorkArea, WorkError, WorkResult
from daecore.paths import TRANSFER_WORK_KIND, transfer_request_directory, transfer_state_paths
from daecore.relay_support.protocol import is_lower_hex
from daecore.transfer.contracts import (
    CERTIFICATE_BACKDATE,
    RECEIVE_REQUEST_FORMAT,
    RECEIVE_REQUEST_VERSION,
    REQUEST_LIFETIME,
    TRANSFER_STATE_SCHEMA,
    Endpoint,
    ReceiveRequest,
    TransferError,
    TransferManifest,
    TransferRefusal,
    bounded_json_loads,
    canonical_json,
    format_utc,
    parse_utc,
    sha256_hex,
)

TRANSFER_DIRNAME = 'transfer'
STATE_FILENAME = 'state.enc'
RECEIPT_DIRNAME = 'receipts'
_MAX_RECEIVE_FILE_BYTES = 16 * 1024


def transfer_root(home: Path) -> Path:
    root = Path(home).resolve() / TRANSFER_DIRNAME
    try:
        info = root.lstat()
    except FileNotFoundError:
        return root
    if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise OSError('transfer root was linked or replaced')
    return root


def request_dir(home: Path, request_id: str) -> Path:
    if not is_sha256(request_id):
        raise TransferError('transfer request id is invalid')
    try:
        return transfer_request_directory(home, request_id)
    except (ValueError, OSError) as exc:
        raise TransferRefusal('destination_not_ready', str(exc)) from exc


def state_path(home: Path, request_id: str) -> Path:
    return request_dir(home, request_id) / STATE_FILENAME


def receipt_path(home: Path, request_id: str) -> Path:
    if not is_sha256(request_id):
        raise TransferError('transfer request id is invalid')
    return transfer_root(home) / RECEIPT_DIRNAME / f'{request_id}.json'


# ---------------------------------------------------------------------------
# Request identity
# ---------------------------------------------------------------------------


def certificate_common_name(request_id: str) -> str:
    return f'daecore-transfer-{request_id[:16]}'


def generate_request_identity(
    request_id: str,
    *,
    expires_at: datetime,
    now: datetime | None = None,
) -> tuple[bytes, bytes]:
    """Return ``(private_key_pem, certificate_der)`` for one request."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from cryptography.x509.oid import NameOID

    current = now or datetime.now(tz=UTC)
    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, certificate_common_name(request_id)),
    ])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(current - CERTIFICATE_BACKDATE)
        .not_valid_after(expires_at)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(key, algorithm=None)
    )
    private_key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return private_key_pem, certificate.public_bytes(serialization.Encoding.DER)


def certificate_pem(certificate_der: bytes) -> bytes:
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    certificate = x509.load_der_x509_certificate(certificate_der)
    return certificate.public_bytes(serialization.Encoding.PEM)


def new_receive_request(
    *,
    endpoint: Endpoint,
    now: datetime | None = None,
) -> tuple[ReceiveRequest, bytes]:
    """Mint one request: returns the public request and its private key PEM."""
    current = now or datetime.now(tz=UTC)
    request_id = secrets.token_hex(32)
    expires_at = current + REQUEST_LIFETIME
    private_key_pem, certificate_der = generate_request_identity(
        request_id, expires_at=expires_at, now=current,
    )
    partial = ReceiveRequest(
        request_id=request_id,
        expires_at=expires_at,
        endpoint=endpoint,
        certificate_der=certificate_der,
        certificate_sha256=sha256_hex(certificate_der),
        recipient_fingerprint='0' * 64,
    )
    request = ReceiveRequest(
        request_id=request_id,
        expires_at=expires_at,
        endpoint=endpoint,
        certificate_der=certificate_der,
        certificate_sha256=partial.certificate_sha256,
        recipient_fingerprint=partial.expected_fingerprint(),
    )
    return request, private_key_pem


# ---------------------------------------------------------------------------
# Public receive file
# ---------------------------------------------------------------------------


def receive_file_bytes(request: ReceiveRequest) -> bytes:
    payload = {
        'format': RECEIVE_REQUEST_FORMAT,
        'version': RECEIVE_REQUEST_VERSION,
        'request_id': request.request_id,
        'expires_at': format_utc(request.expires_at),
        'endpoint': request.endpoint.as_dict(),
        'certificate': base64.b64encode(request.certificate_der).decode('ascii'),
        'certificate_sha256': request.certificate_sha256,
        'recipient_fingerprint': request.recipient_fingerprint,
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8')


def publish_receive_file(path: Path, request: ReceiveRequest) -> str:
    """Publish the receive file atomically; refuse to replace anything.

    The content is written and fsynced under a temporary name in the target
    directory and then hard-linked into place, so the final name either does
    not exist or holds the complete file. Returns the published SHA-256.
    """
    target = Path(path)
    if file_probe.path_exists(target) or file_probe.path_is_symlink(target):
        raise TransferRefusal(
            'receive_file_exists',
            f'{target} already exists; choose a path that does not exist',
        )
    parent = target.parent
    if not file_probe.path_is_dir(parent):
        raise TransferRefusal(
            'receive_file_location_invalid',
            f'{parent} is not an existing directory',
        )
    payload = receive_file_bytes(request)
    digest = sha256_hex(payload)
    temp = parent / f'.{target.name}.{secrets.token_hex(8)}.tmp'
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp, target)
        except FileExistsError as exc:
            raise TransferRefusal(
                'receive_file_exists',
                f'{target} appeared before the receive file was published',
            ) from exc
        except OSError as exc:
            raise TransferRefusal(
                'receive_file_location_invalid',
                f'{parent} cannot publish a receive file atomically: {exc}',
            ) from exc
    finally:
        try:
            temp.unlink()
        except OSError:
            pass
    return digest


def read_receive_file(path: Path) -> tuple[ReceiveRequest, str]:
    """Parse and strictly validate one receive file; returns it with its SHA-256."""
    from daecore.file_read import FileChangedError, read_bounded_regular

    target = Path(path)
    try:
        raw = read_bounded_regular(target, max_bytes=_MAX_RECEIVE_FILE_BYTES)
    except FileChangedError as exc:
        raise TransferRefusal('receive_file_modified', f'{target} changed while it was read') from exc
    except FileNotFoundError as exc:
        raise TransferRefusal('receive_file_missing', f'{target} does not exist') from exc
    except OSError as exc:
        raise TransferRefusal('receive_file_invalid', f'{target} cannot be read: {exc}') from exc
    digest = sha256_hex(raw)
    return parse_receive_request(raw), digest


def parse_receive_request(raw: bytes) -> ReceiveRequest:
    payload = bounded_json_loads(raw, code='receive_file_invalid', subject='receive file')
    expected_keys = {
        'format', 'version', 'request_id', 'expires_at', 'endpoint',
        'certificate', 'certificate_sha256', 'recipient_fingerprint',
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise TransferRefusal('receive_file_invalid', 'receive file fields do not match the contract')
    if payload['format'] != RECEIVE_REQUEST_FORMAT:
        raise TransferRefusal('receive_file_invalid', 'file is not a Daecore receive request')
    if payload['version'] != RECEIVE_REQUEST_VERSION:
        raise TransferRefusal(
            'protocol_version_unsupported',
            f'receive-request version {payload["version"]!r} is not supported by this Daecore',
        )
    request_id = payload['request_id']
    if not is_sha256(request_id):
        raise TransferRefusal('receive_file_invalid', 'request id is malformed')
    expires_at = parse_utc(payload['expires_at'])
    if expires_at is None:
        raise TransferRefusal('receive_file_invalid', 'expiry is malformed')
    endpoint_raw = payload['endpoint']
    if (
        not isinstance(endpoint_raw, dict)
        or set(endpoint_raw) != {'host', 'port'}
        or not isinstance(endpoint_raw['host'], str)
        or not endpoint_raw['host'].strip()
        or any(not char.isprintable() or char.isspace() for char in endpoint_raw['host'])
        or type(endpoint_raw['port']) is not int
        or not 1 <= endpoint_raw['port'] <= 65535
    ):
        raise TransferRefusal('receive_file_invalid', 'endpoint is malformed')
    try:
        endpoint_address = ipaddress.ip_address(endpoint_raw['host'].split('%', 1)[0])
    except ValueError as exc:
        raise TransferRefusal(
            'receive_file_invalid',
            'endpoint must be one unicast IP address',
        ) from exc
    if endpoint_address.is_unspecified or endpoint_address.is_multicast:
        raise TransferRefusal(
            'receive_file_invalid',
            'endpoint must be one unicast IP address',
        )
    endpoint = Endpoint(endpoint_raw['host'], endpoint_raw['port'])
    try:
        certificate_der = base64.b64decode(payload['certificate'], validate=True)
    except (TypeError, ValueError) as exc:
        raise TransferRefusal('receive_file_invalid', 'certificate is malformed') from exc
    if not is_sha256(payload['certificate_sha256']) or not is_sha256(payload['recipient_fingerprint']):
        raise TransferRefusal('receive_file_invalid', 'fingerprints are malformed')
    if sha256_hex(certificate_der) != payload['certificate_sha256']:
        raise TransferRefusal('receive_file_modified', 'certificate does not match its digest')
    _validate_certificate(certificate_der, request_id=request_id, expires_at=expires_at)
    request = ReceiveRequest(
        request_id=request_id,
        expires_at=expires_at,
        endpoint=endpoint,
        certificate_der=certificate_der,
        certificate_sha256=payload['certificate_sha256'],
        recipient_fingerprint=payload['recipient_fingerprint'],
    )
    if request.expected_fingerprint() != request.recipient_fingerprint:
        raise TransferRefusal(
            'receive_file_modified',
            'recipient fingerprint does not match the request it names',
        )
    return request


def _validate_certificate(certificate_der: bytes, *, request_id: str, expires_at: datetime) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from cryptography.x509.oid import NameOID

    try:
        certificate = x509.load_der_x509_certificate(certificate_der)
    except ValueError as exc:
        raise TransferRefusal('receive_file_invalid', 'certificate cannot be parsed') from exc
    names = certificate.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    if len(names) != 1 or names[0].value != certificate_common_name(request_id):
        raise TransferRefusal('receive_file_modified', 'certificate does not name this request')
    if not isinstance(certificate.public_key(), ed25519.Ed25519PublicKey):
        raise TransferRefusal('receive_file_invalid', 'certificate key type is not supported')
    if certificate.not_valid_after_utc != expires_at.replace(microsecond=0):
        raise TransferRefusal('receive_file_modified', 'certificate validity does not match the expiry')


# ---------------------------------------------------------------------------
# Private destination state
# ---------------------------------------------------------------------------

_STATE_DDL = (
    'CREATE TABLE IF NOT EXISTS transfer_meta ('
    'key TEXT PRIMARY KEY, value TEXT NOT NULL)',
    'CREATE TABLE IF NOT EXISTS chunks ('
    'idx INTEGER PRIMARY KEY, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, '
    'payload BLOB NOT NULL)',
)

PHASE_LISTENING = 'listening'
PHASE_BOUND = 'bound'
PHASE_RECEIVED = 'received'
PHASE_ADOPTING = 'adopting'
PHASE_PUBLISHED = 'published'


def _checked_authority_admission(value, manifest_digest):
    from daecore.relay_support.protocol import is_lower_hex
    from daecore.time_utils import format_time, parse_time

    try:
        if (not isinstance(value, dict)
                or set(value) != {'manifest_digest', 'arrival_at', 'operation_id', 'journal_id',
                                  'authority_existed', 'authority_generation', 'checked_sources_sha256'}
                or manifest_digest is None or value['manifest_digest'] != manifest_digest
                or not is_lower_hex(value['operation_id'], 32) or not is_lower_hex(value['journal_id'], 32)
                or not is_sha256(value['checked_sources_sha256'])
                or not isinstance(value['arrival_at'], str)
                or type(value['authority_existed']) is not bool
                or type(value['authority_generation']) is not int or value['authority_generation'] < 0
                or not value['authority_existed'] and value['authority_generation'] != 0
                or format_time(parse_time(value['arrival_at'])) != value['arrival_at']):
            raise ValueError('invalid authority admission')
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise TransferError('the transfer authority admission is invalid') from exc
    return value


class ReceiveRequestState:
    """One request's encrypted private state on the destination."""

    def __init__(
        self,
        path: Path,
        key: bytes,
        *,
        mode: str = 'active',
        initialize: bool = False,
    ) -> None:
        from daecore.storage.database import open_encrypted_db

        self.path = Path(path)
        self._work_context = None
        self._conn = open_encrypted_db(
            self.path,
            key,
            mode=mode,
            durability='full',
        )
        if initialize:
            # The caller never receives a half-built state to close, and work
            # cleanup cannot remove a database that is still open on Windows.
            try:
                for statement in _STATE_DDL:
                    self._conn.execute(statement)
                self._conn.commit()
            except BaseException:
                self._conn.close()
                raise

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    def create(
        cls,
        home: Path,
        key: bytes,
        *,
        request: ReceiveRequest,
        private_key_pem: bytes,
        receive_file: Path,
        receive_file_sha256: str,
    ) -> ReceiveRequestState:
        area = WorkArea(home)
        request_dir(home, request.request_id)  # Refuse a linked or replaced location.
        if file_probe.path_exists(area.root / f'{TRANSFER_WORK_KIND}-{request.request_id}'):
            raise TransferError('transfer request state already exists')
        context = area.allocate(
            TRANSFER_WORK_KIND, work_id=request.request_id,
            reason='incomplete receive-state creation', reference=request.request_id,
        )
        try:
            group = context.__enter__()
        except LockHeldError as exc:
            raise TransferRefusal('destination_busy', 'receive work is in use; retry when its owner is idle') from exc
        except (WorkError, OSError) as exc:
            raise TransferRefusal('destination_not_ready', 'receive work could not be allocated') from exc
        state = None
        try:
            target = group.payload / STATE_FILENAME
            target.parent.mkdir(mode=0o700)
            state = cls(target, key, initialize=True)
            state._set_many({
                'schema_version': str(TRANSFER_STATE_SCHEMA),
                'request_id': request.request_id,
                'expires_at': format_utc(request.expires_at),
                'host': request.endpoint.host,
                'port': str(request.endpoint.port),
                'certificate_der': base64.b64encode(request.certificate_der).decode('ascii'),
                'certificate_sha256': request.certificate_sha256,
                'recipient_fingerprint': request.recipient_fingerprint,
                'private_key_pem': private_key_pem.decode('ascii'),
                'receive_file_path': str(Path(receive_file).resolve(strict=False)),
                'receive_file_sha256': receive_file_sha256,
                'phase': PHASE_LISTENING,
            })
            group.retain('resumable', reason='receive request is pending', reference=request.request_id, deadline=request.expires_at.timestamp())
            state._work_context = context
            return state
        except BaseException:
            try:
                if state is not None:
                    state.close()
            finally:
                context.__exit__(None, None, None)
            raise

    @classmethod
    def open(cls, home: Path, key: bytes, request_id: str, *, read_only: bool = False,
             timeout: float = 10.0) -> ReceiveRequestState:
        if not is_sha256(request_id):
            raise TransferError('transfer request id is invalid')
        area = WorkArea(home)
        target = state_path(area.home, request_id)
        group_path = area.root / f'{TRANSFER_WORK_KIND}-{request_id}'
        if not file_probe.path_exists(group_path):
            raise TransferRefusal(
                'request_unknown',
                'this installation holds no private state for that receive request',
            )
        context = (area.read_payload(group_path, timeout=timeout) if read_only
                   else area.open(group_path, timeout=timeout))
        try:
            context.__enter__()
        except LockHeldError as exc:
            raise TransferRefusal('destination_busy', 'another operation is using this receive request') from exc
        except WorkError as exc:
            raise TransferRefusal('destination_not_ready', f'the receive request ownership could not be verified: {exc}') from exc
        state = None
        try:
            if state_path(area.home, request_id) != target:
                raise TransferRefusal('destination_not_ready', 'receive state changed locations while being opened')
            try:
                info = target.lstat()
            except FileNotFoundError:
                raise TransferRefusal(
                    'request_unknown',
                    'this installation holds no private state for that receive request',
                ) from None
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or getattr(info, 'st_file_attributes', 0) & 0x400):
                raise TransferRefusal('destination_not_ready', 'receive state was linked or replaced')
            # Read the version without applying writable PRAGMAs or current DDL.
            # An older runtime must not alter a newer request merely by refusing it.
            state = cls(target, key, mode='recovery-ro')
            try:
                stamp = state._get('schema_version')
            except Exception as exc:
                raise TransferError(
                    'transfer request state is incomplete and has no readable schema stamp'
                ) from exc
            if stamp is None:
                raise TransferError('transfer request state is incomplete and has no schema stamp')
            if stamp != str(TRANSFER_STATE_SCHEMA):
                raise TransferRefusal(
                    'request_state_version_unsupported',
                    f'transfer request state schema {stamp!r} is not supported; '
                    'the private state was left unchanged',
                )
            objects = {
                (str(row['type']), str(row['name']))
                for row in state._conn.execute(
                    "SELECT type, name FROM sqlite_master "
                    "WHERE name NOT LIKE 'sqlite_%'"
                )
            }
            expected_objects = {('table', 'transfer_meta'), ('table', 'chunks')}
            if objects != expected_objects:
                raise TransferError('transfer request state schema objects are incomplete or unexpected')
            if not read_only:
                state.close()
                state = cls(target, key)
            if state._get('schema_version') != str(TRANSFER_STATE_SCHEMA):
                raise TransferRefusal(
                    'request_state_version_unsupported',
                    'transfer request state changed while it was opened; it was left unchanged',
                )
            if state._get('request_id') != request_id:
                raise TransferError('transfer request state names another request')
            state._work_context = context
            return state
        except BaseException:
            try:
                if state is not None:
                    state.close()
            finally:
                if context is not None:
                    context.__exit__(None, None, None)
            raise

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._work_context is not None:
            context, self._work_context = self._work_context, None
            context.__exit__(None, None, None)

    def __enter__(self) -> ReceiveRequestState:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- meta ----------------------------------------------------------------

    def _get(self, key: str) -> str | None:
        row = self._conn.execute(
            'SELECT value FROM transfer_meta WHERE key = ?', (key,),
        ).fetchone()
        return None if row is None else str(row[0])

    def _set_many(self, values: dict[str, str]) -> None:
        self._conn.executemany(
            'INSERT INTO transfer_meta(key, value) VALUES (?, ?) '
            'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
            list(values.items()),
        )
        self._conn.commit()

    def request(self) -> ReceiveRequest:
        return ReceiveRequest(
            request_id=str(self._get('request_id')),
            expires_at=parse_utc(self._get('expires_at')) or datetime.min.replace(tzinfo=UTC),
            endpoint=Endpoint(str(self._get('host')), int(str(self._get('port')))),
            certificate_der=base64.b64decode(str(self._get('certificate_der'))),
            certificate_sha256=str(self._get('certificate_sha256')),
            recipient_fingerprint=str(self._get('recipient_fingerprint')),
        )

    def private_key_pem(self) -> bytes:
        return str(self._get('private_key_pem')).encode('ascii')

    def receive_file_record(self) -> tuple[Path, str]:
        return Path(str(self._get('receive_file_path'))), str(self._get('receive_file_sha256'))

    @property
    def phase(self) -> str:
        return str(self._get('phase'))

    def bound_manifest(self) -> tuple[TransferManifest | None, str | None]:
        raw = self._get('bound_manifest')
        digest = self._get('bound_manifest_digest')
        if raw is None or digest is None:
            return None, None
        manifest = TransferManifest.from_dict(json.loads(raw))
        if manifest.digest() != digest:
            raise TransferError('bound manifest does not match its recorded digest')
        return manifest, digest

    def bind_manifest(self, manifest: TransferManifest) -> None:
        digest = manifest.digest()
        current, current_digest = self.bound_manifest()
        if current is not None:
            if current_digest != digest:
                raise TransferRefusal(
                    'manifest_already_bound',
                    'this request is bound to a different snapshot; create a new '
                    'receive request for a changed source',
                )
            return
        self._set_many({
            'bound_manifest': canonical_json(manifest.as_dict()).decode('utf-8'),
            'bound_manifest_digest': digest,
            'phase': PHASE_BOUND,
        })

    def mark_received(self) -> None:
        self._set_many({'phase': PHASE_RECEIVED})

    @contextlib.contextmanager
    def checked_sources(self, config, registry):
        """Keep one checked population with the request through forward recovery."""
        import uuid

        from daecore.retrieval.build.source_selection import capture_sources, load_captured_sources

        raw = self._get('checked_sources')
        if raw is None:
            if self.phase != PHASE_RECEIVED or self.authority_admission() is not None:
                raise TransferError('accepted transfer has lost its checked source snapshot')
            directory = 'sources-' + uuid.uuid4().hex
            with capture_sources(config, registry) as captured:
                payload = captured.export(self.path.parent / directory, registry=registry, config=config)
            # A failed pre-admission export is unbound disposable work. It stays
            # inside the request's leased payload and is reclaimed with it.
            raw = canonical_json({'directory': directory, 'payload': payload}).decode('utf-8')
            self._set_many({'checked_sources': raw})
        try:
            saved = json.loads(raw)
            directory = saved['directory']
            if (set(saved) != {'directory', 'payload'} or not isinstance(directory, str)
                    or not directory.startswith('sources-') or not is_lower_hex(directory[8:], 32)):
                raise ValueError('invalid checked source location')
            root = self.path.parent / directory
            if root.resolve().parent != self.path.parent.resolve():
                raise ValueError('checked source snapshot left its request')
            admission = self.authority_admission()
            if admission is not None and admission['checked_sources_sha256'] != sha256_hex(raw.encode('utf-8')):
                raise ValueError('checked source binding changed after acceptance')
        except (ValueError, KeyError, TypeError) as exc:
            raise TransferError('the transfer checked source snapshot is invalid') from exc
        with load_captured_sources(root, saved['payload'], registry=registry) as captured:
            yield captured

    def begin_authority_admission(self, *, operation_id: str, journal_id: str, arrival_at,
                                  authority_existed: bool, authority_generation: int) -> None:
        """Bind irreversible authority acceptance to this fenced publication."""
        from daecore.time_utils import format_time

        if self.phase != PHASE_RECEIVED or self.authority_admission() is not None:
            raise TransferError('authority admission needs an unconsumed staged transfer')
        manifest, digest = self.bound_manifest()
        if manifest is None or digest is None:
            raise TransferError('authority admission needs the authenticated manifest')
        value = {'manifest_digest': digest, 'arrival_at': format_time(arrival_at),
                 'operation_id': operation_id, 'journal_id': journal_id,
                 'authority_existed': authority_existed, 'authority_generation': authority_generation,
                 'checked_sources_sha256': sha256_hex(self._checked_source_binding())}
        _checked_authority_admission(value, digest)
        self._set_many({'phase': PHASE_ADOPTING, 'authority_admission': json.dumps(value, sort_keys=True)})

    def _checked_source_binding(self) -> bytes:
        raw = self._get('checked_sources')
        if raw is None:
            raise TransferError('authority admission requires checked source inputs')
        return raw.encode('utf-8')

    def authority_admission(self) -> dict | None:
        raw = self._get('authority_admission')
        if raw is None:
            if self.phase == PHASE_ADOPTING:
                raise TransferError('the pending authority admission is missing')
            return None
        try:
            value = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise TransferError('the transfer authority admission is invalid') from exc
        _manifest, digest = self.bound_manifest()
        return _checked_authority_admission(value, digest)

    def mark_published(
        self,
        *,
        publication_identity_sha256: str,
        receipt: dict[str, Any],
        operation_id: str,
        journal_id: str,
    ) -> None:
        """Record the publication and its typed result in one write.

        The encrypted state is the authority for "this request was published";
        the plaintext receipt file is derived from what is stored here and can
        be regenerated from it.
        """
        self._set_many({
            'phase': PHASE_PUBLISHED,
            'published_identity_sha256': publication_identity_sha256,
            'published_receipt': json.dumps(receipt, sort_keys=True),
            'published_operation_id': operation_id,
            'published_journal_id': journal_id,
        })

    def published_operation(self) -> tuple[str, str]:
        """The exact maintenance owner whose durable completion may retire staging."""
        from daecore.relay_support.protocol import is_lower_hex

        operation_id = self._get('published_operation_id')
        journal_id = self._get('published_journal_id')
        if not is_lower_hex(operation_id, 32) or not is_lower_hex(journal_id, 32):
            raise TransferRefusal('completion_missing', 'the publication has no valid operation binding')
        return operation_id, journal_id

    def publication_rolled_back(self) -> None:
        """Invalidate the old publication only after its owner proves rollback."""
        if self.authority_admission() is not None:
            raise TransferError('accepted exclusion authority requires forward recovery')
        with self._conn:
            self._conn.execute("DELETE FROM transfer_meta WHERE key IN (?, ?, ?, ?)", (
                'published_identity_sha256', 'published_receipt',
                'published_operation_id', 'published_journal_id',
            ))
            self._conn.execute("UPDATE transfer_meta SET value=? WHERE key='phase'", (PHASE_RECEIVED,))

    def published_identity_sha256(self) -> str | None:
        return self._get('published_identity_sha256')

    def published_receipt(self) -> dict[str, Any] | None:
        stored = self._get('published_receipt')
        if stored is None:
            return None
        document = json.loads(stored)
        if not isinstance(document, dict):
            raise TransferError('transfer request state holds an invalid receipt')
        return document

    # -- chunks -------------------------------------------------------------

    def next_chunk_index(self) -> int:
        """The count of contiguous staged chunks starting at zero."""
        expected = 0
        for row in self._conn.execute('SELECT idx FROM chunks ORDER BY idx'):
            if int(row[0]) != expected:
                raise TransferError('staged chunks are not contiguous')
            expected += 1
        return expected

    def store_chunk(self, index: int, sha256: str, payload: bytes) -> None:
        self._conn.execute(
            'INSERT INTO chunks(idx, sha256, bytes, payload) VALUES (?, ?, ?, ?)',
            (int(index), sha256, len(payload), payload),
        )
        self._conn.commit()

    def iter_chunks(self) -> Iterator[tuple[int, str, bytes]]:
        cursor = self._conn.execute('SELECT idx, sha256, payload FROM chunks ORDER BY idx')
        while True:
            row = cursor.fetchone()
            if row is None:
                return
            yield int(row[0]), str(row[1]), bytes(row[2])

    def chunk_count(self) -> int:
        return int(self._conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0])


class RequestCleanupPending(OSError):
    """Keep the retry status and measured removals when request cleanup stops."""

    def __init__(self, outcome: WorkResult):
        self.outcome = outcome
        super().__init__(f'receive cleanup remains pending: {outcome.reason}')


def remove_request_state(home: Path, request_id: str, *, timeout: float = 10.0) -> WorkResult:
    """Release the final dependency; failed deletion remains scheduled work."""
    if not is_sha256(request_id):
        raise TransferError('transfer request id is invalid')
    area = WorkArea(home)
    try:
        directory = request_dir(area.home, request_id)
    except TransferRefusal as exc:
        raise OSError(f'receive cleanup ownership could not be verified: {exc}') from exc
    group_path = area.root / f'{TRANSFER_WORK_KIND}-{request_id}'
    if file_probe.path_exists(group_path):
        try:
            if area.retention(group_path) == 'ready':
                outcome = area.collect_released(group_path)
            else:
                with area.open(group_path, timeout=timeout) as group:
                    group.release(reason='receive request was consumed or explicitly abandoned')
                outcome = group.cleanup
            if outcome is None:
                raise OSError('receive cleanup produced no removal result')
            if outcome.status not in {'removed', 'absent'}:
                raise RequestCleanupPending(WorkResult(directory, outcome.status, outcome.reason, outcome.bytes_removed))
        except LockHeldError as exc:
            raise RequestCleanupPending(WorkResult(directory, 'deferred', 'a request owner is active')) from exc
        except WorkError as exc:
            raise OSError(f'receive cleanup ownership could not be verified: {exc}') from exc
        return WorkResult(directory, outcome.status, outcome.reason, outcome.bytes_removed)
    raise FileNotFoundError(group_path)


def find_request_states(home: Path, *, on_error=None) -> list[str]:
    requests = set()
    area = WorkArea(home)
    for state in transfer_state_paths(area.home, on_error=on_error):
        try:
            group = state.parent.parent
            if area.retention(group) == 'ready':
                continue
            request_id = group.name.removeprefix(f'{TRANSFER_WORK_KIND}-')
            if request_dir(area.home, request_id) / STATE_FILENAME != state:
                raise TransferError('transfer request location changed during inspection')
            requests.add(request_id)
        except (OSError, RuntimeError, TransferRefusal) as exc:
            if on_error is None:
                raise
            on_error(state, str(exc))
    return sorted(requests)


def remove_receive_file_if_owned(path: Path, expected_sha256: str) -> WorkResult:
    """Remove the receive file only when it is still the exact published file."""
    from daecore.private_files import control_descriptor, control_directory

    target = Path(path).absolute()
    try:
        with control_directory(target.parent) as parent:
            with control_descriptor(target) as fd:
                before = os.fstat(fd)
                if before.st_size > _MAX_RECEIVE_FILE_BYTES:
                    return WorkResult(target, 'changed', 'the receive-file path now contains a different file')
                with os.fdopen(fd, 'rb', closefd=False) as stream:
                    raw = stream.read(_MAX_RECEIVE_FILE_BYTES + 1)
                parse_receive_request(raw)
                if sha256_hex(raw) != expected_sha256:
                    return WorkResult(target, 'changed', 'the receive file no longer matches this request')
            name = target if os.name == 'nt' else target.name
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if (current.st_dev, current.st_ino, current.st_size) != (before.st_dev, before.st_ino, len(raw)):
                return WorkResult(target, 'changed', 'the receive-file identity changed before removal')
            os.unlink(name, dir_fd=parent)
    except FileNotFoundError:
        return WorkResult(target, 'absent', 'the original receive file is already absent')
    except TransferRefusal:
        return WorkResult(target, 'changed', 'the receive-file path no longer holds the original invitation')
    except PermissionError as exc:
        return WorkResult(target, 'deferred', f'the receive file is still held or inaccessible: {exc}')
    except OSError as exc:
        return WorkResult(target, 'failed', f'public receive-file cleanup: {exc}')
    return WorkResult(target, 'removed', 'the exact consumed receive invitation was removed', len(raw))


def receipt_payload(outcome_dict: dict[str, Any]) -> bytes:
    return (json.dumps(outcome_dict, indent=2, sort_keys=True) + '\n').encode('utf-8')


__all__ = [
    'PHASE_BOUND',
    'PHASE_ADOPTING',
    'PHASE_LISTENING',
    'PHASE_PUBLISHED',
    'PHASE_RECEIVED',
    'RECEIPT_DIRNAME',
    'STATE_FILENAME',
    'TRANSFER_DIRNAME',
    'ReceiveRequestState',
    'RequestCleanupPending',
    'certificate_pem',
    'find_request_states',
    'generate_request_identity',
    'new_receive_request',
    'parse_receive_request',
    'publish_receive_file',
    'read_receive_file',
    'receipt_path',
    'receipt_payload',
    'receive_file_bytes',
    'remove_receive_file_if_owned',
    'remove_request_state',
    'request_dir',
    'state_path',
    'transfer_root',
]
