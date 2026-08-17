"""Sealing for content-bearing telemetry lines and retained roll segments.

Content-bearing telemetry (raw query text and its derived candidate rows)
never rests in plaintext. Live log lines are sealed one record per line:

    dtl1:<base64(nonce || AES-256-GCM(plaintext line))>

Rolls graduating out of the rotation ring are already encrypted. They move
unchanged into ``<log>.archive/`` under a content-hash filename. This keeps
rotation cheap, makes retries idempotent, and avoids ever reopening query
text on the write path.

Both forms use the one installation-global telemetry key
(:func:`daecore.security.keys.derive_telemetry_key`), a domain separated
from every store and index key. The key is resolved lazily from the
platform keystore (get-only, never minting) and cached per process;
``configure_telemetry_key`` overrides resolution for tests and explicit
no-key scenarios. All sealing is fail-soft for writers: a missing key or a
crypto failure drops the telemetry write, never the caller's operation.

Durability contract: line appends are not fsynced (an OS crash may lose
the unsynced tail, and a torn tail line is skipped on ordinary reads).
Archive publication is a same-filesystem atomic move. A failed move leaves
the source roll in place for retry; a repeated move of identical bytes
converges on the same archive member.
"""
from __future__ import annotations

import base64
import hashlib
import os
import threading
from pathlib import Path

TELEMETRY_LINE_PREFIX = 'dtl1:'
_LINE_AAD = b'daecore-telemetry-line-v1'
_NONCE_BYTES = 12
ARCHIVE_DIR_SUFFIX = '.archive'
ARCHIVE_SEGMENT_SUFFIX = '.jsonl.enc'


class TelemetrySealError(RuntimeError):
    """A telemetry sealing operation could not complete."""


def _aesgcm(key: bytes):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if not isinstance(key, bytes | bytearray) or len(key) != 32:
        raise TelemetrySealError('telemetry key must be exactly 32 bytes')
    return AESGCM(bytes(key))


class _KeyState:
    """Process-cached telemetry key: configured explicitly or resolved once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._configured = False
        self._resolved = False
        self._key: bytes | None = None

    def configure(self, key: bytes | None) -> None:
        if key is not None and (not isinstance(key, bytes | bytearray) or len(key) != 32):
            raise ValueError('telemetry key must be exactly 32 bytes or None')
        with self._lock:
            self._configured = True
            self._key = None if key is None else bytes(key)

    def reset(self) -> None:
        with self._lock:
            self._configured = False
            self._resolved = False
            self._key = None

    def current(self) -> bytes | None:
        with self._lock:
            if self._configured or self._resolved:
                return self._key
        resolved = self._resolve()
        with self._lock:
            if not self._configured and not self._resolved:
                self._resolved = True
                self._key = resolved
            return self._key

    @staticmethod
    def _resolve() -> bytes | None:
        # Function-scoped: observability stays module-level independent of the
        # security layer; this is a get-only probe that never mints material.
        try:
            from daecore.security import sqlcipher_keystore
            from daecore.security.keys import derive_telemetry_key

            verdict = sqlcipher_keystore.resolve_key(
                create=False,
                existing_store=True,
            )
            if verdict.key is None:
                return None
            return derive_telemetry_key(verdict.key)
        except Exception:  # noqa: BLE001 - key unavailability is a soft state
            return None


_KEY_STATE = _KeyState()


def configure_telemetry_key(key: bytes | None) -> None:
    """Pin the telemetry key for this process (None = explicitly unavailable)."""
    _KEY_STATE.configure(key)


def reset_telemetry_key() -> None:
    """Drop any configured or cached key so the next use resolves fresh."""
    _KEY_STATE.reset()


def telemetry_key() -> bytes | None:
    """The process telemetry key, or None when no keystore tier can supply one."""
    return _KEY_STATE.current()


def seal_line(plaintext_line: str, key: bytes) -> str:
    """Seal one telemetry record (no trailing newline) into an envelope line."""
    try:
        nonce = os.urandom(_NONCE_BYTES)
        ciphertext = _aesgcm(key).encrypt(
            nonce,
            plaintext_line.encode('utf-8'),
            _LINE_AAD,
        )
        body = base64.b64encode(nonce + ciphertext).decode('ascii')
        return TELEMETRY_LINE_PREFIX + body
    except TelemetrySealError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize crypto backend failures
        raise TelemetrySealError('telemetry line could not be sealed') from exc


def is_sealed_line(line: str) -> bool:
    return line.startswith(TELEMETRY_LINE_PREFIX)


def open_line(line: str, key: bytes | None) -> str | None:
    """Open one sealed line; None on any mismatch, tamper, or missing key."""
    if not is_sealed_line(line) or key is None:
        return None
    try:
        raw = base64.b64decode(
            line[len(TELEMETRY_LINE_PREFIX):].strip().encode('ascii'),
            validate=True,
        )
        if len(raw) <= _NONCE_BYTES:
            return None
        plaintext = _aesgcm(key).decrypt(
            raw[:_NONCE_BYTES],
            raw[_NONCE_BYTES:],
            _LINE_AAD,
        )
        return plaintext.decode('utf-8')
    except Exception:  # noqa: BLE001 - unreadable telemetry is skipped, not fatal
        return None


def archive_dir(base_path: Path) -> Path:
    """The archive directory holding graduated segments for one logical log."""
    base_path = Path(base_path)
    return base_path.parent / (base_path.name + ARCHIVE_DIR_SUFFIX)


def archive_segment_paths(base_path: Path) -> tuple[Path, ...]:
    """Existing content-addressed archive segments in deterministic order."""
    root = archive_dir(base_path)
    if not root.is_dir():
        return ()
    return tuple(sorted(root.glob('*' + ARCHIVE_SEGMENT_SUFFIX)))


def _read_sealed_segment(
    path: Path,
    *,
    collect_lines: bool = True,
) -> tuple[str, list[str]]:
    """Return the exact-byte digest and non-empty sealed lines for ``path``."""
    digest = hashlib.sha256()
    lines: list[str] = []
    try:
        with Path(path).open('rb') as handle:
            for line_number, raw in enumerate(handle, start=1):
                digest.update(raw)
                body = raw.rstrip(b'\r\n')
                if not body.strip():
                    continue
                try:
                    line = body.decode('ascii')
                except UnicodeDecodeError as exc:
                    raise TelemetrySealError(
                        f'archive source {Path(path).name} line {line_number} '
                        'is not a sealed telemetry line'
                    ) from exc
                if not is_sealed_line(line):
                    raise TelemetrySealError(
                        f'archive source {Path(path).name} line {line_number} '
                        'contains unsealed telemetry'
                    )
                try:
                    envelope = base64.b64decode(
                        line[len(TELEMETRY_LINE_PREFIX):].encode('ascii'),
                        validate=True,
                    )
                except ValueError as exc:
                    raise TelemetrySealError(
                        f'archive source {Path(path).name} line {line_number} '
                        'contains a malformed sealed envelope'
                    ) from exc
                if len(envelope) <= _NONCE_BYTES:
                    raise TelemetrySealError(
                        f'archive source {Path(path).name} line {line_number} '
                        'contains a malformed sealed envelope'
                    )
                if collect_lines:
                    lines.append(line)
    except TelemetrySealError:
        raise
    except OSError as exc:
        raise TelemetrySealError(
            f'archive segment unreadable: {Path(path).name}'
        ) from exc
    return digest.hexdigest(), lines


def archive_sealed_segment(
    segment: Path,
    *,
    base_path: Path,
) -> Path:
    """Atomically graduate an already-sealed roll into retained history.

    The source is validated before publication. Its SHA-256 names the target,
    so retrying identical bytes cannot create duplicate archive members.
    Successful publication consumes the source; any publication failure
    leaves it in place for the rotation layer to retry later.
    """
    segment = Path(segment)
    digest, _lines = _read_sealed_segment(segment, collect_lines=False)
    target_dir = archive_dir(base_path)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f'{digest}{ARCHIVE_SEGMENT_SUFFIX}'
    if segment == target:
        return target
    if target.exists():
        existing_digest, _existing_lines = _read_sealed_segment(
            target,
            collect_lines=False,
        )
        if existing_digest != digest:
            raise TelemetrySealError(
                f'archive segment content hash differs from its name: {target.name}'
            )
        segment.unlink()
        return target
    os.replace(segment, target)
    return target


def read_archive_segment_lines(path: Path) -> list[str]:
    """Read one archive segment as sealed lines and verify its content hash."""
    path = Path(path)
    digest, lines = _read_sealed_segment(path)
    expected_name = f'{digest}{ARCHIVE_SEGMENT_SUFFIX}'
    if path.name != expected_name:
        raise TelemetrySealError(
            f'archive segment content hash differs from its name: {path.name}'
        )
    return lines


def clear_archive(base_path: Path) -> int:
    """Remove every archive segment (deliberate telemetry reset only)."""
    removed = 0
    for segment in archive_segment_paths(base_path):
        segment.unlink(missing_ok=True)
        removed += 1
    root = archive_dir(base_path)
    if root.is_dir():
        try:
            root.rmdir()
        except OSError:
            pass
    return removed


__all__ = [
    'ARCHIVE_SEGMENT_SUFFIX',
    'TELEMETRY_LINE_PREFIX',
    'TelemetrySealError',
    'archive_sealed_segment',
    'archive_dir',
    'archive_segment_paths',
    'clear_archive',
    'configure_telemetry_key',
    'is_sealed_line',
    'open_line',
    'read_archive_segment_lines',
    'reset_telemetry_key',
    'seal_line',
    'telemetry_key',
]
