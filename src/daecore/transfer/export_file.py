"""The export file: one encrypted container that a six-word code opens.

Version 1 is laid out as a fixed header followed by encrypted chunks::

    magic            8 bytes   b'DAECOREX'
    version          u16       EXPORT_FILE_VERSION
    kdf              u8        1 = Argon2id
    kdf_memory_kib   u32
    kdf_iterations   u32
    kdf_lanes        u32
    salt             16 bytes
    wrapped_key      48 bytes  the random payload key, sealed with AES-256-GCM under the code's key
    wrap_nonce       12 bytes
    stream_nonce     7 bytes
    chunk_bytes      u32
    chunks           AES-256-GCM; nonce = stream_nonce + u32 counter + u8 last-chunk flag

Integers are big-endian. The whole header is the associated data of every chunk, and the
fields before ``wrapped_key`` are the associated data of the key seal, so no header byte can
change unnoticed. The counter and the last-chunk flag in each nonce make a reordered, dropped,
truncated or extended body fail authentication (the STREAM construction). The header names
no device, date, count or length: nothing in the file is readable before the code is entered.

The code only unwraps the random payload key, so another way to unwrap it could be added
later without changing the body. Header values are checked against fixed bounds before any
key derivation, so a hostile file cannot make the importing device exhaust its memory.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import struct
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import BinaryIO

from daecore.transfer._eff_wordlist import WORDS
from daecore.transfer.contracts import TransferRefusal

EXPORT_FILE_VERSION = 1
"""The export file contract this Daecore writes; an importer refuses any newer one."""

MAGIC = b'DAECOREX'
KDF_ARGON2ID = 1
CODE_WORD_COUNT = 6

_LEAD = struct.Struct('>8sH')
_SEALED_FIELDS = struct.Struct('>8sHBIII16s')
_HEADER = struct.Struct('>8sHBIII16s48s12s7sI')
HEADER_BYTES = _HEADER.size
_KEY_BYTES = 32
_TAG_BYTES = 16
_SALT_BYTES = 16
_WRAP_NONCE_BYTES = 12
_STREAM_NONCE_BYTES = 7
_MAX_COUNTER = 0xFFFFFFFF

MAX_KDF_MEMORY_KIB = 1024 * 1024
MAX_KDF_ITERATIONS = 10
MAX_KDF_LANES = 8
CHUNK_BYTES = 1024 * 1024
MIN_CHUNK_BYTES = 1024
MAX_CHUNK_BYTES = 4 * 1024 * 1024

REPAIR_UPDATE = 'daecore update'

_WORD_POSITIONS = {word: position for position, word in enumerate(WORDS)}
_SEPARATORS = re.compile(r'[\s,\-]+')


@dataclass(frozen=True)
class KdfCost:
    """Argon2id cost: memory in KiB, passes and lanes."""

    memory_kib: int
    iterations: int
    lanes: int

    def within_bounds(self) -> bool:
        return (
            1 <= self.lanes <= MAX_KDF_LANES
            and 1 <= self.iterations <= MAX_KDF_ITERATIONS
            and 8 * self.lanes <= self.memory_kib <= MAX_KDF_MEMORY_KIB
        )


DEFAULT_KDF_COST = KdfCost(memory_kib=512 * 1024, iterations=8, lanes=4)
"""What export writes: about one second per derivation on the reference device (1.0 to 1.1 s,
measured 2026-11-15), so each guess at a lost file's code costs a second of work and half a
gibibyte of memory on top of the code's roughly 77 bits."""


class ExportCode:
    """The six words that open one export file, which never print by accident.

    ``str()`` and ``repr()`` are redacted, so a log line, an exception or a crash report that
    formats this value shows no word. Only :meth:`reveal` returns the words.
    """

    __slots__ = ('_words',)

    def __init__(self, words: Iterable[str]) -> None:
        words = tuple(words)
        if len(words) != CODE_WORD_COUNT or any(word not in _WORD_POSITIONS for word in words):
            raise ValueError('an export code is six words from the code list')
        self._words = words

    @classmethod
    def generate(cls) -> ExportCode:
        return cls(secrets.choice(WORDS) for _ in range(CODE_WORD_COUNT))

    def reveal(self) -> str:
        """The code as it is shown once: six lowercase words joined by hyphens."""
        return '-'.join(self._words)

    def __repr__(self) -> str:
        return 'ExportCode(<redacted>)'

    __str__ = __repr__


class CodeEntryError(ValueError):
    """Typed entry that is not a code; the message names a position, never a word."""


def parse_code(text: str) -> ExportCode:
    """Read a typed code: any case, with spaces, hyphens or commas between the words."""
    words = [word for word in _SEPARATORS.split(text.strip().lower()) if word]
    for position, word in enumerate(words, start=1):
        if word not in _WORD_POSITIONS:
            raise CodeEntryError(f"word {position} isn't in the code list")
    if len(words) != CODE_WORD_COUNT:
        raise CodeEntryError(f'the code has {CODE_WORD_COUNT} words; {len(words)} were entered')
    return ExportCode(words)


def _code_key(code: ExportCode, cost: KdfCost, salt: bytes) -> bytes:
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    try:
        return Argon2id(
            salt=salt, length=_KEY_BYTES, iterations=cost.iterations, lanes=cost.lanes,
            memory_cost=cost.memory_kib,
        ).derive(code.reveal().encode('ascii'))
    except UnsupportedAlgorithm as exc:
        raise TransferRefusal(
            'export_kdf_unsupported',
            "this device's encryption library cannot derive the file's key (Argon2id is missing)",
            repair=REPAIR_UPDATE,
        ) from exc


class ExportFileWriter:
    """Encrypt one plaintext stream into ``stream`` under a fresh payload key.

    The header is written at construction. Call :meth:`write` any number of times, then
    :meth:`finish` once, which writes the final chunk. A writer that is never finished leaves
    a body without its final chunk, which no reader accepts.
    """

    def __init__(
        self,
        stream: BinaryIO,
        code: ExportCode,
        *,
        cost: KdfCost = DEFAULT_KDF_COST,
        chunk_bytes: int = CHUNK_BYTES,
        on_bytes: Callable[[int], None] | None = None,
    ) -> None:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if not cost.within_bounds():
            raise ValueError('export key-derivation cost is outside the accepted bounds')
        if not MIN_CHUNK_BYTES <= chunk_bytes <= MAX_CHUNK_BYTES:
            raise ValueError('export chunk size is outside the accepted bounds')
        salt = secrets.token_bytes(_SALT_BYTES)
        payload_key = secrets.token_bytes(_KEY_BYTES)
        wrap_nonce = secrets.token_bytes(_WRAP_NONCE_BYTES)
        self._stream_nonce = secrets.token_bytes(_STREAM_NONCE_BYTES)
        sealed_fields = _SEALED_FIELDS.pack(
            MAGIC, EXPORT_FILE_VERSION, KDF_ARGON2ID, cost.memory_kib, cost.iterations,
            cost.lanes, salt,
        )
        wrapped = AESGCM(_code_key(code, cost, salt)).encrypt(wrap_nonce, payload_key, sealed_fields)
        self._header = (
            sealed_fields + wrapped + wrap_nonce + self._stream_nonce + struct.pack('>I', chunk_bytes)
        )
        self._aead = AESGCM(payload_key)
        self._stream = stream
        self._chunk_bytes = chunk_bytes
        self._buffer = bytearray()
        self._counter = 0
        self._finished = False
        stream.write(self._header)
        self._file_hash = hashlib.sha256(self._header)
        self._written = len(self._header)
        self._on_bytes = on_bytes
        if on_bytes:
            on_bytes(self._written)

    def write(self, data: bytes) -> None:
        if self._finished:
            raise ValueError('the export file is already finished')
        self._buffer += data
        # A full chunk is sealed as not-last only once more bytes are known to follow it.
        while len(self._buffer) > self._chunk_bytes:
            self._seal(bytes(self._buffer[:self._chunk_bytes]), last=False)
            del self._buffer[:self._chunk_bytes]

    def finish(self) -> str:
        """Seal the last chunk and return the digest of the complete ciphertext."""
        if self._finished:
            raise ValueError('the export file is already finished')
        self._seal(bytes(self._buffer), last=True)
        self._buffer.clear()
        self._finished = True
        return self._file_hash.hexdigest()

    def _seal(self, plaintext: bytes, *, last: bool) -> None:
        if self._counter > _MAX_COUNTER:
            raise ValueError('the export file exceeds its chunk-count limit')
        nonce = self._stream_nonce + struct.pack('>IB', self._counter, int(last))
        sealed = self._aead.encrypt(nonce, plaintext, self._header)
        self._stream.write(sealed)
        self._file_hash.update(sealed)
        self._counter += 1
        self._written += len(plaintext) + _TAG_BYTES
        if self._on_bytes:
            self._on_bytes(self._written)


@dataclass(frozen=True)
class ExportFileHeader:
    raw: bytes
    cost: KdfCost
    salt: bytes
    wrapped_key: bytes
    wrap_nonce: bytes
    stream_nonce: bytes
    chunk_bytes: int


def _not_an_export_file() -> TransferRefusal:
    return TransferRefusal('export_file_unrecognized', 'this is not a Daecore export file')


def read_header(stream: BinaryIO) -> ExportFileHeader:
    """Read and bound-check the header, deriving nothing."""
    lead = _read_up_to(stream, _LEAD.size)
    if len(lead) < _LEAD.size:
        raise _not_an_export_file()
    magic, version = _LEAD.unpack(lead)
    if magic != MAGIC:
        raise _not_an_export_file()
    if version > EXPORT_FILE_VERSION:
        raise TransferRefusal(
            'export_file_newer', 'this file was made by a newer Daecore; update this device',
            repair=REPAIR_UPDATE,
        )
    if version != EXPORT_FILE_VERSION:
        raise _not_an_export_file()
    rest = _read_up_to(stream, HEADER_BYTES - _LEAD.size)
    if len(rest) < HEADER_BYTES - _LEAD.size:
        raise TransferRefusal('export_file_damaged', 'the file is cut short')
    raw = lead + rest
    (_magic, _version, kdf, memory_kib, iterations, lanes, salt, wrapped_key, wrap_nonce,
     stream_nonce, chunk_bytes) = _HEADER.unpack(raw)
    cost = KdfCost(memory_kib=memory_kib, iterations=iterations, lanes=lanes)
    if kdf != KDF_ARGON2ID or not cost.within_bounds() or not MIN_CHUNK_BYTES <= chunk_bytes <= MAX_CHUNK_BYTES:
        raise TransferRefusal(
            'export_file_invalid', "the file's settings are outside what Daecore accepts",
        )
    return ExportFileHeader(raw, cost, salt, wrapped_key, wrap_nonce, stream_nonce, chunk_bytes)


class ExportFileReader:
    """Open one export file: read its header, take a code, then stream its plaintext."""

    def __init__(self, stream: BinaryIO, *, on_bytes: Callable[[int], None] | None = None) -> None:
        self.header = read_header(stream)
        self._stream = stream
        self._aead = None
        self.file_sha256: str | None = None
        self._on_bytes = on_bytes
        self.checked_bytes = len(self.header.raw)

    def unlock(self, code: ExportCode) -> None:
        """Unwrap the payload key, or refuse with ``export_code_wrong``. Each call derives once."""
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        header = self.header
        try:
            payload_key = AESGCM(_code_key(code, header.cost, header.salt)).decrypt(
                header.wrap_nonce, header.wrapped_key, header.raw[:_SEALED_FIELDS.size],
            )
        except InvalidTag as exc:
            raise TransferRefusal('export_code_wrong', "that code doesn't open this file") from exc
        self._aead = AESGCM(payload_key)

    def plaintext(self) -> Iterator[bytes]:
        """Yield each chunk's plaintext once it authenticates; the last one ends the stream."""
        from cryptography.exceptions import InvalidTag

        if self._aead is None:
            raise ValueError('the export file is still locked')
        header = self.header
        sealed_bytes = header.chunk_bytes + _TAG_BYTES
        digest = hashlib.sha256(header.raw)
        current = _read_up_to(self._stream, sealed_bytes)
        counter = 0
        while True:
            # Only a chunk with nothing after it may carry the last-chunk flag, so a body cut
            # at a chunk boundary or extended past its end fails authentication.
            following = _read_up_to(self._stream, sealed_bytes) if len(current) == sealed_bytes else b''
            last = not following
            if len(current) < _TAG_BYTES or counter > _MAX_COUNTER:
                raise _damaged()
            nonce = header.stream_nonce + struct.pack('>IB', counter, int(last))
            try:
                plaintext = self._aead.decrypt(nonce, current, header.raw)
            except InvalidTag as exc:
                raise _damaged() from exc
            digest.update(current)
            yield plaintext
            self.checked_bytes += len(current)
            if self._on_bytes:
                self._on_bytes(self.checked_bytes)
            if last:
                self.file_sha256 = digest.hexdigest()
                return
            counter += 1
            current = following


def _damaged() -> TransferRefusal:
    return TransferRefusal('export_file_damaged', 'the file is damaged or was changed after it was written')


def _read_up_to(stream: BinaryIO, size: int) -> bytes:
    parts: list[bytes] = []
    remaining = size
    while remaining:
        part = stream.read(remaining)
        if not part:
            break
        parts.append(part)
        remaining -= len(part)
    return b''.join(parts)


__all__ = [
    'CHUNK_BYTES',
    'CODE_WORD_COUNT',
    'DEFAULT_KDF_COST',
    'EXPORT_FILE_VERSION',
    'HEADER_BYTES',
    'MAX_KDF_ITERATIONS',
    'MAX_KDF_LANES',
    'MAX_KDF_MEMORY_KIB',
    'CodeEntryError',
    'ExportCode',
    'ExportFileHeader',
    'ExportFileReader',
    'ExportFileWriter',
    'KdfCost',
    'parse_code',
    'read_header',
]
