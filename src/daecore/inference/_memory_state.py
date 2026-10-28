"""Bounded memory-accounting journal; its caller holds native execution.

There is one permanent mapping, two checksummed publication slots, and no
timer or cleanup thread. The execution lease serializes every publisher.
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import weakref
import zlib

_SCHEMA = 1
_FILENAME = 'model-memory.state'
_SLOT_BYTES = 2 * 1024 * 1024
_HEADER = struct.Struct('<QII')
_ADMISSION_ROWS = 128
_ADMISSION_BYTES = 2048
_FILE_BYTES = 2 * _SLOT_BYTES + 8 + _ADMISSION_ROWS * _ADMISSION_BYTES


def _release(mapping, descriptor):
    mapping.close()
    os.close(descriptor)


def _newest(read):
    """The newest slot whose checksum matches, as (sequence, slot, body), or None.

    A writer fills the other slot before its header, so a reader racing it
    sees that slot fail its checksum and keeps the previous record.
    """
    slots = []
    for slot in range(2):
        offset = slot * _SLOT_BYTES
        sequence, length, checksum = _HEADER.unpack(read(offset, _HEADER.size))
        if sequence and 0 < length <= _SLOT_BYTES - _HEADER.size:
            body = read(offset + _HEADER.size, length)
            if zlib.crc32(body) == checksum:
                slots.append((sequence, slot, body))
    return max(slots) if slots else None


def _decode(body):
    state = json.loads(body)
    if (not isinstance(state, dict) or state.get('schema') != _SCHEMA
            or not isinstance(state.get('devices'), dict) or not isinstance(state.get('estimates'), dict)):
        raise RuntimeError('Invalid model memory journal')
    return state


def read_journal(directory):
    """The newest published state, or None before any; never creates, maps or changes the file."""
    try:
        with open(directory / _FILENAME, 'rb') as handle:
            # A worker creates the file before sizing it; any other size is damage, which writers refuse too.
            length = os.fstat(handle.fileno()).st_size
            if length == 0:
                return None
            if length != _FILE_BYTES:
                raise RuntimeError('Invalid model memory journal size')

            def read(offset, size):
                handle.seek(offset)
                return handle.read(size)

            newest = _newest(read)
    except FileNotFoundError:
        return None
    return None if newest is None else _decode(newest[2])


class MemoryState:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self._descriptor = os.open(directory / _FILENAME,
                                   os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
        try:
            size = os.fstat(self._descriptor).st_size
            if size == 0:
                os.ftruncate(self._descriptor, _FILE_BYTES)
            elif size != _FILE_BYTES:
                raise RuntimeError('Invalid model memory journal size')
            self._mapping = mmap.mmap(self._descriptor, _FILE_BYTES)
        except BaseException:
            os.close(self._descriptor)
            raise
        # A finalizer, unlike __del__, runs at exit while modules are intact.
        weakref.finalize(self, _release, self._mapping, self._descriptor)

    def read(self):
        newest = _newest(lambda offset, size: self._mapping[offset:offset + size])
        if newest is None:
            for slot in (1, 0):
                if not any(self._mapping[slot * _SLOT_BYTES:(slot + 1) * _SLOT_BYTES]):
                    self._sequence, self._slot = 0, slot
                    return {'schema': _SCHEMA, 'devices': {}, 'estimates': {}}
            raise RuntimeError('Model memory journal has no complete record')
        self._sequence, self._slot, body = newest
        return _decode(body)

    def write(self, state):
        body = json.dumps(state, separators=(',', ':'), allow_nan=False).encode()
        if len(body) > _SLOT_BYTES - _HEADER.size:
            raise RuntimeError('Model memory journal is full')
        offset = (1 - self._slot) * _SLOT_BYTES
        self._mapping[offset + _HEADER.size:offset + _HEADER.size + len(body)] = body
        self._mapping[offset:offset + _HEADER.size] = _HEADER.pack(self._sequence + 1, len(body), zlib.crc32(body))

    def record_admission(self, payload):
        """One bounded telemetry slot per admission, including detached/background work."""
        base = 2 * _SLOT_BYTES
        sequence = struct.unpack_from('<Q', self._mapping, base)[0] + 1
        # Reserve first: a crashed writer may leave a gap, never reuse a receipt id.
        struct.pack_into('<Q', self._mapping, base, sequence)
        receipt = dict(payload, sequence=sequence)
        body = json.dumps(receipt, separators=(',', ':'), allow_nan=False).encode()
        if len(body) > _ADMISSION_BYTES - _HEADER.size:
            # Keep all numerical evidence if a platform supplies unusually long labels.
            def label(value, limit):
                # Bound the JSON bytes, including escapes for Unicode/control characters.
                value = str(value)[:limit]
                while len(json.dumps(value).encode()) > limit:
                    value = value[:-1]
                return value
            receipt = {key: label(value, 128) if isinstance(value, str) else value for key, value in receipt.items()}
            receipt['sources'] = [label(value, 64) for value in receipt.get('sources', ())[:4]]
            receipt['labels_truncated'] = True
            body = json.dumps(receipt, separators=(',', ':'), allow_nan=False).encode()
        if len(body) > _ADMISSION_BYTES - _HEADER.size:
            raise ValueError('Admission evidence exceeds the bounded receipt schema')
        offset = base + 8 + (sequence % _ADMISSION_ROWS) * _ADMISSION_BYTES
        self._mapping[offset + _HEADER.size:offset + _HEADER.size + len(body)] = body
        self._mapping[offset:offset + _HEADER.size] = _HEADER.pack(sequence, len(body), zlib.crc32(body))
        return json.loads(body)

    def admissions(self):
        result = []
        for slot in range(_ADMISSION_ROWS):
            offset = 2 * _SLOT_BYTES + 8 + slot * _ADMISSION_BYTES
            sequence, length, checksum = _HEADER.unpack_from(self._mapping, offset)
            if sequence and 0 < length <= _ADMISSION_BYTES - _HEADER.size:
                body = self._mapping[offset + _HEADER.size:offset + _HEADER.size + length]
                if zlib.crc32(body) == checksum:
                    result.append(json.loads(body))
        return sorted(result, key=lambda row: row['sequence'])
