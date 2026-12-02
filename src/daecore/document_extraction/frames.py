"""Numbered messages on the decoder's buffered binary pipes. EOF between messages is a process exit."""
from __future__ import annotations

import struct

from daecore.document_extraction import limits
from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES
from daecore.input_budget import document_input_limit

# A format or control tag, a request number and the byte length, all fixed width.
HEADER = struct.Struct('!8sII')
READY = b'ready'
RESULT = b'result'
_FORMATS = {suffix.encode('ascii'): suffix for suffix in DOCUMENT_EXTRACTION_SUFFIXES}


class InvalidFrame(ValueError):
    """The stream cannot be used again after this message."""


def send(stream, tag, number, body=b''):
    stream.write(HEADER.pack(tag, number, len(body)))
    stream.write(body)
    stream.flush()


def _header(stream, number):
    header = stream.read(HEADER.size)
    if not header:
        raise EOFError
    if len(header) != HEADER.size:
        raise InvalidFrame('truncated decoder frame header')
    tag, received, size = HEADER.unpack(header)
    if received != number:
        raise InvalidFrame('wrong decoder request number')
    return tag.rstrip(b'\0'), size


def _body(stream, size, limit):
    if size > limit:
        raise InvalidFrame('decoder frame exceeds its byte limit')
    body = stream.read(size)
    if len(body) != size:
        raise InvalidFrame('truncated decoder frame body')
    return body


def receive(stream, tag, number):
    received, size = _header(stream, number)
    if received != tag:
        raise InvalidFrame('unexpected decoder frame type')
    return _body(stream, size, 0 if tag == READY else limits.RESULT_BYTES)


def request(stream, number):
    tag, size = _header(stream, number)
    if tag not in _FORMATS:
        raise InvalidFrame('unknown decoder request format')
    suffix = _FORMATS[tag]
    return suffix, _body(stream, size, document_input_limit(suffix))
