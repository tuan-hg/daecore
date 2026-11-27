"""Bounded lookups between captured bytes and normalized document characters."""
from array import array
from bisect import bisect_left, bisect_right

from daecore.text_decoding import BOM_ENCODINGS, DecodedText

_BLOCK = 512
_CONTINUATIONS = bytes(range(0x80, 0xC0))


def _character_widths(utf8: bytes, encoding: str, stride: int) -> bytes:
    """Translate each UTF-8 leading byte to the scalar's width in the source encoding."""
    if encoding == 'utf-8':
        table = bytearray([1] * 192 + [2] * 32 + [3] * 16 + [4] * 16)
    elif stride == 2:
        # Supplementary characters (four-byte UTF-8) need a UTF-16 surrogate pair.
        table = bytearray([2] * 240 + [4] * 16)
    else:
        table = bytearray([4] * 256)
    # Preserve CR and LF as distinct markers until a pair can take one position.
    table[13], table[10] = 13, 10
    widths = utf8.translate(table, _CONTINUATIONS).replace(b'\r\n', bytes([2 * stride]))
    single = bytes([stride])
    return widths.replace(b'\r', single).replace(b'\n', single)


class RawPositions:
    """One width per normalized character, or just a stride for uniform ASCII text."""

    def __init__(self, raw: bytes, decoded: DecodedText, normalized: str):
        encoding = decoded.encoding
        assert encoding is not None  # Only complete inputs have raw positions.
        self.start = next((len(mark) for mark, codec in BOM_ENCODINGS
                           if codec == encoding and raw.startswith(mark)), 0)
        self.end = len(raw)
        self.damaged = array('Q')
        self.stride = len(' '.encode(encoding))
        self.widths = b''
        self.checkpoints = array('Q', [self.start])
        text = decoded.text
        if text.isascii() and '\r' not in text:
            return

        utf8 = raw[self.start:] if encoding == 'utf-8' and not decoded.replaced_count else text.encode('utf-8')
        self.widths = _character_widths(utf8, encoding, self.stride)
        self.stride = 0
        if decoded.replaced_count:
            self.widths = bytearray(self.widths)
            literal = '\ufffd'.encode(encoding)
            cursor, offset = 0, self.start
            while (index := normalized.find('\ufffd', cursor)) >= 0:
                offset += sum(memoryview(self.widths)[cursor:index])
                if not raw.startswith(literal, offset):
                    self.widths[index] = self._error_width(raw, offset, encoding)
                    self.damaged.append(index)
                offset += self.widths[index]
                cursor = index + 1
        offset = self.start
        for start in range(0, len(self.widths), _BLOCK):
            block = self.widths[start:start + _BLOCK]
            offset += sum(block)
            if len(block) == _BLOCK:
                self.checkpoints.append(offset)
        if offset != self.end or len(self.damaged) != decoded.replaced_count:
            raise ValueError('raw positions disagree with the decoded input')

    @staticmethod
    def _error_width(raw: bytes, offset: int, encoding: str) -> int:
        # Ask the same codec which bytes made this replacement. Eight bytes
        # include any following UTF unit, even for marked UTF-32.
        try:
            raw[offset:offset + 8].decode(encoding)
        except UnicodeDecodeError as error:
            if error.start:
                raise ValueError('decode error is outside its recorded position') from error
            return error.end
        raise ValueError('missing decode error at replacement position')

    def byte(self, position: int) -> int:
        if self.stride:
            return self.start + position * self.stride
        block = position // _BLOCK
        return self.checkpoints[block] + sum(self.widths[block * _BLOCK:position])

    def character(self, offset: int) -> int:
        if not self.start <= offset <= self.end:
            raise ValueError('raw byte offset is outside the decoded text')
        if self.stride:
            position, remainder = divmod(offset - self.start, self.stride)
            if remainder == 0:
                return position
        else:
            block = bisect_right(self.checkpoints, offset) - 1
            position = block * _BLOCK
            boundary = self.checkpoints[block]
            while boundary < offset:
                boundary += self.widths[position]
                position += 1
            if boundary == offset:
                return position
        raise ValueError('raw byte offset splits an encoded character or normalized line ending')

    def segments(self, start: int, end: int):
        """Document intervals whose raw spelling either decoded or needed replacement."""
        cursor = start
        index = bisect_left(self.damaged, start)
        while index < len(self.damaged) and self.damaged[index] < end:
            damaged = self.damaged[index]
            if cursor < damaged:
                yield cursor, damaged, False
            cursor = damaged + 1
            index += 1
            while cursor < end and index < len(self.damaged) and self.damaged[index] == cursor:
                cursor += 1
                index += 1
            yield damaged, cursor, True
        if cursor < end or start == end:
            yield cursor, end, False
