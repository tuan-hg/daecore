"""The same source bytes at the decoder, code-name and mirrored note boundaries."""
from codecs import BOM_UTF8, BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_BE, BOM_UTF32_LE
from dataclasses import dataclass


@dataclass(frozen=True)
class TextCase:
    name: str
    raw: bytes
    text: str
    encoding: str
    tokens: tuple[str, ...] | None
    replaced: tuple[int, ...] = ()


NOTE = '# café 🧭\r\n\r\nsafe_name �\r\n'
# Only the first byte of é lies in a 16 KiB head.
BOUNDARY_TEXT = ' ' * (16 * 1024 - 1) + 'é safe_name'
MARKED_ENCODINGS = (
    (BOM_UTF16_LE, 'utf-16-le'), (BOM_UTF16_BE, 'utf-16-be'),
    (BOM_UTF32_LE, 'utf-32-le'), (BOM_UTF32_BE, 'utf-32-be'),
)


def _damaged_cases(mark: bytes, encoding: str) -> tuple[TextCase, ...]:
    prefix = '🧭\r\n�'
    suffix = 'café safe_name'
    start = mark + prefix.encode(encoding)
    high_surrogate = '\ud800'.encode(encoding, errors='surrogatepass')
    low_surrogate = '\udfff'.encode(encoding, errors='surrogatepass')
    return (
        TextCase(f'truncated-marked-unit-{encoding}', start + 'X'.encode(encoding)[:-1],
                 prefix + '�', encoding, None, (4,)),
        TextCase(f'unpaired-surrogate-{encoding}', start + high_surrogate + suffix.encode(encoding),
                 prefix + '�' + suffix, encoding, None, (4,)),
        TextCase(f'damage-after-mark-{encoding}', mark + low_surrogate + suffix.encode(encoding),
                 '�' + suffix, encoding, None, (0,)),
    )


TEXT_CASES = (
    *(TextCase(encoding, mark + NOTE.encode(encoding), NOTE, encoding, ('café', 'safe_name'))
      for mark, encoding in ((b'', 'utf-8'), *MARKED_ENCODINGS)),
    TextCase('utf-8-bom', BOM_UTF8 + NOTE.encode(), NOTE, 'utf-8', ('café', 'safe_name')),
    TextCase('second-mark-is-text', BOM_UTF8 * 2 + b'safe_name', '\ufeffsafe_name', 'utf-8', ('safe_name',)),
    TextCase('head-boundary', BOUNDARY_TEXT.encode(), BOUNDARY_TEXT, 'utf-8', ('safe_name', 'é')),
    *(case for mark, encoding in MARKED_ENCODINGS for case in _damaged_cases(mark, encoding)),
    TextCase('literal-and-errors', '🧭\r\n�'.encode() + b'\xe2\x82X\xff', '🧭\r\n��X�', 'utf-8', None, (4, 6)),
    TextCase('unmarked-nul', b'A\x00B\x00', 'A\x00B\x00', 'utf-8', None),
    TextCase('marked-nul', BOM_UTF16_BE + 'A\x00B'.encode('utf-16-be'), 'A\x00B', 'utf-16-be', None),
)
