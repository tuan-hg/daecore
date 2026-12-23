"""Small vocabulary files with the rules of the search model's own."""
from __future__ import annotations

import json
import random
from pathlib import Path

SPACE = '\u2581'  # how the vocabulary writes a space
TEMPLATE = ('<pad>', '<eos>', '<bos>', '<unk>')


def _added(number: int, content: str) -> dict:
    return {'id': number, 'content': content, 'single_word': False, 'lstrip': False, 'rstrip': False,
            'normalized': False, 'special': content in TEMPLATE}


def write_vocabulary(path: Path, merges, *, letters: str, added=()) -> dict[str, int]:
    """Write a tokenizer.json whose pieces are the letters, every byte and what the merges make. Returns their ids."""
    pieces = [*TEMPLATE, *letters, *(f'<0x{byte:02X}>' for byte in range(256)), *(left + right for left, right in merges)]
    ids = {piece: number for number, piece in enumerate(dict.fromkeys(pieces))}
    after = [piece for piece in added if piece not in ids]
    numbers = {piece: ids[piece] if piece in ids else len(ids) + after.index(piece) for piece in (*TEMPLATE, *added)}
    single = [{'SpecialToken': {'id': '<bos>', 'type_id': 0}}, {'Sequence': {'id': 'A', 'type_id': 0}},
              {'SpecialToken': {'id': '<eos>', 'type_id': 0}}]
    path.write_text(json.dumps({
        'version': '1.0', 'truncation': None,
        'padding': {'strategy': 'BatchLongest', 'direction': 'Right', 'pad_to_multiple_of': None, 'pad_id': ids['<pad>'],
                    'pad_type_id': 0, 'pad_token': '<pad>'},
        'added_tokens': [_added(number, piece) for piece, number in numbers.items()],
        'normalizer': {'type': 'Replace', 'pattern': {'String': ' '}, 'content': SPACE},
        'pre_tokenizer': {'type': 'Split', 'pattern': {'String': ' '}, 'behavior': 'MergedWithPrevious', 'invert': False},
        'post_processor': {'type': 'TemplateProcessing', 'single': single, 'pair': single, 'special_tokens': {
            piece: {'id': piece, 'ids': [ids[piece]], 'tokens': [piece]} for piece in ('<bos>', '<eos>')}},
        'decoder': None,
        'model': {'type': 'BPE', 'dropout': None, 'unk_token': '<unk>', 'continuing_subword_prefix': None,
                  'end_of_word_suffix': None, 'fuse_unk': True, 'byte_fallback': True, 'ignore_merges': False,
                  'vocab': ids, 'merges': [list(pair) for pair in merges]},
    }), encoding='utf-8')
    return ids


def word_merges(*words: str) -> list[tuple[str, str]]:
    """The pairs that make each word one piece, letter by letter."""
    return list(dict.fromkeys((word[:end], word[end]) for word in words for end in range(1, len(word))))


def random_merges(draw: random.Random, letters: str, count: int) -> list[tuple[str, str]]:
    """Pairs of letters and of earlier pairs, so that merges overlap, nest and make the same piece in several ways."""
    known, merges = list(letters), {}
    while len(merges) < count:
        pair = draw.choice(known), draw.choice(known)
        if pair not in merges and len(pair[0] + pair[1]) < 9:
            merges[pair] = None
            known.append(pair[0] + pair[1])
    return list(merges)
