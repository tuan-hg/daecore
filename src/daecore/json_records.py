"""Shared JSON-record rendering for parsers and admission sampling."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from daecore.input_budget import charge


def iter_json_record_fields(
    record: Any,
    prefix: str = '',
    max_depth: int = 4,
) -> Iterator[str]:
    """Yield a JSON record as embed-friendly ``key: value`` fields.

    Nested dictionaries use dot-notation keys and lists use indexed keys. The
    iterator lets bounded consumers stop without materializing the remaining
    fields of a wide record.
    """
    if max_depth <= 0:
        yield f'{prefix}: <truncated>'
        return
    if not isinstance(record, dict):
        yield f'{prefix}: {record}'
        return
    for key, value in record.items():
        charge(allocation=256 + (len(prefix) + len(str(key))) * 4, objects=1)
        full_key = f'{prefix}.{key}' if prefix else str(key)
        if isinstance(value, dict):
            yield from iter_json_record_fields(value, full_key, max_depth - 1)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                charge(allocation=256 + (len(full_key) + 24) * 4, objects=1)
                indexed_key = f'{full_key}[{index}]'
                if isinstance(item, dict):
                    yield from iter_json_record_fields(
                        item,
                        indexed_key,
                        max_depth - 1,
                    )
                else:
                    yield f'{indexed_key}: {item}'
        elif value is not None:
            yield f'{full_key}: {value}'
