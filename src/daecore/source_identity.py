"""The shared grammar of an installation-local native source identity."""
from __future__ import annotations

import re

SOURCE_ID_PREFIX = 'src_'
_SOURCE_ID = re.compile(r'src_[0-9a-f]{32}\Z')


def is_native_source_id(value: object) -> bool:
    """Whether a persisted value has the shape of a local source identity."""
    return isinstance(value, str) and _SOURCE_ID.fullmatch(value) is not None
