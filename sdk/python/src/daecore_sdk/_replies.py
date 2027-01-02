"""Convert Daecore's JSON responses to dictionaries and errors."""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from typing import Any

from ._errors import DaecoreError, error_from_daecore
from ._version import MADE_FROM, __version__

META = 'io.modelcontextprotocol/'
MADE_FOR = f'daecore-sdk {__version__} was made for Daecore {MADE_FROM}.'


class Reply(dict[str, Any]):
    """A dictionary whose ``KeyError`` names the Daecore version, because a newer Daecore can leave out a key."""

    daecore_version = ''

    def __missing__(self, key: object) -> Any:
        raise KeyError(f'Daecore {self.daecore_version} did not include {key!r} in this reply. {MADE_FOR}')


def read_response(response: dict[str, Any]) -> tuple[Any, DaecoreError | None]:
    """Return the tool's reply, or ``None`` and the error if the call failed."""
    if error := response.get('error'):
        data = error.get('data')
        return None, error_from_daecore(error.get('message', ''), data if isinstance(data, dict) else {})
    try:
        text = response['result']['content'][0]['text']
        reply = json.loads(text, object_hook=_reply_type(daecore_version(response)))
        error = reply.get('error')
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None, error_from_daecore('Daecore sent a response that this package cannot read.', {})
    if error is None:
        return reply, None
    return None, error_from_daecore(error['message'], error, reply)


def _reply_type(version: str) -> Callable[[dict[str, Any]], Reply]:
    def convert(value: dict[str, Any]) -> Reply:
        reply = Reply(value)
        reply.daecore_version = version
        return reply

    return convert


def daecore_version(response: dict[str, Any]) -> str:
    """Return the version of the Daecore that sent a response. Error responses do not include it."""
    info = response.get('result', {}).get('_meta', {}).get(META + 'serverInfo', {})
    return str(info.get('version', ''))


def version_numbers(version: str) -> tuple[int, ...]:
    """Convert a version to numbers for a comparison. An unreadable version counts as newer than any other."""
    found = re.match(r'(\d+)\.(\d+)\.(\d+)', version)
    return tuple(map(int, found.groups())) if found else (sys.maxsize,)
