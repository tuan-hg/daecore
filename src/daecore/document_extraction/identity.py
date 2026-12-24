"""Which decoder reads a native format, known before any read."""
from __future__ import annotations

from functools import cache
from importlib.metadata import PackageNotFoundError, version

from daecore.document_formats import READER_PACKAGES

# Raised when a format's reader returns something else for the same bytes: only that format's files are read again.
_CONTRACTS = {'pdf': 2, 'html': 2, 'docx': 2, 'pptx': 2}


@cache
def package_identity(format: str) -> dict:
    """The reader's class, contract and the version of each package it reads with; a package that is not installed
    has none, so installing it changes the identity."""
    return {'class': 'native_text', 'contract': _CONTRACTS[format],
            'provider': {name: _installed(name) for name in READER_PACKAGES[format]}}


def _installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None
