"""Which decoder reads a native format, known before any read."""
from __future__ import annotations

import sys
from functools import cache
from importlib.metadata import PackageNotFoundError, version

from daecore.document_extraction.level import POLICY_REVISION
from daecore.document_formats import READER_PACKAGES

# Raised when a format's reader returns something else for the same bytes: only that format's files are read again.
_CONTRACTS = {'pdf': 2, 'html': 4, 'docx': 6, 'pptx': 4}
_LEVELS = {'win32': 'windows-appcontainer-job', 'linux': 'linux-seccomp', 'darwin': 'macos-sandbox'}


@cache
def package_identity(format: str) -> dict:
    """The reader's class, contract and the version of each package it reads with; a package that is not installed
    has none, so installing it changes the identity."""
    return {'class': 'native_text', 'contract': _CONTRACTS[format],
            'provider': {name: _installed(name) for name in READER_PACKAGES[format]}}


def decoder_identity(format: str) -> dict:
    """The reader with the sandbox it runs in. A change of either reads the files again."""
    return {**package_identity(format), 'level': _LEVELS.get(sys.platform, 'unavailable'), 'policy_revision': POLICY_REVISION}


def _installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None
