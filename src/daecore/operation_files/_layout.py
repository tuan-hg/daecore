"""The names inside a work folder. Every release that shares a home relies on them, so none may change."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

WORK_FOLDER = 'work'

# One operation's group is a folder named after its kind and an identity.
GROUP = re.compile(r'([a-z][a-z0-9-]{0,31})-([0-9a-f]{32}|[0-9a-f]{64})\Z')
CONTROL = 'control.json'
PAYLOAD = 'payload'
LEASE_LOCK = '.lease.lock'
OWNER_LOCK = '.owner.lock'

# A staged file on its way to its final name, or the lock of a work folder outside the home.
STAGED = re.compile(r'(?:atomic-file|publication-lock)-[0-9a-f]{32}\.tmp\Z')
ALLOCATION_LOCK = '.allocation.lock'
PUBLICATION_LOCK = '.publication.lock'
CURSOR = '.cursor'
REGISTRY = '.publication-roots.json'
OWNER = '.publication-owner.json'
WITHDRAWN = '.withdrawn'


def interrupted_write(name: str, record: str) -> bool:
    """Whether ``name`` is the temporary that an interrupted write of ``record`` leaves beside it."""
    return name.startswith(f'.{record}.') and name.endswith('.tmp')


def external_folder_name(home: Path) -> str:
    """The name of every work folder that ``home`` keeps outside itself."""
    identity = os.path.normcase(str(home.resolve())).encode('utf-8')
    return '.daecore-work-' + hashlib.sha256(identity).hexdigest()[:16]


def external_lock_name(folder: Path) -> str:
    """The home's lock file for one work folder outside it."""
    return f'publication-lock-{hashlib.sha256(os.path.normcase(str(folder)).encode("utf-8")).hexdigest()[:32]}.tmp'
