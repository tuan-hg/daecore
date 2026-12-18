"""The `orphaned.json` note uninstall leaves beside the memory it keeps."""
from __future__ import annotations

import json
from pathlib import Path

from daecore import exception_text
from daecore.paths import home

# `daecore uninstall` removes the entire system EXCEPT the orphaned memory
# bundle, which `daecore setup` later auto-adopts. The bundle is exactly:
# the recognised memory store(s), the sealed-key material, and this manifest.
BUNDLE_MANIFEST_FILENAME = 'orphaned.json'
MANIFEST_SCHEMA = 1


def write_orphaned_manifest(
    daecore_home: Path | None = None,
    *,
    version: str,
    record_count: int | None,
    dry_run: bool = False,
    created_at: str | None = None,
) -> tuple[bool, str]:
    """Write ``<home>/orphaned.json``; return ``(ok, detail)``.

    Call LAST, after the reducer, so the reduce pass can never delete the
    manifest it just wrote. ``created_at`` is injectable for deterministic
    tests; production stamps UTC now.
    """
    target = daecore_home if daecore_home is not None else home()
    manifest_path = target / BUNDLE_MANIFEST_FILENAME
    if dry_run:
        return (True, f'dry-run: would write {BUNDLE_MANIFEST_FILENAME}')
    if created_at is None:
        from daecore.time_utils import utc_now
        created_at = utc_now().isoformat()
    payload = {
        'schema': MANIFEST_SCHEMA,
        'daecore_version': version,
        'created_at': created_at,
        'record_count': record_count,
    }
    try:
        target.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    except OSError as exc:
        return (False, exception_text.reason(exc))
    return (True, f'wrote {BUNDLE_MANIFEST_FILENAME}')


def read_orphaned_manifest(daecore_home: Path | None = None) -> dict | None:
    """Only absence permits setup to skip verification of a retained bundle."""
    from daecore.file_read import read_bounded_regular

    target = daecore_home if daecore_home is not None else home()
    path = target / BUNDLE_MANIFEST_FILENAME
    try:
        data = json.loads(read_bounded_regular(path, max_bytes=65536).decode('utf-8'))
    except FileNotFoundError:
        return None
    if (not isinstance(data, dict) or type(data.get('schema')) is not int or data['schema'] != MANIFEST_SCHEMA
            or not isinstance(data.get('daecore_version'), str) or not data['daecore_version']
            or not isinstance(data.get('created_at'), str) or not data['created_at']
            or 'record_count' not in data
            or (data['record_count'] is not None and (type(data['record_count']) is not int or data['record_count'] < 0))):
        raise ValueError('invalid retained memory manifest')
    return data


def delete_orphaned_manifest(daecore_home: Path | None = None) -> bool:
    """Remove the manifest once install has adopted the bundle. Best-effort."""
    target = daecore_home if daecore_home is not None else home()
    path = target / BUNDLE_MANIFEST_FILENAME
    try:
        path.unlink()
        return True
    except OSError:
        return False
