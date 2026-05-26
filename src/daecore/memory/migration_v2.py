"""One-shot idempotent v1->v2 backfill rewrite for records.jsonl.

Routes through MemoryRecord.from_dict so the backfill cascade lives in ONE
place (schema.py). Atomic via a .v2tmp sidecar + os.replace; failures leave
the original untouched.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryRecord


def migrate_records_to_v2(records_path: Path) -> dict[str, int]:
    """Rewrite records.jsonl to MEMORY_SCHEMA_VERSION=2 in place, atomically.

    Idempotent -- records already at v2 pass through. Returns counters
    `{migrated, already_v2}`. A missing source file is a clean no-op
    (counters all zero, no sidecar created).
    """
    counters = {'migrated': 0, 'already_v2': 0}
    if not records_path.exists():
        return counters

    tmp_path = records_path.parent / (records_path.name + '.v2tmp')
    try:
        with records_path.open('r', encoding='utf-8') as src, \
             tmp_path.open('w', encoding='utf-8') as dst:
            for line in src:
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                schema_version = int(payload.get('schema_version', 1))
                if schema_version > MEMORY_SCHEMA_VERSION:
                    raise ValueError(
                        f"Unsupported memory record schema_version {schema_version}; "
                        f"this runtime supports <= {MEMORY_SCHEMA_VERSION}"
                    )
                record = MemoryRecord.from_dict(payload)
                if schema_version == MEMORY_SCHEMA_VERSION:
                    counters['already_v2'] += 1
                    dst.write(json.dumps(record.to_dict()) + '\n')
                    continue
                dst.write(json.dumps(record.to_dict()) + '\n')
                counters['migrated'] += 1
        os.replace(tmp_path, records_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return counters


__all__ = ['migrate_records_to_v2']
