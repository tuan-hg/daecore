from __future__ import annotations

import json

import pytest

from daecore.cli.portable_commands import (
    ARCHIVE_SCHEMA_VERSION,
    PortableImportError,
    _read_archive_manifest,
    _write_archive_manifest,
)
from daecore.schema_versions import MEMORY_SCHEMA_VERSION


def test_export_manifest_binds_the_memory_payload_schema(tmp_path) -> None:
    path = tmp_path / 'manifest.json'
    _write_archive_manifest(
        path,
        project_ids=['default'],
        include_conversations=True,
    )

    payload = json.loads(path.read_text(encoding='utf-8'))
    assert payload['schema_version'] == ARCHIVE_SCHEMA_VERSION
    assert payload['memory_schema_version'] == MEMORY_SCHEMA_VERSION
    assert _read_archive_manifest(tmp_path) == payload


@pytest.mark.parametrize('memory_schema', [None, MEMORY_SCHEMA_VERSION - 1])
def test_import_refuses_a_noncurrent_payload_at_the_manifest_boundary(
    tmp_path,
    memory_schema,
) -> None:
    (tmp_path / 'manifest.json').write_text(
        json.dumps({
            'schema_version': ARCHIVE_SCHEMA_VERSION,
            'memory_schema_version': memory_schema,
            'projects': ['default'],
            'includes_conversations': True,
        }),
        encoding='utf-8',
    )

    with pytest.raises(PortableImportError, match='memory schema version'):
        _read_archive_manifest(tmp_path)
