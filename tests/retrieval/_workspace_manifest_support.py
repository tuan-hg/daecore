from __future__ import annotations

import json
from pathlib import Path

from daecore import storage
from daecore.admission.cascade import AdmissionReport
from daecore.admission.discovery import DiscoveryInventory
from daecore.retrieval import workspace_resolution


def persist_workspace_manifest(
    root: Path, workspace_id: str, sources, *, ignore_sha256: str | None = None,
) -> Path:
    report = AdmissionReport(
        root=root,
        admitted=(),
        rejected=(),
        unsure=(),
        discovery_inventory=DiscoveryInventory(
            candidates=(), ignore_sha256=ignore_sha256,
        ),
        prototype_fingerprint="prototype",
        embedder_fingerprint="embedder",
        student_fingerprint="student",
    )
    index_path = root / "index.db"
    conn = storage.open_db(str(index_path))
    try:
        storage.init_schema(conn)
        storage.set_meta(
            conn,
            workspace_resolution._ws_source_manifest_key(workspace_id),
            json.dumps(workspace_resolution._workspace_manifest_payload(sources, report)),
        )
        conn.commit()
    finally:
        conn.close()
    return index_path
