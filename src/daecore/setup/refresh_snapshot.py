"""Process-independent source snapshots for approved install refreshes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import weakref
from dataclasses import replace
from pathlib import Path
from typing import Any

from daecore._atomic_file import atomic_write_bytes

_SCHEMA_VERSION = 2


def _sha256_file(path: Path | str) -> str:
    """Canonical file hash. Lazy: setup -> storage is not a module-level
    layering edge."""
    from daecore.storage.schema import sha256_file

    return sha256_file(path)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _entry_payload(entry: Any) -> dict[str, Any]:
    return {
        'workspace_id': entry.workspace_id,
        'display_name': entry.display_name,
        'root_path': entry.root_path,
        'git_remote': entry.git_remote,
        'sources_origin': entry.sources_origin,
        'added_at': entry.added_at,
    }


def _registry_payload(registry: Any) -> dict[str, Any]:
    return {
        'registry_version': registry.registry_version,
        'workspaces': [_entry_payload(entry) for entry in registry.workspaces],
    }


def _registry_from_payload(payload: dict[str, Any]):
    from daecore.workspace.registry import Registry, WorkspaceEntry

    return Registry(
        registry_version=int(payload['registry_version']),
        workspaces=tuple(WorkspaceEntry(**entry) for entry in payload['workspaces']),
    )


def _discovery_payload(inventory: Any | None) -> dict | None:
    if inventory is None:
        return None
    return {
        'complete': inventory.complete,
        'error': inventory.error,
        'ignore_sha256': inventory.ignore_sha256,
        'directories_seen': inventory.directories_seen,
        'files_seen': inventory.files_seen,
        'candidates': [
            {'path': item.rel_path, 'sha256': item.sha256}
            for item in inventory.candidates
        ],
    }


def _discovery_from_payload(payload: dict | None):
    if payload is None:
        return None
    from daecore.auto_init.walker import CandidateFingerprint, DiscoveryInventory

    return DiscoveryInventory(
        candidates=tuple(
            CandidateFingerprint(
                rel_path=str(item['path']),
                sha256=str(item['sha256']),
            )
            for item in payload['candidates']
        ),
        ignore_sha256=(
            str(payload['ignore_sha256'])
            if payload.get('ignore_sha256') is not None else None
        ),
        complete=bool(payload['complete']),
        error=str(payload['error']) if payload.get('error') is not None else None,
        directories_seen=int(payload.get('directories_seen', 0)),
        files_seen=int(payload.get('files_seen', 0)),
    )


def _verdict_payload(verdict: Any) -> dict[str, Any]:
    return {
        'rel_path': verdict.rel_path,
        'verdict': verdict.verdict,
        'stage': verdict.stage,
        'reason': verdict.reason,
        'confidence': verdict.confidence,
        'discovered_by': verdict.discovered_by,
    }


def _verdict_from_payload(payload: dict[str, Any]):
    from daecore.admission import FileVerdict

    return FileVerdict(
        rel_path=str(payload['rel_path']),
        verdict=str(payload['verdict']),
        stage=str(payload['stage']),
        reason=str(payload['reason']),
        confidence=(
            float(payload['confidence'])
            if payload.get('confidence') is not None else None
        ),
        discovered_by=(
            str(payload['discovered_by'])
            if payload.get('discovered_by') is not None else None
        ),
    )


def _admission_payload(report: Any | None) -> dict[str, Any] | None:
    """Serialize the content-free decision evidence needed after approval."""

    if report is None:
        return None
    return {
        'admitted': [_verdict_payload(item) for item in report.admitted],
        'rejected': [_verdict_payload(item) for item in report.rejected],
        'unsure': [_verdict_payload(item) for item in report.unsure],
        'walker_excluded': [
            {'rel_path': item.rel_path, 'reason': item.reason}
            for item in report.walker_excluded
        ],
        'discovery_inventory': _discovery_payload(report.discovery_inventory),
        'prototype_fingerprint': report.prototype_fingerprint,
        'embedder_fingerprint': report.embedder_fingerprint,
    }


def _admission_from_payload(payload: dict[str, Any] | None, *, root: Path):
    if payload is None:
        return None
    from daecore.admission import AdmissionReport
    from daecore.auto_init.walker import ExcludedPath

    return AdmissionReport(
        root=root,
        admitted=tuple(_verdict_from_payload(item) for item in payload['admitted']),
        rejected=tuple(_verdict_from_payload(item) for item in payload['rejected']),
        unsure=tuple(_verdict_from_payload(item) for item in payload['unsure']),
        walker_excluded=tuple(
            ExcludedPath(
                rel_path=str(item['rel_path']),
                reason=str(item['reason']),
            )
            for item in payload['walker_excluded']
        ),
        discovery_inventory=_discovery_from_payload(
            payload.get('discovery_inventory')
        ),
        content_snapshot_store=None,
        prototype_fingerprint=(
            str(payload['prototype_fingerprint'])
            if payload.get('prototype_fingerprint') is not None else None
        ),
        embedder_fingerprint=(
            str(payload['embedder_fingerprint'])
            if payload.get('embedder_fingerprint') is not None else None
        ),
    )


def _resolve_request(request_path: Path, output_root: Path) -> None:
    """Child-process resolver: freeze model-gated membership and exact bytes."""
    from daecore.retrieval.workspace_resolution import (
        _resolve_workspace_config,
        _sources_to_manifest_data,
    )

    request = json.loads(request_path.read_text(encoding='utf-8'))
    registry = _registry_from_payload(request['registry'])
    requested = set(str(value) for value in request['workspace_ids'])
    embedder_model = str(request['embedder_model'])
    workspaces = []
    for entry in registry.workspaces:
        if entry.workspace_id not in requested:
            continue
        config = _resolve_workspace_config(
            entry,
            embedder_model=embedder_model,
            embed_for_admission=True,
            persistent_admission_cache=False,
        )
        if config is None:
            raise RuntimeError(
                f'could not freeze approved sources for {entry.workspace_id}'
            )
        store = config.discovery_content_snapshot_store
        if store is None or not store.has_source_plan:
            raise RuntimeError(
                f'source snapshot is unavailable for {entry.workspace_id}'
            )
        workspace_dir = hashlib.sha256(
            entry.workspace_id.encode('utf-8')
        ).hexdigest()[:24]
        exported = store.export_to(output_root / workspace_dir)
        config_path = Path(entry.root_path) / 'daecore.toml'
        config_exists = config_path.is_file()
        workspaces.append({
            'workspace_id': entry.workspace_id,
            'root_path': entry.root_path,
            'config_path': str(config_path.resolve(strict=False)),
            'config_exists': config_exists,
            'config_sha256': _sha256_file(config_path) if config_exists else None,
            'sources': _sources_to_manifest_data(config.sources),
            'discovery_inventory': _discovery_payload(config.discovery_inventory),
            'admission_report': _admission_payload(config.admission_report),
            'snapshot_dir': workspace_dir,
            'snapshot': exported,
        })
        store.close()
    if {item['workspace_id'] for item in workspaces} != requested:
        missing = sorted(requested - {item['workspace_id'] for item in workspaces})
        raise RuntimeError(f'approved workspace inputs are missing: {missing}')
    manifest = {
        'schema_version': _SCHEMA_VERSION,
        'embedder_model': embedder_model,
        'registry': _registry_payload(registry),
        'workspaces': workspaces,
    }
    payload = json.dumps(
        manifest,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8')
    if not atomic_write_bytes(output_root / 'manifest.json', payload):
        raise OSError('could not publish approved refresh manifest')


class FrozenRefreshInputs:
    """Loaded approved registry/config/source inputs plus automatic cleanup."""

    def __init__(
        self,
        *,
        root: Path,
        manifest_path: Path,
        manifest_sha256: str,
        registry: Any,
        workspace_configs: dict[str, Any],
    ) -> None:
        self.root = root
        self.manifest_path = manifest_path
        self.manifest_sha256 = manifest_sha256
        self.registry = registry
        self.workspace_configs = workspace_configs
        self._finalizer = weakref.finalize(
            self,
            shutil.rmtree,
            root,
            True,
        )

    def cleanup(self) -> None:
        self._finalizer()

    def validate(self) -> None:
        """Revalidate manifest, config preimages, and private source copies."""
        try:
            payload = self.manifest_path.read_bytes()
            if _sha256_bytes(payload) != self.manifest_sha256:
                raise ValueError('approved refresh manifest changed')
            manifest = json.loads(payload.decode('utf-8'))
            if manifest.get('schema_version') != _SCHEMA_VERSION:
                raise ValueError('approved refresh manifest schema changed')
            if manifest.get('registry') != _registry_payload(self.registry):
                raise ValueError('approved refresh registry manifest changed')
            workspaces = manifest.get('workspaces')
            if not isinstance(workspaces, list):
                raise ValueError('approved refresh workspace manifest is invalid')
            manifest_ids: set[str] = set()
            for item in workspaces:
                if not isinstance(item, dict):
                    raise ValueError('approved refresh workspace manifest is invalid')
                workspace_id = str(item['workspace_id'])
                manifest_ids.add(workspace_id)
                config_path = Path(str(item['config_path']))
                expected_exists = bool(item['config_exists'])
                actual_exists = config_path.is_file()
                if actual_exists != expected_exists:
                    raise ValueError(
                        f'{config_path}: workspace config existence changed'
                    )
                if actual_exists and _sha256_file(config_path) != item['config_sha256']:
                    raise ValueError(f'{config_path}: workspace config changed')
                config = self.workspace_configs.get(workspace_id)
                if config is None:
                    raise ValueError(
                        f'approved refresh config is missing: {workspace_id}'
                    )
                store = config.discovery_content_snapshot_store
                if store is None:
                    raise ValueError(
                        f'approved source snapshot is missing: {workspace_id}'
                    )
                store.validate_snapshots()
            if manifest_ids != set(self.workspace_configs):
                raise ValueError('approved refresh workspace set changed')
        except (KeyError, OSError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f'approved refresh inputs are not verifiable: '
                f'{type(exc).__name__}: {exc}'
            ) from exc


def load_frozen_refresh_inputs(
    manifest_path: Path,
    *,
    expected_sha256: str,
) -> FrozenRefreshInputs:
    """Integrity-check and rehydrate an approved refresh manifest."""
    manifest_path = Path(manifest_path).resolve()
    payload = manifest_path.read_bytes()
    if _sha256_bytes(payload) != expected_sha256:
        raise ValueError('approved refresh manifest changed after approval')
    manifest = json.loads(payload.decode('utf-8'))
    if manifest.get('schema_version') != _SCHEMA_VERSION:
        raise ValueError('unsupported approved refresh manifest schema')
    registry = _registry_from_payload(manifest['registry'])
    embedder_model = str(manifest['embedder_model'])
    root = manifest_path.parent
    configs: dict[str, Any] = {}
    for item in manifest['workspaces']:
        workspace_id = str(item['workspace_id'])
        repo_root = Path(str(item['root_path'])).resolve()
        config_path = Path(str(item['config_path']))
        expected_exists = bool(item['config_exists'])
        actual_exists = config_path.is_file()
        if actual_exists != expected_exists:
            raise ValueError(
                f'{config_path}: workspace config existence changed after approval'
            )
        if actual_exists and _sha256_file(config_path) != item['config_sha256']:
            raise ValueError(f'{config_path}: workspace config changed after approval')
        if actual_exists:
            from daecore.config import load_config

            base = load_config(config_path, repo_root=repo_root)
        else:
            from daecore.config.loader import (
                _companion_paths_probe,
                _build_config,
                _load_default_from_package,
            )

            base = _build_config(
                _load_default_from_package(_companion_paths_probe(repo_root)),
                None,
                repo_root,
            )
        from daecore.config.loader import _build_config

        # The frozen manifest is the internal trusted path: it carries the
        # RESOLVED provenance facts (origin/origin_subtype) the serializer
        # stamped, which the user-config parser would otherwise refuse.
        frozen_sources = _build_config(
            item['sources'], None, repo_root,
            trusted_source_provenance=True,
        ).sources
        from daecore.auto_init.walker import DiscoveryContentSnapshotStore

        snapshot_store = DiscoveryContentSnapshotStore.from_export(
            root / str(item['snapshot_dir']),
            item['snapshot'],
        )
        configs[workspace_id] = replace(
            base,
            sources=frozen_sources,
            repo_root=repo_root,
            workspace_id=workspace_id,
            embedder_model=embedder_model,
            is_global=False,
            discovery_inventory=_discovery_from_payload(
                item.get('discovery_inventory')
            ),
            admission_report=_admission_from_payload(
                item.get('admission_report'),
                root=repo_root,
            ),
            discovery_content_snapshot_store=snapshot_store,
        )
    return FrozenRefreshInputs(
        root=root,
        manifest_path=manifest_path,
        manifest_sha256=expected_sha256,
        registry=registry,
        workspace_configs=configs,
    )


def resolve_frozen_refresh_inputs(
    registry: Any,
    workspace_ids: tuple[str, ...],
    *,
    embedder_model: str,
) -> FrozenRefreshInputs:
    """Resolve snapshots in a cold child so provider DLLs stay replaceable."""
    root = Path(tempfile.mkdtemp(prefix='daecore-install-refresh-'))
    request = {
        'registry': _registry_payload(registry),
        'workspace_ids': list(workspace_ids),
        'embedder_model': embedder_model,
    }
    request_path = root / 'request.json'
    if not atomic_write_bytes(
        request_path,
        json.dumps(request, sort_keys=True).encode('utf-8'),
    ):
        shutil.rmtree(root, ignore_errors=True)
        raise OSError('could not stage approved refresh request')
    command = [
        sys.executable,
        '-m',
        'daecore.setup.refresh_snapshot',
        '--request',
        str(request_path),
        '--output',
        str(root),
    ]
    completed = subprocess.run(
        command,
        cwd=Path.cwd(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or '').strip()
        shutil.rmtree(root, ignore_errors=True)
        raise RuntimeError(detail or 'approved refresh snapshot resolver failed')
    manifest_path = root / 'manifest.json'
    digest = _sha256_bytes(manifest_path.read_bytes())
    return load_frozen_refresh_inputs(
        manifest_path,
        expected_sha256=digest,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    _resolve_request(args.request, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
