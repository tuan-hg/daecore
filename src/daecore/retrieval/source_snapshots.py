"""Resolved workspace snapshots shared by installation and recovery owners."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, replace
from pathlib import Path

from daecore.admission.discovery import DiscoveryContentSnapshotStore
from daecore.admission.report_codec import (
    inventory_from_payload,
    inventory_to_payload,
    report_from_payload,
    report_to_payload,
)
from daecore.config import (
    SOURCE_CONFIG_SCHEMA_VERSION,
    ArchiveConfig,
    DiscoveryConfig,
    config_from_authority,
    config_from_source_payload,
    resolve_workspace_policy,
)
from daecore.retrieval.workspace_resolution import sources_to_manifest_data


def root_exclusion(item: dict) -> bool:
    if 'excluded' not in item:
        return False
    if (set(item) != {'workspace_id', 'root_path', 'policy_hash', 'excluded'}
            or item['excluded'] != 'root-unavailable'):
        raise ValueError('invalid approved root exclusion')
    return True


def export_workspace_snapshot(config, root: Path, *, entry) -> dict:
    """Copy the exact selected bytes and their existing admission evidence."""
    store = config.discovery_content_snapshot_store
    if store is None or not store.has_source_plan:
        raise ValueError(f'source snapshot is unavailable for {config.workspace_id}')
    directory = hashlib.sha256(entry.workspace_id.encode('utf-8')).hexdigest()[:24]
    return {
        'workspace_id': entry.workspace_id, 'root_path': entry.root_path,
        'policy_hash': config.policy_hash,
        'index_options': {'discovery': asdict(config.discovery),
                          'archive': {'sealed_globs': list(config.archive.sealed_globs),
                                      'live_globs': list(config.archive.live_globs)}},
        'sources': sources_to_manifest_data(config.sources),
        'discovery_inventory': inventory_to_payload(config.discovery_inventory),
        'admission_report': report_to_payload(config.admission_report),
        'snapshot_dir': directory, 'snapshot': store.export_to(root / directory),
    }


def _index_options(payload):
    if not isinstance(payload, dict) or set(payload) != {'discovery', 'archive'}:
        raise ValueError('captured source options are missing or invalid')
    discovery, archive = payload['discovery'], payload['archive']
    if (not isinstance(discovery, dict) or set(discovery) != {'cascade', 'cascade_explicit'}
            or any(type(value) is not bool for value in discovery.values())
            or not isinstance(archive, dict) or set(archive) != {'sealed_globs', 'live_globs'}
            or any(not isinstance(value, list) or any(not isinstance(pattern, str) for pattern in value)
                   for value in archive.values())):
        raise ValueError('captured source options are invalid')
    return DiscoveryConfig(**discovery), ArchiveConfig(**{key: tuple(value) for key, value in archive.items()})


def load_workspace_snapshot(item, *, root: Path, registry, authority_doc, embedder_model):
    """Reconstruct a resolved config without revisiting live source membership."""
    workspace_id = str(item['workspace_id'])
    repo_root = Path(str(item['root_path']))
    entry = registry.get(workspace_id)
    if entry is None or Path(entry.root_path) != repo_root:
        raise ValueError('approved refresh workspace identity does not match its registry')
    policy = resolve_workspace_policy(authority_doc, workspace_id)
    if policy.policy_hash != item.get('policy_hash'):
        raise ValueError(f'{workspace_id}: workspace corpus policy changed after approval')
    if root_exclusion(item):
        return None
    discovery, archive = _index_options(item.get('index_options'))
    directory = hashlib.sha256(workspace_id.encode('utf-8')).hexdigest()[:24]
    snapshot_root = root / directory
    if item['snapshot_dir'] != directory or snapshot_root.resolve().parent != root:
        raise ValueError('approved source snapshots are outside their workspace work directory')
    base = config_from_authority(authority_doc, repo_root, validate_registry=False)
    source_data = item['sources']
    if (not isinstance(source_data, dict) or set(source_data) != {'schema_version', 'sources'}
            or type(source_data['schema_version']) is not int
            or source_data['schema_version'] != SOURCE_CONFIG_SCHEMA_VERSION
            or not isinstance(source_data['sources'], list)):
        raise ValueError('approved source declarations have an invalid format or version')
    sources = (() if not source_data['sources'] else
               config_from_source_payload(source_data, repo_root=repo_root, trusted_provenance=True).sources)
    store = DiscoveryContentSnapshotStore.from_export(snapshot_root, item['snapshot'])
    try:
        return replace(base, sources=sources, repo_root=repo_root, workspace_id=workspace_id,
                       embedder_model=embedder_model, is_global=False,
                       discovery=discovery, archive=archive,
                       ignore_patterns=policy.ignore_patterns, policy_hash=policy.policy_hash,
                       discovery_inventory=inventory_from_payload(item.get('discovery_inventory')),
                       admission_report=report_from_payload(item.get('admission_report'), root=repo_root),
                       discovery_content_snapshot_store=store)
    except BaseException:
        store.close()
        raise
