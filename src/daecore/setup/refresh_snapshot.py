"""Process-independent source snapshots for approved install refreshes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import weakref
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from daecore._atomic_file import atomic_write_bytes
from daecore.paths import home
from daecore.subprocesses import no_window_kwargs
from daecore.work import WorkArea

# Root exclusions are explicit approved inputs, never an absent source plan.
_SCHEMA_VERSION = 4


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _entry_payload(entry: Any) -> dict[str, Any]:
    return asdict(entry)


def _registry_payload(registry: Any) -> dict[str, Any]:
    return {
        'registry_version': registry.registry_version,
        'workspaces': [_entry_payload(entry) for entry in registry.workspaces],
    }


def _registry_from_payload(payload: dict[str, Any]):
    from daecore.workspace.registry import Registry, WorkspaceEntry

    return Registry(
        registry_version=int(payload['registry_version']),
        workspaces=tuple(
            WorkspaceEntry(**entry)
            for entry in payload['workspaces']
        ),
    )


def _discovery_payload(inventory: Any | None) -> dict[str, Any] | None:
    from daecore.admission.report_codec import inventory_to_payload

    return inventory_to_payload(inventory)


def _discovery_from_payload(payload: object):
    from daecore.admission.report_codec import inventory_from_payload

    return inventory_from_payload(payload)


def _admission_payload(report: Any | None) -> dict[str, Any] | None:
    from daecore.admission.report_codec import report_to_payload

    return report_to_payload(report)


def _admission_from_payload(payload: dict[str, Any] | None, *, root: Path):
    from daecore.admission.report_codec import report_from_payload

    return report_from_payload(payload, root=root)


def _resolve_request(request_path: Path, output_root: Path) -> None:
    """Child-process resolver: freeze model-gated membership and exact bytes."""
    from daecore.retrieval.workspace_resolution import (
        resolve_workspace_config,
        sources_to_manifest_data,
    )

    request = json.loads(request_path.read_text(encoding='utf-8'))
    registry = _registry_from_payload(request['registry'])
    requested = set(str(value) for value in request['workspace_ids'])
    embedder_model = str(request['embedder_model'])
    from daecore.config import (
        parse_authority_document,
        workspace_policy_hash,
    )
    from daecore.workspace.identity import root_key
    from daecore.workspace.probes import probe_workspaces

    authority_text = request.get('authority')
    if not isinstance(authority_text, str):
        raise ValueError('approved refresh request has no configuration authority')
    authority_doc = parse_authority_document(
        authority_text.encode('utf-8'), source=None,
    )
    workspaces = []
    observations = probe_workspaces(tuple(
        entry for entry in registry.workspaces if entry.workspace_id in requested
    ))
    for entry in registry.workspaces:
        if entry.workspace_id not in requested:
            continue
        observation = observations[entry.workspace_id]
        if (observation.state != 'present' or entry.availability == 'removing'
                or root_key(observation.path) != root_key(entry.root_path)):
            workspaces.append({
                'workspace_id': entry.workspace_id, 'root_path': entry.root_path,
                'policy_hash': workspace_policy_hash(authority_doc, entry.workspace_id),
                'excluded': 'root-unavailable',
            })
            continue
        config = resolve_workspace_config(
            entry,
            embedder_model=embedder_model,
            embed_for_admission=True,
            persistent_admission_cache=False,
            authority_doc=authority_doc,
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
        workspaces.append({
            'workspace_id': entry.workspace_id,
            'root_path': entry.root_path,
            # The workspace's corpus policy lives in the configuration
            # authority; its canonical hash is the approved-config preimage
            # (repository-local daecore.toml files are inert).
            'policy_hash': getattr(config, 'policy_hash', None),
            'sources': sources_to_manifest_data(config.sources),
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
        'authority': authority_text,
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
        embedder_model: str,
        authority_payload: bytes,
        lifetime: Any,
    ) -> None:
        self.root = root
        self.manifest_path = manifest_path
        self.manifest_sha256 = manifest_sha256
        self.registry = registry
        self.workspace_configs = workspace_configs
        self.embedder_model = embedder_model
        self.authority_payload = authority_payload
        self._finalizer = weakref.finalize(
            self, lifetime.__exit__, None, None, None,
        )

    def cleanup(self) -> None:
        for config in self.workspace_configs.values():
            if config is None:
                continue
            store = config.discovery_content_snapshot_store
            if store is not None:
                store.close()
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
            from daecore.config import (
                load_authority_document,
                workspace_policy_hash,
            )

            authority_doc = load_authority_document()
            manifest_ids: set[str] = set()
            for item in workspaces:
                if not isinstance(item, dict):
                    raise ValueError('approved refresh workspace manifest is invalid')
                workspace_id = str(item['workspace_id'])
                manifest_ids.add(workspace_id)
                current_policy = workspace_policy_hash(authority_doc, workspace_id)
                if current_policy != item.get('policy_hash'):
                    raise ValueError(
                        f'{workspace_id}: workspace config changed'
                    )
                config = self.workspace_configs.get(workspace_id)
                if _root_exclusion(item):
                    if workspace_id not in self.workspace_configs or config is not None:
                        raise ValueError('approved root exclusion changed')
                    continue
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


def _root_exclusion(item: dict) -> bool:
    if 'excluded' not in item:
        return False
    if (set(item) != {'workspace_id', 'root_path', 'policy_hash', 'excluded'}
            or item['excluded'] != 'root-unavailable'):
        raise ValueError('invalid approved root exclusion')
    return True


def load_frozen_refresh_inputs(
    manifest_path: Path,
    *,
    expected_sha256: str,
) -> FrozenRefreshInputs:
    """Join the snapshot's lifetime before reading its approved content."""
    manifest_path = Path(manifest_path).absolute()
    if manifest_path.name != 'manifest.json' or manifest_path.parent.name != 'payload':
        raise ValueError('approved refresh manifest is outside managed install work')
    group = manifest_path.parent.parent
    if not group.name.startswith('install-refresh-'):
        raise ValueError('approved refresh manifest has a different owner')
    lifetime = WorkArea(home()).read_payload(group)
    lifetime.__enter__()
    try:
        return _load_frozen_refresh_inputs(
            manifest_path, expected_sha256=expected_sha256, lifetime=lifetime,
        )
    except BaseException:
        lifetime.__exit__(None, None, None)
        raise


def _load_frozen_refresh_inputs(
    manifest_path: Path, *, expected_sha256: str, lifetime: Any,
) -> FrozenRefreshInputs:
    """Integrity-check and rehydrate an approved refresh manifest."""
    manifest_path = Path(manifest_path).resolve()
    payload = manifest_path.read_bytes()
    if _sha256_bytes(payload) != expected_sha256:
        raise ValueError('approved refresh manifest changed after approval')
    manifest = json.loads(payload.decode('utf-8'))
    if type(manifest.get('schema_version')) is not int or manifest['schema_version'] != _SCHEMA_VERSION:
        raise ValueError('unsupported approved refresh manifest schema')
    registry = _registry_from_payload(manifest['registry'])
    embedder_model = str(manifest['embedder_model'])
    root = manifest_path.parent
    configs: dict[str, Any] = {}
    from daecore.config import (
        config_from_authority,
        parse_authority_document,
        resolve_workspace_policy,
    )

    authority_text = manifest.get('authority')
    if not isinstance(authority_text, str):
        raise ValueError('approved refresh manifest has no configuration authority')
    authority_doc = parse_authority_document(
        authority_text.encode('utf-8'), source=None,
    )
    for item in manifest['workspaces']:
        workspace_id = str(item['workspace_id'])
        # Registered roots are already canonical. Loading approved inputs must
        # not contact an offline filesystem just to compare their spelling.
        repo_root = Path(str(item['root_path']))
        entry = registry.get(workspace_id)
        if entry is None or workspace_id in configs or Path(entry.root_path) != repo_root:
            raise ValueError('approved refresh workspace identity does not match its registry')
        policy = resolve_workspace_policy(authority_doc, workspace_id)
        if policy.policy_hash != item.get('policy_hash'):
            raise ValueError(f'{workspace_id}: workspace corpus policy changed after approval')
        if _root_exclusion(item):
            configs[workspace_id] = None
            continue
        snapshot_dir = hashlib.sha256(workspace_id.encode('utf-8')).hexdigest()[:24]
        snapshot_root = root / snapshot_dir
        if item['snapshot_dir'] != snapshot_dir or snapshot_root.resolve().parent != root:
            raise ValueError('approved source snapshots are outside their workspace work directory')
        # The manifest's registry is the approval-time context; the top-level
        # bijection gate belongs to bare installation loads, not here.
        base = config_from_authority(
            authority_doc, repo_root, validate_registry=False,
        )
        from daecore.config import SOURCE_CONFIG_SCHEMA_VERSION, config_from_source_payload

        # The frozen manifest is the internal trusted path: it carries the
        # RESOLVED provenance facts (origin/origin_subtype) the serializer
        # stamped, which the user-config parser would otherwise refuse.
        source_data = item['sources']
        if (
            not isinstance(source_data, dict) or set(source_data) != {'schema_version', 'sources'}
            or type(source_data['schema_version']) is not int
            or source_data['schema_version'] != SOURCE_CONFIG_SCHEMA_VERSION
            or not isinstance(source_data['sources'], list)
        ):
            raise ValueError('approved source declarations have an invalid format or version')
        # The resolved format permits a genuinely empty source plan. The
        # user-source parser requires at least one declaration, so recognize
        # only this exact producer shape before parsing populated plans.
        frozen_sources = (
            () if not source_data['sources']
            else config_from_source_payload(
                source_data, repo_root=repo_root, trusted_provenance=True,
            ).sources
        )
        from daecore.admission.discovery import DiscoveryContentSnapshotStore

        snapshot_store = DiscoveryContentSnapshotStore.from_export(
            snapshot_root,
            item['snapshot'],
        )
        configs[workspace_id] = replace(
            base,
            sources=frozen_sources,
            repo_root=repo_root,
            workspace_id=workspace_id,
            embedder_model=embedder_model,
            is_global=False,
            ignore_patterns=policy.ignore_patterns,
            policy_hash=policy.policy_hash,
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
        embedder_model=embedder_model,
        authority_payload=authority_text.encode('utf-8'),
        lifetime=lifetime,
    )


def resolve_frozen_refresh_inputs(
    registry: Any,
    workspace_ids: tuple[str, ...],
    *,
    embedder_model: str,
    authority_payload: bytes | None = None,
) -> FrozenRefreshInputs:
    """Resolve approved snapshots in a child, isolated from this process.

    The resolver walks and hashes every approved source. Doing that in a
    child keeps the parent's already-resolved install objects untouched by
    whatever the walk loads, and leaves the snapshot's own failure a return
    code rather than a half-populated parent.
    """
    if authority_payload is None:
        from daecore.config import authority_config_path

        authority_payload = authority_config_path().read_bytes()
    try:
        authority_text = authority_payload.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ValueError('configuration authority is not valid UTF-8') from exc
    with WorkArea(home()).allocate(
        'install-refresh', reason='the install process has finished with its source plan',
    ) as work:
        work.payload.mkdir(mode=0o700)
        return _resolve_in_work(
            work.payload, registry, workspace_ids, embedder_model, authority_text,
        )


def _resolve_in_work(root, registry, workspace_ids, embedder_model, authority_text):
    request = {
        'registry': _registry_payload(registry),
        'workspace_ids': list(workspace_ids),
        'embedder_model': embedder_model,
        'authority': authority_text,
    }
    request_path = root / 'request.json'
    if not atomic_write_bytes(
        request_path,
        json.dumps(request, sort_keys=True).encode('utf-8'),
    ):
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
        **no_window_kwargs(),
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or '').strip()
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
    with WorkArea(home()).read_payload(args.output.absolute().parent) as payload:
        if payload != args.output.absolute() or args.request.absolute() != payload / 'request.json':
            raise ValueError('refresh resolver paths are outside their work group')
        _resolve_request(args.request, payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
