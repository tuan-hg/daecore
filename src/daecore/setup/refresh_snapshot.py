"""Process-independent file lists and rule evidence for approved install refreshes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import weakref
from dataclasses import asdict
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore._atomic_file import atomic_write_bytes
from daecore.operation_files import WorkArea
from daecore.paths import home
from daecore.retrieval.build.ledger_candidate import (
    Approval,
    CandidateWorkspace,
    check_approval,
)
from daecore.subprocesses import python_module_command, run_captured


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


def _resolve_request(request_path: Path, output_root: Path) -> None:
    """Export the approved membership without opening its documents."""
    from daecore.config import config_from_authority, resolve_workspace_policy
    from daecore.workspace.intake import WorkspaceApproval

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
    config = config_from_authority(authority_doc, registry=registry, validate_registry=False)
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
        workspace = CandidateWorkspace.from_policy(config, entry, resolve_workspace_policy(authority_doc, entry.workspace_id))
        approval = WorkspaceApproval.listed(workspace)
        workspaces.append(asdict(approval))
    if {item['workspace_id'] for item in workspaces} != requested:
        missing = sorted(requested - {item['workspace_id'] for item in workspaces})
        raise RuntimeError(f'approved workspace inputs are missing: {missing}')
    manifest = {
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
        self._finalizer()

    def validate(self) -> None:
        """Revalidate the approved registration, policy and selection."""
        try:
            payload = self.manifest_path.read_bytes()
            if _sha256_bytes(payload) != self.manifest_sha256:
                raise ValueError('approved refresh manifest changed')
            manifest = json.loads(payload.decode('utf-8'))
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
                if workspace_id in manifest_ids:
                    raise ValueError("approved refresh repeats a workspace")
                manifest_ids.add(workspace_id)
                current_policy = workspace_policy_hash(authority_doc, workspace_id)
                approved = self.workspace_configs[workspace_id]
                policy = approved.selection.policy_sha256 if approved is not None else item['policy_hash']
                if policy != current_policy:
                    raise ValueError(f'{workspace_id}: workspace corpus policy changed after approval')
                if approved is not None:
                    from daecore.config import config_from_authority, resolve_workspace_policy

                    entry = self.registry.get(workspace_id)
                    approved.validate(entry)
                    config = config_from_authority(authority_doc, registry=self.registry, validate_registry=False)
                    policy = resolve_workspace_policy(authority_doc, workspace_id)
                    check_approval(CandidateWorkspace.from_policy(config, entry, policy), approved.selection)
            if manifest_ids != set(self.workspace_configs):
                raise ValueError('approved refresh workspace set changed')
        except (KeyError, OSError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f'approved refresh inputs are not verifiable: '
                f'{exception_text.reason(exc)}'
            ) from exc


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
    except (KeyError, AttributeError, TypeError) as exc:
        lifetime.__exit__(None, None, None)
        raise ValueError(f'invalid approved refresh manifest: {exc}') from exc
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
    if not isinstance(manifest, dict) or not isinstance(manifest.get('workspaces'), list):
        raise ValueError('invalid approved refresh workspace manifest')
    registry = _registry_from_payload(manifest['registry'])
    embedder_model = str(manifest['embedder_model'])
    root = manifest_path.parent
    configs: dict[str, Any] = {}
    from daecore.config import parse_authority_document
    from daecore.workspace.intake import WorkspaceApproval

    authority_text = manifest.get('authority')
    if not isinstance(authority_text, str):
        raise ValueError('approved refresh manifest has no configuration authority')
    authority_doc = parse_authority_document(
        authority_text.encode('utf-8'), source=None,
    )
    for item in manifest['workspaces']:
        workspace_id = str(item['workspace_id'])
        if workspace_id in configs:
            raise ValueError('approved refresh workspace identity does not match its registry')
        from daecore.config import workspace_policy_hash

        entry = registry.get(workspace_id)
        if entry is None or item.get('root_path') != entry.root_path:
            raise ValueError('approved workspace identity does not match its registry entry')
        policy = workspace_policy_hash(authority_doc, workspace_id)
        if item.get('excluded') == 'root-unavailable':
            if set(item) != {'workspace_id', 'root_path', 'policy_hash', 'excluded'} or item['policy_hash'] != policy:
                raise ValueError('invalid approved workspace exclusion')
            configs[workspace_id] = None
        else:
            if set(item) != {'workspace_id', 'root_path', 'root_identity', 'selection'}:
                raise ValueError('invalid workspace approval fields')
            selection = Approval.from_export(item['selection'])
            if selection.policy_sha256 != policy:
                raise ValueError('workspace corpus policy changed after approval')
            approved = WorkspaceApproval(workspace_id, entry.root_path, item['root_identity'], selection)
            approved.validate(entry)
            configs[workspace_id] = approved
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

    The resolver lists the files selected by the approved policy. Doing that in a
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
    command = python_module_command(
        'daecore.setup.refresh_snapshot',
        '--request',
        str(request_path),
        '--output',
        str(root),
    )
    completed = run_captured(
        command,
        cwd=Path.cwd(),
        env=os.environ.copy(),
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
    from daecore.relay_support.environment import capture_handoffs

    capture_handoffs()
    from daecore.daemon import operation_hooks

    operation_hooks.install()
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
