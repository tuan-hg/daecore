"""The settings that one setup uses, frozen for its review and checked again before each use."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from daecore import term
from daecore.setup.bootstrap.types import RuntimeConfigPlan


def _read(path: Path) -> tuple[str, bytes] | None:
    """The file's digest and bytes, or ``None`` without a file."""
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return None
    return hashlib.sha256(payload).hexdigest(), payload


def resolve_settings() -> RuntimeConfigPlan:
    """Freeze the config, model ids, and source globs used downstream.

    The runtime config comes only from the global configuration authority.
    """
    try:
        from daecore.config import config_from_authority, load_authority
        from daecore.paths import home
        from daecore.storage.index import model_policy
        from daecore.workspace.registry import load_registry

        with term.suspend_live_output(stream=sys.stderr):
            config = config_from_authority(load_authority('install'), home(), registry=load_registry())
        path, digest, payload = _authority(getattr(config, 'config_path', None))
        model_policy.check_model_allowed(config.embedder_model, model_policy.ALLOWED_EMBEDDER_MODELS, 'embedder')
        model_policy.check_model_allowed(config.reranker_model, model_policy.ALLOWED_RERANKER_MODELS, 'reranker')
    except Exception as exc:  # noqa: BLE001 - config failure is a hard preflight
        return RuntimeConfigPlan(refusal=term.reason(exc))
    return RuntimeConfigPlan(
        config=config, source_path=path, source_exists=digest is not None, source_hash=digest, authority_payload=payload,
        approved_postimage_hashes=(hashlib.sha256(payload).hexdigest(),),
    )


def _authority(configured) -> tuple[Path, str | None, bytes]:
    """The settings file with its digest and bytes, or where a first setup writes it and what it writes."""
    from daecore.config import authority_config_path, packaged_authority_template_bytes

    if configured is None:
        return authority_config_path().resolve(), None, packaged_authority_template_bytes()
    path = Path(configured).resolve()
    found = _read(path)
    if found is None:
        raise OSError(f'resolved config disappeared: {path}')
    return path, *found


def settings_changed(plan: RuntimeConfigPlan) -> str | None:
    """Why the reviewed settings no longer hold, or ``None`` while they do."""
    if plan.refusal:
        return plan.refusal
    if plan.source_path is None:
        return 'approved runtime configuration has no authority path'
    try:
        from daecore.config import authority_config_path

        if authority_config_path().resolve() != plan.source_path:
            return "Daecore's folder moved since the review"
        found = _read(plan.source_path)
    except (OSError, RuntimeError) as exc:
        return f'could not validate runtime config: {exc}'
    digest = found[0] if found is not None else None
    # Setup writes the approved settings itself, so they can stand there already.
    if digest == plan.source_hash or digest in plan.approved_postimage_hashes:
        return None
    return f'{plan.source_path}: changed since the review'


__all__ = ['resolve_settings', 'settings_changed']
