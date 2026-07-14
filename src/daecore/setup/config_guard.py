"""Stable fingerprints for install-spawned cold config consumers."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass


def _plain(value):
    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return str(value)


def runtime_config_fingerprint(config) -> str:
    """Hash the model and source blast ceiling consumed by warm/refresh."""
    payload = {
        'config_path': str(config.config_path) if config.config_path else None,
        'repo_root': str(config.repo_root) if config.repo_root else None,
        'index_path': str(config.index_path),
        'embedder_model': config.embedder_model,
        'reranker_model': config.reranker_model,
        'sources': _plain(config.sources),
        'discovery': _plain(getattr(config, 'discovery', None)),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


__all__ = ['runtime_config_fingerprint']
