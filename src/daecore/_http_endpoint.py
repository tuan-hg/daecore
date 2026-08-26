"""Small, dependency-free HTTP endpoint formatting shared across layers."""
from __future__ import annotations


def http_url(host: str, port: int, path: str) -> str:
    """Build an HTTP URL, bracketing an IPv6 host exactly once."""
    if not path.startswith('/'):
        raise ValueError('HTTP endpoint path must start with /')
    normalized = str(host).strip()
    authority_host = (
        normalized
        if normalized.startswith('[') and normalized.endswith(']')
        else f'[{normalized}]' if ':' in normalized else normalized
    )
    return f'http://{authority_host}:{int(port)}{path}'


__all__ = ['http_url']
