"""Shared helpers for Daecore CLI command modules."""
from __future__ import annotations


def _load_config(args):
    from daecore.config import load_config
    return load_config(getattr(args, 'config', None))
