"""One deferred handler mechanism for top-level and noun-group commands."""
from __future__ import annotations

import argparse
import importlib


class LazyHandler:
    """Import one command owner only when its selected handler is called."""

    __slots__ = ('module', 'name')

    def __init__(self, module: str, name: str) -> None:
        self.module = module
        self.name = name

    def __call__(self, args: argparse.Namespace) -> int:
        owner = importlib.import_module(f'daecore.cli.{self.module}')
        return getattr(owner, self.name)(args)

__all__ = ['LazyHandler']
