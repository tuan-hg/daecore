"""One deferred handler mechanism for top-level and noun-group commands."""
from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable


class LazyHandler:
    """Import one command owner only when its selected handler is called."""

    __slots__ = ('module', 'name')

    def __init__(self, module: str, name: str) -> None:
        self.module = module
        self.name = name

    def __call__(self, args: argparse.Namespace) -> int:
        owner = importlib.import_module(f'daecore.cli.{self.module}')
        return getattr(owner, self.name)(args)

# Noun-group dispatch: each leaf stamps one deferred handler during parser
# construction, and these routers call only the selected leaf.
def _dispatch_group(args) -> int:
    return getattr(args, f'{args.cmd}_func')(args)


def _build_command_handlers() -> dict[str, Callable[[argparse.Namespace], int]]:
    """Map every top-level command without importing command owners."""
    return {
        # Indexing & workspace intake
        'sync': LazyHandler('commands.sync', 'cmd_sync'),
        'refresh': LazyHandler('commands.retrieval.refresh', 'cmd_refresh'),
        'absorb': LazyHandler('commands.add', 'cmd_absorb'),
        'unregister': LazyHandler('commands.remove', 'cmd_unregister'),
        # Retrieval & memory core
        'search': LazyHandler('commands.retrieval.search', 'cmd_search'),
        'remember': LazyHandler('commands.memory.remember', 'cmd_remember'),
        'forget': LazyHandler('commands.forget', 'cmd_forget'),
        # Install lifecycle & kill-switch
        'setup': LazyHandler('commands.setup', 'cmd_setup'),
        'install': LazyHandler('commands.setup', 'cmd_install'),
        'uninstall': LazyHandler('commands.setup', 'cmd_uninstall'),
        'enable': LazyHandler('commands.lifecycle', 'cmd_enable'),
        'disable': LazyHandler('commands.lifecycle', 'cmd_disable'),
        # Versioning, update & daemon
        'version': LazyHandler('commands.status', 'cmd_version'),
        'update': LazyHandler('commands.update', 'cmd_update'),
        'restart': LazyHandler('commands.restart', 'cmd_restart'),
        # Diagnostics
        'status': LazyHandler('commands.status', 'cmd_status'),
        'sources': LazyHandler('commands.sources', 'cmd_sources'),
        'doctor': LazyHandler('commands.doctor', 'cmd_doctor'),
        # Noun groups
        'memory': _dispatch_group,
        'store': _dispatch_group,
        'reports': _dispatch_group,
        'models': _dispatch_group,
        # Host-internal, never advertised.
        '_drift-plan': LazyHandler('commands.drift', 'cmd_drift_plan'),
        # Hidden (DEV_ONLY)
        'serve': LazyHandler('commands.serve', 'cmd_serve'),
    }


__all__ = ['LazyHandler']
