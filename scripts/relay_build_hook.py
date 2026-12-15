"""Hatch build hook: refuse to package a stale generated relay.

Every wheel and source archive must carry exactly the ``daecore/relay.py`` its source modules generate
(``scripts/relay_bundle.py``). The hook runs the generator's check from the tree being built, which a source
archive includes, and never rewrites the file.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class RelayFreshness(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        root = Path(self.root)
        spec = importlib.util.spec_from_file_location('relay_bundle', root / 'scripts' / 'relay_bundle.py')
        bundle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bundle)
        bundle.require_fresh(root)
        if self.target_name == 'wheel' and self.config.get('platform-relay'):
            if build_data.get('pure_python') is not False or version != 'standard':
                raise ValueError('this source archive requires the verified Relay from the platform build')
