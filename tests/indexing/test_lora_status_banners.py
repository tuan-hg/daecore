"""Status banners pin the dormant / deprecated LoRA modules.

Two modules — lora_bundle (DEPRECATED) and lora_embedder (DORMANT, the default
embedder is the fastembed gte path, not the LoRA one) — carry no active
production callers but stay in the wheel so an existing bundle remains usable
when opted in. Each must carry a status banner immediately after its module
docstring; the regression guard reads the file and asserts the banner survived
future docstring edits. lora_reranker is NOT covered: it became the active
default reranker path (daecore/gte-reranker-modernbert), so it carries no
dormancy banner.
"""
from __future__ import annotations

import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / 'src' / 'daecore' / 'inference'


class LoraStatusBannerTests(unittest.TestCase):
    def test_lora_bundle_has_deprecated_banner(self):
        content = (SRC / 'lora_bundle.py').read_text(encoding='utf-8')
        self.assertIn('Status: DEPRECATED', content)
        self.assertIn('no production callers exercise it on the default install', content)
        self.assertNotIn('attic/training', content)

    def test_lora_embedder_has_dormant_banner(self):
        content = (SRC / 'lora_embedder.py').read_text(encoding='utf-8')
        self.assertIn('Status: DORMANT', content)
        self.assertIn('[embedder].lora_dir', content)
        self.assertNotIn('DAECORE_EMBED_MODEL', content)
