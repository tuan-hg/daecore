"""LRA-003 — defaults of setup.render.build_render_params point at shippable models.

The previous defaults `daecore/bge-base-lora` and `daecore/bge-reranker-lora`
referenced model IDs that do not exist in any shipped bundle. A user
running `daecore setup` with no overrides ended up with a config that
failed at first recall when LoraOnnxEmbedder raised on missing tokenizer.

Defaults now match the fastembed-cached models the wheel actually ships.
LoRA models remain opt-in via explicit DAECORE_EMBED_MODEL env or
daecore.toml override (see daecore.inference.lora_embedder.LORA_MODEL_ID for the
opt-in target).
"""
from __future__ import annotations

import inspect
import unittest

from daecore.config.schema import DEFAULT_EMBED_MODEL, DEFAULT_RERANKER_MODEL
from daecore.setup.render import build_render_params


class BuildRenderParamsDefaultsTests(unittest.TestCase):
    def test_embed_model_default_tracks_canonical_constant(self):
        # The render default must equal the single-source-of-truth constant so
        # an embedder swap can never leave setup rendering a stale model.
        sig = inspect.signature(build_render_params)
        self.assertEqual(
            sig.parameters['embed_model'].default,
            DEFAULT_EMBED_MODEL,
        )
        self.assertEqual(DEFAULT_EMBED_MODEL, 'Alibaba-NLP/gte-modernbert-base')

    def test_reranker_model_default_tracks_canonical_constant(self):
        sig = inspect.signature(build_render_params)
        self.assertEqual(
            sig.parameters['reranker_model'].default,
            DEFAULT_RERANKER_MODEL,
        )

    def test_defaults_do_not_reference_nonexistent_lora_ids(self):
        sig = inspect.signature(build_render_params)
        embed_default = sig.parameters['embed_model'].default
        reranker_default = sig.parameters['reranker_model'].default
        self.assertNotIn('lora', embed_default.lower())
        self.assertNotIn('lora', reranker_default.lower())


if __name__ == '__main__':
    unittest.main()
