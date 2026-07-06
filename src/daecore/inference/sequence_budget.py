"""Shared sequence-length budget for the ModernBERT-family default embedder
and cross-encoder reranker.

Single source of truth so "chunk -> embed -> rerank" all read the same
truncation window. Before this constant existed, `model_registry.py`'s
gte-modernbert-base spec and `lora_reranker.py`'s LoraOnnxReranker /
RerankBundleSpec each hard-coded their own 512, and a 3-arm reranker eval
proved the two independent clamps hid identical content from BOTH stages:
raising the reranker alone to 1024 on an embed-1024 index recovered
deep-tail retrieval decisively (deep-stratum hit@10 0.377->0.642), while
leaving it at 512 destroyed it (0.566->0.377). 1024 is latency-costed, not
free, and is chosen on that eval evidence.

Scope: this budget is for the ModernBERT-family DEFAULT stack only
(gte-modernbert-base embedder, gte-reranker-modernbert reranker) -- both
use rotary position embeddings that generalize well past their tuned
length. BERT-family bundles (the dormant `lora_embedder.LoraOnnxEmbedder`
bge-base path, or any bring-your-own bge-reranker-base LoRA bundle via
DAECORE_LORA_RERANKER_DIR) use absolute position embeddings capped at
their own native 512 and must NOT read this constant.

TIER-1 BLAST RADIUS: this value re-geometries the entire dense embedding
space -- every index built after a change to it differs from indexes built
before.

ADOPTED 2026-07-05: the deep+mid-stratified A/B CI (n=352, hybrid_rerank
pipeline) came back CI-greenlit -- deep-tail hit@5 0.258->0.532 and
MRR@20 0.189->0.410, both bootstrap CIs excluding zero, with zero mid-tier
regression. That supersedes this module's earlier 3-arm/hit@10 result
(above) as the adoption-gating evidence. Full record:
docs/daecore/plan-phase-15.11-admission-chunking.md (slot 15.11 closeout).
Not covered by that CI: index-time re-embed latency at 1024 specifically
has not been re-measured (see `inference.providers.rerank_providers` --
"not re-measured at the current budget"); that is an operational-cost
question tracked separately from this retrieval-quality adoption decision,
and does not gate it.

MIGRATION: a change to this clamp changes the per-embedder `max_seq_len`, which
`config.Config.index_signature()` folds into the index fingerprint (via
`_effective_embedder_max_seq`) and which `cli.update_reconcile` folds into the
embedder reconcile fingerprint. So the change flips `daecore_meta.config_hash`
and `retrieval.indexer._index_is_stale` marks the index stale automatically --
it does NOT silently persist as a mixed geometry. A plain `daecore refresh` /
reindex now detects the geometry drift and DOES re-embed the affected chunks at
the new clamp -- it re-walks, re-parses, and re-classifies the corpus to do so,
which is heavier than a targeted re-embed. Run `daecore refresh --reembed-only`
for the efficient path: it re-embeds every chunk unconditionally at the current
clamp WITHOUT re-walking the corpus. The doctor `embed-geometry` check surfaces
the drift either way and hints the targeted command. Does not touch
`~/.daecore/index.db` by itself.
"""
from __future__ import annotations

# Read EXPLICITLY, never as a silent fallback, by the two ModernBERT-only
# call sites: `model_registry.EMBED_MODEL_SPECS["Alibaba-NLP/gte-modernbert-base"]`
# and `lora_reranker.RERANK_BUNDLE_SPECS["daecore/gte-reranker-modernbert"]`
# (the latter relayed into `LoraOnnxReranker.__init__`'s `max_length` by
# `lora_reranker.make_reranker`, gated on RERANK_BUNDLE_SPECS membership so a
# bring-your-own directory or an unrecognized `daecore/<name>` id can't
# inherit it). `EmbedModelSpec.max_seq_len`'s dataclass default and
# `LoraOnnxReranker.__init__`'s `max_length` default are BOTH the
# conservative 512 floor, not this constant -- see those modules for the
# exact call sites.
DENSE_SEQUENCE_BUDGET = 1024
