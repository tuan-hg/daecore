"""Release-fixed embedder and reranker identities.

Daecore evaluates and ships one exact model per production role.  Operator
configuration may choose execution posture (for example CPU versus an
available accelerator), but it cannot substitute weights, model ids, or local
bundles.  Official model changes therefore arrive as versioned Daecore
releases with new immutable manifests and an ordinary rollback target.
"""

from daecore.model_ids import (
    EMBEDDER_MODEL_ID as DEFAULT_EMBED_MODEL,
)
from daecore.model_ids import (
    EMBEDDING_DIMENSION,
)
from daecore.model_ids import (
    RERANKER_MODEL_ID as DEFAULT_RERANKER_MODEL,
)

EMBED_MODEL = DEFAULT_EMBED_MODEL
_DIM_BY_MODEL_PREFIX = {DEFAULT_EMBED_MODEL: EMBEDDING_DIMENSION}


def infer_embed_dim(model: str) -> int:
    """Look up the embedding dim for a model id.

    Public helper so callers (indexer, searcher) can compute the correct
    dim after resolving the model id from `Config.embedder_model` rather
    than the env-time `EMBED_MODEL` constant.
    """
    for prefix, dim in _DIM_BY_MODEL_PREFIX.items():
        if model.startswith(prefix):
            return dim
    # Internal evaluation fixtures may carry a synthetic identity while
    # exercising index mechanics. Production loading is separately locked by
    # ``_check_model_allowed``; this geometry helper grants no model access.
    return EMBEDDING_DIMENSION


EMBED_DIM = infer_embed_dim(EMBED_MODEL)

RERANKER_MODEL = DEFAULT_RERANKER_MODEL

# The names are kept for callers that share one validation seam.  They are not
# a user-extensible allow-list: each contains exactly the release-fixed role.
ALLOWED_EMBEDDER_MODELS = frozenset({
    DEFAULT_EMBED_MODEL,
})
ALLOWED_RERANKER_MODELS = frozenset({
    DEFAULT_RERANKER_MODEL,
})


def model_is_allowed(model_id: str, allowed: frozenset[str]) -> bool:
    """Return whether ``model_id`` is the exact release-fixed role."""
    return model_id in allowed


def _check_model_allowed(model_id: str, allowed: frozenset, kind: str) -> None:
    """Enforce the release-fixed role. Raises ``ValueError`` on mismatch."""
    if model_is_allowed(model_id, allowed):
        return
    expected = sorted(str(value) for value in allowed)
    named = repr(expected[0]) if len(expected) == 1 else repr(expected)
    raise ValueError(
        f"{kind} model {model_id!r} is not the Daecore release model "
        f"({named}). Model weights are release-managed and "
        "cannot be replaced through configuration or environment variables."
    )
