"""The retrieval index's compatibility errors: an on-disk schema, passage geometry,
embedding contract or embedder that the running code cannot serve.
"""
from __future__ import annotations


class SchemaMismatchError(RuntimeError):
    """Raised on a read path when on-disk schema doesn't match running code.

    Tells the caller to run `daecore refresh`. Readers call
    :func:`verify_schema`; ordinary initialization also refuses a populated
    non-current layout instead of rewriting it in place.
    """


class PassageGeometryMismatchError(SchemaMismatchError):
    """The serving index and active passage geometry cannot be mixed safely.

    Live per-file updates cannot repair this whole-index contract change.  The
    distinct type lets the watcher pause once and request an authoritative full
    refresh without mistaking unrelated schema defects for geometry drift.
    """


class EmbeddingCompatibilityMismatchError(SchemaMismatchError):
    """The serving index and the active embedding realization cannot be mixed.

    The stored vectors record the compatibility contract they were embedded
    under; the active profile's realization is not approved by it (or the
    contract changed). Live per-file updates cannot repair this whole-index
    condition — the distinct type lets the watcher pause once and request an
    authoritative full refresh, exactly like a geometry contract change.
    """


class EmbedderMismatchError(RuntimeError):
    """Raised when query embedder differs from the embedder that built the index.

    Different embedders produce vectors in incompatible latent spaces, so
    dense retrieval silently returns garbage when the active model and the
    indexed model disagree. Both BGE-base and most LoRA fine-tunes produce
    768-d vectors, so the dim check in `verify_schema` does not catch this
    — surfacing the model-id mismatch is the only legible signal.

    Recovery: rebuild the index under the release embedder (`daecore refresh`).
    """
