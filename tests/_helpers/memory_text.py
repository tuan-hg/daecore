"""How test processes without prepared models measure new memory text."""
from __future__ import annotations


def offline_memory_text_window(_config):
    """The offline subword counter with the release embedding prefix, at the release passage window."""
    from daecore.config import DEFAULT_EMBED_MODEL
    from daecore.inference.model.registry import get_embed_spec
    from tests._helpers.chunk_geometry import subword_geometry

    counter = subword_geometry().counter
    spec = get_embed_spec(DEFAULT_EMBED_MODEL)
    return (lambda text: counter.count_total(spec.document_prefix + text)), spec.max_seq_len
