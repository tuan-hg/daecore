"""The embedding a build gives the ingestion step: it lends the vectors the served index already holds."""
from __future__ import annotations

import time
from collections.abc import Callable

from daecore.retrieval import embedders
from daecore.storage.index import chunk_projection, search_atoms


class CountedEmbedding:
    """The build's ``embed``: a passage whose exact text ``lender``, the generation before the build, holds takes
    that text's vector, and the rest go to ``embed``. Only what ``embed`` is given counts as embedded, with the
    time it takes."""

    def __init__(self, embed: Callable[[list[dict]], dict[str, bytes]], *, lender, governor):
        self.embed, self.lender, self.governor = embed, lender, governor
        self.count, self.seconds, self.lent = 0, 0.0, 0

    def __call__(self, chunks: list[dict]) -> dict[str, bytes]:
        vectors, rest = self.lend(chunks)
        vectors.update(self.compute(rest))
        return vectors

    def lend(self, chunks: list[dict]) -> tuple[dict[str, bytes], list[dict]]:
        """The vectors ``lender`` holds for these passages' exact texts, by passage id, and the passages left for the
        model. It reads the writer's connections, so it runs on the writer's thread."""
        held = {} if self.lender is None or not chunks else search_atoms.vectors_for_texts(
            self.lender, (chunk['content'] for chunk in chunks), lending=True)
        vectors = {chunk_projection.resolve_chunk_id(chunk, workspace_id=str(chunk['workspace_id'])):
                   held[chunk['content']] for chunk in chunks if chunk['content'] in held}
        rest = [chunk for chunk in chunks if chunk['content'] not in held]
        self.lent += len(chunks) - len(rest)
        return vectors, rest

    def compute(self, chunks: list[dict], *, between_batches: Callable[[], None] | None = None) -> dict[str, bytes]:
        """Embed ``chunks`` in batches the RAM governor sizes. ``between_batches`` runs before each batch and stops
        the loop by raising; work it stops counts as nothing."""
        vectors = {}
        if chunks:
            started = time.perf_counter()
            offset = 0
            while offset < len(chunks):
                if between_batches is not None:
                    between_batches()
                size = max(1, min(embedders.EMBED_BATCH_SIZE, self.governor.before_batch()))
                batch = chunks[offset:offset + size]
                vectors.update(self.embed(batch))
                offset += len(batch)
            self.seconds += time.perf_counter() - started
            self.count += len(chunks)
        return vectors
