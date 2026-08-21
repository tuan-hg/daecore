"""Managed model substrate: delivery, verification, status, and preparation.

One package owns how the three managed model roles' bytes reach and leave
disk. ``assets`` is the shared managed-artifact authority (manifests, exact
verification, locking, resumable staging, atomic publication); ``registry``
registers and stages the fastembed-served embedder; ``status`` is the
read-only per-role evidence every reporting surface consumes; ``prepare`` is
the shared preparation operation behind ``daecore models prepare``, install,
update, and Doctor repair. (The daemon recovers the embedder and reranker on
first use through the staging layer directly; it never runs preparation.)

Serving stays outside this package: ``lora_embedder``, ``lora_reranker``,
and ``classifier`` own their inference sessions and consume this substrate
for the bytes beneath them.
"""
