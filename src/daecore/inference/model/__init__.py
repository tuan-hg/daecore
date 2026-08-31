"""Managed model substrate: delivery, verification, status, and preparation.

One package owns how the three managed model roles' bytes reach and leave
disk. ``assets`` owns manifests, resumable staging, and atomic publication;
``blob_store`` reuses identical payloads without copies; ``cache`` owns
runtime leases, accounting, and rollback-safe collection; ``registry``
registers and stages the fastembed-served embedder; ``status`` is the
read-only per-role evidence every reporting surface consumes; ``prepare`` is
the shared preparation operation behind ``daecore models prepare``, install,
and update. Doctor diagnoses and names that command without running it. (The daemon recovers the embedder and reranker on
first use through the staging layer directly; it never runs preparation.)

Serving stays outside this package: the retrieval embedder factory,
``lora_reranker`` (the historical module name for the managed ONNX
cross-encoder), and ``classifier`` own inference sessions and consume this
substrate for the bytes beneath them.
"""
