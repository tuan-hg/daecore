"""Managed model substrate: delivery, verification, caching, and the embedder registry.

One package owns how the three managed model roles' bytes reach and leave
disk. ``assets`` owns manifests, resumable staging, and atomic publication;
``blob_store`` reuses identical payloads without copies; ``cache`` owns
runtime leases, accounting, and rollback-safe collection; ``registry``
registers and stages the fastembed-served embedder. The read-only per-role
evidence every reporting surface consumes (``inference.model_status``) and the
shared preparation operation behind ``daecore models prepare``, install, and
update (``inference.model_preparation``) sit above the roles they probe. Doctor
diagnoses and names that command without running it. (The daemon recovers the
embedder and reranker on first use through the staging layer directly; it never
runs preparation.)

Serving stays outside this package: the retrieval embedder factory and the
roles (``roles.lora_reranker``, the historical module name for the managed ONNX
cross-encoder, and ``roles.classifier``) own inference sessions and consume this
substrate for the bytes beneath them.
"""
