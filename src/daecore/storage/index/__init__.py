"""The retrieval index: its schema, payloads, documents and readers, and the
generations that publish it.

The logical global-index base defaults to ``~/.daecore/index.db`` (override
via ``[index].path`` in the configuration authority). Serving resolves that base to an
immutable generation through the active pointer. Schema is the durable
contract.

Tables (production):
  chunks             — full text + metadata, primary table
  chunk_parents      — retained canonical content for over-window passages
  search_atoms       — one entry per exact passage text
  chunk_search_atoms — canonical occurrence references and query metadata
  lexical_*          — keyword files, live term counts, and pending publication
  vec_chunks         — compact vectors keyed by `search_atoms.atom_id`
  daecore_meta          — k/v config (embedder model id, dim, indexed_at, chunking,
                        schema_version)

The vector table enforces its encoded dimension. Full re-embedding can replace
that table while retaining canonical chunks, their text references, and FTS.
Corpus IDs bind canonical source and passage geometry; generated-memory IDs
bind the governed record revision. Shared text never replaces those identities.

Schema version is bumped whenever the table layout changes.
``chunk_projection.init_schema`` creates only the current shape and refuses
any populated non-current layout. Milestone-specific conversion code is not
part of the steady-state runtime.
"""
