"""Persistent payload-schema versions shared across package boundaries."""

# Index schema 26 adds indexed documents: one row per projected file, the
# normalized text of each text document as a shared payload, and its outline
# entries, anchors and written links; each passage records the length of the
# header its parser prepends. Beside them sit the links written in memories and
# notes, the keys that find every link landing on a document, and the cached
# status of each document citation a memory makes. Searchable metadata stays in
# encrypted generation descriptors.
# Text, compact vectors and keyword pages share immutable encrypted payloads
# protected by retained generations and readers. Canonical chunks keep their IDs.
# SHA-256 identities are stored as 32 bytes and read as hex through virtual
# columns. Noncurrent layouts are refused; preparation happens outside the runtime.
#
# MEMORY_SCHEMA_VERSION 12 records the observed client and the caller-declared
# authoring model on every write event and annotation note; an unknown value
# is null, never a placeholder. Version 11 recorded response-write RETURNED
# events.
# Each durable record incarnation has an opaque
# identity. A re-created content-derived ``mem_`` reference can then be
# distinguished from the historical incarnation a permanent erasure fenced,
# without relying on wall-clock ordering. Continuity transfer carries this
# value in its manifest and the destination refuses any other before a member
# is decoded.

INDEX_SCHEMA_VERSION = 26
MEMORY_SCHEMA_VERSION = 12

__all__ = ["INDEX_SCHEMA_VERSION", "MEMORY_SCHEMA_VERSION"]
