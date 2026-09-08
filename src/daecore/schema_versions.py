"""Persistent payload-schema versions shared across package boundaries."""

# Index schema 21 moves lexical statistics and dense vectors to exact-text
# entries. Canonical chunks retain their identities and link to those entries.
# Noncurrent layouts are refused; preparation happens outside the runtime.
#
# MEMORY_SCHEMA_VERSION 11 records response-write RETURNED events.
# Each durable record incarnation has an opaque
# identity. A re-created content-derived ``mem_`` reference can then be
# distinguished from the historical incarnation a permanent erasure fenced,
# without relying on wall-clock ordering. Continuity transfer carries this
# value in its manifest and the destination refuses any other before a member
# is decoded.

INDEX_SCHEMA_VERSION = 21
MEMORY_SCHEMA_VERSION = 11

__all__ = ["INDEX_SCHEMA_VERSION", "MEMORY_SCHEMA_VERSION"]
