"""Persistent payload-schema versions shared across package boundaries."""

# INDEX_SCHEMA_VERSION 20 carries typed evidence identities in the chunk rows.
# The index has no DDL-text fence -- it is provisioned with CREATE TABLE IF NOT
# EXISTS and gated on this constant -- so without the bump an index built
# before the cutover would validate as current while holding untyped rows, and
# new typed rows would accumulate silently beside them.
#
# MEMORY_SCHEMA_VERSION 10 gives each durable record incarnation an opaque
# identity. A re-created content-derived ``mem_`` reference can then be
# distinguished from the historical incarnation a permanent erasure fenced,
# without relying on wall-clock ordering. Portable archives gate imports on
# this value, so a predecessor payload is refused before any row is applied.

INDEX_SCHEMA_VERSION = 20
MEMORY_SCHEMA_VERSION = 10

__all__ = ["INDEX_SCHEMA_VERSION", "MEMORY_SCHEMA_VERSION"]
