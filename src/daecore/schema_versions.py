"""Persistent payload-schema versions shared across package boundaries."""

# INDEX_SCHEMA_VERSION 20 carries typed evidence identities in the chunk rows.
# The index has no DDL-text fence -- it is provisioned with CREATE TABLE IF NOT
# EXISTS and gated on this constant -- so without the bump an index built
# before the cutover would validate as current while holding untyped rows, and
# new typed rows would accumulate silently beside them.
#
# MEMORY_SCHEMA_VERSION 8 is the same cut seen from the payload side: record,
# event, and edge payloads carry typed references from 8 on. Portable archives
# gate imports on this value, so an archive exported before the cut is refused
# with its version named instead of failing row by row against the store's
# identity checks.

INDEX_SCHEMA_VERSION = 20
MEMORY_SCHEMA_VERSION = 8

__all__ = ["INDEX_SCHEMA_VERSION", "MEMORY_SCHEMA_VERSION"]
