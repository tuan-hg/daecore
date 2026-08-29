"""Persistent payload-schema versions shared across package boundaries."""

# INDEX_SCHEMA_VERSION 20 carries typed evidence identities in the chunk rows.
# The index has no DDL-text fence -- it is provisioned with CREATE TABLE IF NOT
# EXISTS and gated on this constant -- so without the bump an index built
# before the cutover would validate as current while holding untyped rows, and
# new typed rows would accumulate silently beside them.
#
# MEMORY_SCHEMA_VERSION 9 replaces classified annotations with one additive
# note shape. Record metadata now links each note to its authoritative event,
# and ANNOTATED event metadata no longer carries a caller-selected class.
# Portable archives gate imports on this value, so an archive from the prior
# shape is refused before any row is applied.

INDEX_SCHEMA_VERSION = 20
MEMORY_SCHEMA_VERSION = 9

__all__ = ["INDEX_SCHEMA_VERSION", "MEMORY_SCHEMA_VERSION"]
