"""Persistent payload-schema versions shared across package boundaries."""

# Index schema 29 drops every classifier label column from passages and their
# parents. Each row carries the fingerprint of the text the classifier reads for
# it instead: its logical section's for corpus rows, the record body's for memory
# projections. Labels live in the canonical store's label table.
# Index schema 28 refreshed written-id links and citation resolution.
# Index schema 27 added native-document extraction provenance to indexed files.
# Source format, provider, omissions and source locations remain separate from
# the normalized text projection. It is an index rebuild, not a memory conversion.
# Index schema 26 added indexed documents: one row per projected file, the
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
# Memory schema 22 keeps a correction's reason as prose: a correction event
# carries no citations, so a memory's body is the one place a citation is made.
# Memory schema 21 keeps notes as current state: each has its own id, carries no
# citations and leaves no event.
# Memory schema 20 distinguishes body-free canceled correction facts from applied decisions.
# Memory schema 19 records explicit readoption and its reviewed retirement path.
# Memory schema 18 binds surviving replacement routes to exact saved instances.
# Memory schema 17 preserves portable authored assertions and their local
# reinforcement status, so transfer cannot erase work that constrains undo.
# Memory schema 16 records which exact correction currently closes a memory.
# Successive decisions can reuse the same body IDs without sharing operation identity.
# Memory schema 15 drops every classifier label and declared type from records:
# a record keeps only the fingerprint of the text the classifier reads, and labels
# live in the store's own label table.
# Memory schema 14 dropped the record's corroboration count; the workspaces that
# saved identical text stay in its metadata as its origin list.
# Memory schema 13 bound owned identity and correction revisions to text that
# preserves case, spacing and indentation. Only newline encoding and a leading
# BOM are ignored. Older layouts require the external one-time conversion.
# Each durable record incarnation has an opaque
# identity. A re-created content-derived ``mem_`` reference can then be
# distinguished from the historical incarnation a permanent erasure fenced,
# without relying on wall-clock ordering. Continuity transfer carries this
# value in its manifest and the destination refuses any other before a member
# is decoded.

# One version covers everything an index saves, including complete record
# parser units, workspace source manifests, discovery inventories and
# ingestion reports; served reads that interpret them check it.
# Index schema 34 removes redundant per-row projection and geometry stamps.
# Geometry compatibility remains an index-wide contract.
# Index schema 35 binds each document's required date to its captured file revision.
# Index schema 36 records rebuildable workspace-name inventories and scan coverage.
# Index schema 37 retains comparable coverage descriptions for name scans.
# Index schema 38 records the files and directories a name scan excluded.
# Index schema 39 records where each imported memory's own words lie in its file's
# document, and judges a citation of an imported memory there.
# Index schema 40 adds the file ledger: a row for each eligible file, written with
# its passages, and a row for each workspace's walk.
# Index schema 41 gives each ledger row the size, modified time and identity its
# verdict rests on, the latest look at the file, retry and queue times, and gives
# each workspace the folders it pruned or could not list and the work it owes.
# Index schema 42 numbers each workspace's requests for a sweep and records the
# latest one a complete sweep answered, so no clock decides whether one is owed,
# and counts the sweeps and policy passes that wrote, so an overtaken one writes nothing.
# Each declared file's row keeps the path its owner's walk reached it by, and each
# waiting file's row what it is owed and how many times it was marked; an index
# finds the waiting files.
# Index schema 43 records every selecting declaration and the last known kind of each anchor.
# Index schema 44 stores text files as their readers and the packer give them: an outline keeps
# heading levels past six, and equal passages in one section share their relevance target.
# A passage keeps its section, its place among its file's passages and where its words lie in
# the document, and no parent rows are stored.
# Index schema 45 drops a passage's own date: a passage is dated by its file.
# Index schema 46 stores each document's hygiene measurements and indexes unit fingerprints.
INDEX_SCHEMA_VERSION = 46
# Memory payload 24 removes the record fields and event metadata that tracked
# promotion and expiry.
MEMORY_SCHEMA_VERSION = 24
# Integrity store 6 changed no table. Its assurance ledger may hold records that a version 5 runtime
# cannot replay and would report as damage. A version 5 store holds none, so it is read as it is, and
# the ledger raises the version when it first writes one.
ENCRYPTED_META_SCHEMA_VERSION = 6
READABLE_META_SCHEMA_VERSIONS = frozenset({"5", str(ENCRYPTED_META_SCHEMA_VERSION)})

__all__ = [
    "ENCRYPTED_META_SCHEMA_VERSION",
    "INDEX_SCHEMA_VERSION",
    "MEMORY_SCHEMA_VERSION",
    "READABLE_META_SCHEMA_VERSIONS",
]
