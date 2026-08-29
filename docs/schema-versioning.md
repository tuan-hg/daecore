# Schema versioning

Daecore has several independently versioned persistent surfaces. There is no
single global on-disk version, and one surface changing does not imply that the
others changed.

## Current schema owners

| Constant | Owner | Persistent surface |
|---|---|---|
| `AUTHORITY_SCHEMA_VERSION` | `daecore.config.authority` | Installation authority `~/.daecore/daecore.toml` |
| `SOURCE_CONFIG_SCHEMA_VERSION` | `daecore.config.schema` | Nested normalized source payloads used by one-time intake and generation manifests; not a second live config file |
| `SCHEMA_VERSION` | `daecore.storage.schema` | Encrypted retrieval-index generations |
| `ENCRYPTED_SCHEMA_VERSION` | `daecore.storage.encrypted_schema` | Canonical `store.enc` tables |
| `MEMORY_SCHEMA_VERSION` | `daecore.schema_versions` (re-exported by `daecore.memory.schema`) | Memory record and event payloads inside `store.enc` |
| `ENCRYPTED_META_SCHEMA_VERSION` | `daecore.storage.encrypted_meta_schema` | Installation-global `meta.enc` tables |
| `SYNC_POLICY_SCHEMA_VERSION` | `daecore.daemon.sync_policy` | Installation-global `~/.daecore/sync-policy.json` automatic-sync choice |

Protocol envelopes, backups, portable archives, and evaluation artifacts own
their own versions near their serializers. They are not aliases for the live
storage schemas above.

The current runtime declares retrieval-index `SCHEMA_VERSION` **20**,
canonical-store `ENCRYPTED_SCHEMA_VERSION` **10**, memory-payload
`MEMORY_SCHEMA_VERSION` **9**, and encrypted-meta
`ENCRYPTED_META_SCHEMA_VERSION` **4**. These are independent equality tokens;
their matching decimal values do not make them one version. Store/payload
Payload schema 8 and index schema 20 are the typed-evidence-identity cut: durable
references carry their owning namespace and a full-width body, while removed
tables are absent from current canonical state. Store schema 9 fenced lifecycle
events to the exact vocabulary the runtime reads and writes. Store schema 10
and payload schema 9 replace classified annotations with one event-linked
additive-note shape and remove annotation-driven lifecycle changes.

Record-hold validation has a separate validator revision. Changing parser or
validator semantics can therefore recheck held rows without pretending the
memory payload changed, while a payload change still moves
`MEMORY_SCHEMA_VERSION` and is refused by a runtime that does not own an exact
conversion.

A constant names what the runtime reads and writes, not what an installation
already holds on disk. Installed state changes only when an upgrade acts on it:
a store stamped with an earlier encrypted schema is refused without mutation
until its data is brought to the current schema, and the served index keeps its
generation until a rebuild publishes a new one. Existing index generations are
never altered in place — `daecore refresh --all` builds a fresh schema-20
generation before the pointer changes.

## Steady-state rule: one schema per surface

The runtime reads and writes only the schema named by each current constant.
It does not carry a ladder of historical layouts or silently modify persistent
state while opening it.

- A non-current configuration is rejected by the config loader.
- A non-current retrieval index is reported as drift. Reconciliation rebuilds
  an immutable generation with `daecore refresh --all` and atomically selects
  it; the old generation is never rewritten in place.
- A non-current canonical store, memory payload, or encrypted meta-store is
  refused without mutation. The operator must use a runtime that matches the
  data or an explicitly designed, maintenance-fenced upgrade release.

Migration machinery is milestone-scoped. When a change cannot be expressed as
a fresh index generation, its upgrade code must:

1. bind the exact source and target schemas;
2. run under the installation maintenance fence;
3. prove rollback or safe continuation after interruption;
4. validate the activated target through normal read and write paths; and
5. be removed from the steady-state runtime after the installed data is
   permanently upgraded.

This keeps compatibility policy explicit instead of accumulating dormant
branches for layouts the current installation no longer has.

## Coordination rule

A change touching multiple persistent surfaces must bump every affected
constant in the same release and use one fenced activation protocol to prove
their cross-surface invariants. A change touching one surface moves only that
surface's constant.

Schema constants are opaque equality tokens. Do not encode migration semantics
in decimal components or compare versions to choose a historical code path.

## Operational checks

`daecore doctor` and the ordinary open paths compare the stored stamps and
structural inventories with the current owners above. A mismatch is a refusal
or an explicit rebuild action, never an implicit compatibility rewrite.
