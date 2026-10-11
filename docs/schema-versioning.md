# Schema versioning

Daecore has several independently versioned persistent surfaces. There is no
single global on-disk version, and one surface changing does not imply that the
others changed.

The repository also contains wire protocols, machine-output schemas, semantic
identity recipes, model and policy identities, evaluation artifacts, and
external protocol versions. They are not all database schemas and must not be
managed as if they were. The executable inventory in
`tests/architecture/_version_contracts.py` classifies every version-shaped
Python owner and every remaining Python writer or reader literal under
`src/daecore`. Architecture tests fail when a new token appears without an
owner, compatibility rule, test owner, or explicit product-domain disposition.
Domain-owned rows are inventory debt, not a claim that their boundary behavior
has already been tested; they must become current contracts when that domain is
worked on.

## Contract classes

| Class | What a change means | Required response |
|---|---|---|
| Persisted schema | Stored bytes or tables have a different meaning | Bump the owning token and use its declared exact-refusal, rebuild, reset, or fenced-conversion policy |
| Wire protocol | Two independently running components exchange a different envelope | Change the protocol owner and every intentional mirror together; prove old/new behavior at the boundary |
| Machine output | A supported JSON consumer sees a different object | Change the command/resource owner and its shape test; additive compatibility is allowed only where explicitly declared |
| Semantic identity | A digest, fingerprint, cache key, or content identity has a different recipe | Change the recipe identity and golden vectors; never treat the number as a migration counter |
| Model or policy identity | Qualified behavior, model realization, or policy text changed | Recompute and prove the identity from its authoritative body or artifact |
| Evaluation artifact | Frozen evidence uses a different file or record contract | Keep the version with the owning campaign and never make product startup depend on a private result format |
| External standard | Daecore interoperates with a version chosen elsewhere | Follow the external negotiation or dependency policy; Daecore does not bump it |

There is deliberately no automatic version incrementer. Source code cannot
reliably infer whether a field change is compatible, whether a digest recipe
changed, or whether a file is disposable and rebuildable. Automatic bumping
would turn a review decision into ceremony and could bless an incomplete
conversion. The guard instead makes the decision unavoidable and keeps one
runtime owner for each current contract.

## Current schema owners

| Constant | Owner | Persistent surface |
|---|---|---|
| `AUTHORITY_SCHEMA_VERSION` | `daecore.config.authority` | Installation authority `~/.daecore/daecore.toml` |
| `SOURCE_CONFIG_SCHEMA_VERSION` | `daecore.config.schema` | Nested normalized source payloads carried by generation manifests; not a second live config file |
| `SCHEMA_VERSION` | `daecore.storage.index.schema` | Encrypted retrieval-index generations |
| `ENCRYPTED_SCHEMA_VERSION` | `daecore.memory.canonical.store_schema` | Canonical `store.enc` tables |
| `MEMORY_SCHEMA_VERSION` | `daecore.schema_versions` (re-exported by `daecore.memory.records.schema`) | Memory record and event payloads inside `store.enc` |
| `ENCRYPTED_META_SCHEMA_VERSION` | `daecore.storage.encrypted_meta_schema` | Installation-global `meta.enc` tables |
| `SYNC_POLICY_SCHEMA_VERSION` | `daecore.daemon.sync_policy` | Installation-global `~/.daecore/sync-policy.json` automatic-sync choice |
| `REGISTRY_VERSION` | `daecore.workspace.registry` | Installation-global workspace registry in `~/.daecore/config.toml` |
| `CONSENT_SCHEMA_VERSION` | `daecore.memory.consent` | Native-memory consent and lifecycle state in `~/.daecore/external_imports.json` |
| `DISCOVERY_SCHEMA_VERSION` | `daecore.sync.discovery` | Read-only native-source discovery evidence in `~/.daecore/native-discovery.json` |

Current machine-output owners include `STATUS_SCHEMA_VERSION = 5` for
`status --json`, `DOCTOR_JSON_SCHEMA_VERSION = 4` for both Doctor tiers, and
`ASSURANCE_REPORT_SCHEMA_VERSION = 2` for assurance audit and monitoring
reports. These version rendered contracts, not database layouts.

Protocol envelopes, backups, continuity-transfer contracts (the receive file,
the wire, the private request state, the publication receipt, and the typed
result), and evaluation artifacts own their own versions near their
serializers. They are not aliases for the live storage schemas above.

The current runtime declares retrieval-index `SCHEMA_VERSION` **21**,
canonical-store `ENCRYPTED_SCHEMA_VERSION` **12**, memory-payload
`MEMORY_SCHEMA_VERSION` **10**, and encrypted-meta
`ENCRYPTED_META_SCHEMA_VERSION` **5**. These are independent equality tokens;
their matching decimal values do not make them one version. Payload schema 8
and index schema 20 are the typed-evidence-identity cut: durable
references carry their owning namespace and a full-width body, while removed
tables are absent from current canonical state. Store schema 9 fenced lifecycle
events to the exact vocabulary the runtime reads and writes. Store schema 10
and payload schema 9 replaced classified annotations with one event-linked
additive-note shape. Store schema 11 and payload schema 10 add an opaque
record-incarnation identity plus the reverse reference index used by final
erasure; the public content-derived identity is unchanged. Store schema 12
adds indexed query metadata and chronology. Index schema 21 gives each exact
passage one vector and keyword entry, with separate occurrence identities.

Encrypted-meta schema 5 removes the producerless `chain_anchors` and
`assurance_chain_checkpoints` tables and the obsolete
`assurance_breach_state.acknowledged_at` field. Current state keeps one
signed-checkpoint chain and its atomic current Merkle boundary; event, ledger,
projection, checkpoint, and inclusion proof now share one integrity owner. The
runtime deliberately refuses schema 4 rather than retaining dormant tables or
compatibility readers. The supported local installation completed that cut and
the one-time converter was removed. Before activating any later candidate,
`daecore update` opens an existing `meta.enc` read-only through that candidate's
exact validator; an unsupported predecessor is left unchanged and the active
runtime stays in place.

Workspace registry schema 2 and native-consent schema 2 are one coordinated
native-source identity cut. The registry now persists each workspace's stable
human source reference, and consent rows carry exact provider, source, path,
segment, and lifecycle identity. The runtime reads only those current shapes;
it does not derive missing fields from predecessor files. One-time conversion
and its checks belong outside the tracked runtime. `REGISTRY_SIGNATURE_VERSION` separately
owns the corpus-membership digest recipe, so adding registry metadata does not
re-key an unchanged workspace population.

Native-source consent describes the sources this installation can read on this
machine, and nothing else writes it. A continuity transfer converts the old
device's native memory into owned memory rather than granting it a source here,
so it never touches the ledger: schema 2 is the sole current contract, and the
ledger's bytes are identical through a transfer's success, refusal, rollback,
and crash recovery.

Erasure-ledger schema 4 retains two marker kinds in one checked table: an
exact-incarnation marker that refuses restoring the stored row, and an
identity-only marker that refuses re-deriving the memory automatically from a
surviving native mirror. The row records which duty each opaque HMAC serves,
and separate sealed high-water counts plus the retained request prove that an
identity marker cannot stand in for a missing incarnation marker. Schemas 2 and 3 are
unsupported pre-release states: candidate validation refuses them before
activation and leaves it unchanged. No converter or predecessor reader ships.
The earlier installed cut began without an erasure ledger. That observation does
not qualify a later promotion; each candidate must inspect the current authority.

Memory converted by a continuity transfer carries one bounded description of
where its wording came from, stamped `CONTINUITY_PROVENANCE_SCHEMA`. It is an
optional record field the ordinary record validator enforces, so adding it
advanced the record-validator revision rather than the memory payload schema.

Evidence-inspection schema 4 adds the typed continuity description returned
for converted or native-augmented owned memory. The inspection envelope is an
exact machine contract, so the new field advances its version even though the
underlying record metadata is additive.

The durable reference index has its own semantic revision because its table is
reconstructible while the meaning of a reference can evolve. Revision 2 treats
canonical content, alternate phrasings, and annotation note text as exact user
evidence rather than links. A writable open rebuilds an older projection once;
read-only recovery never rewrites it, and a newer unknown revision is refused.

Record-hold validation has a separate validator revision. Changing parser or
validator semantics can therefore recheck held rows without pretending the
memory payload changed, while a payload change still moves
`MEMORY_SCHEMA_VERSION` and is refused by a runtime that does not read that format.

A constant names what the runtime reads and writes, not what an installation
already holds on disk. Installed state changes only when an upgrade acts on it:
a store stamped with an earlier encrypted schema is refused without mutation
until its data is brought to the current schema, and the served index keeps its
generation until a rebuild publishes a new one. Existing index generations are
never altered in place — `daecore refresh --all` builds a fresh schema-21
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
  data or prepare the data externally before activating the new runtime.

One-time checking, pruning, and conversion scripts stay outside the tracked
repository and distribution. External preparation must:

1. bind the exact source and target schemas;
2. run under the installation maintenance fence;
3. test rollback or safe continuation after interruption;
4. validate the activated target through normal read and write paths; and
5. retain a rollback runtime that reads the prepared format, without relying
   on a hidden downgrade in the new runtime.

The tracked runtime owns current-format validation and recurring operations
such as checkpointing, rebuilding derived indexes, and update recovery.

## Coordination rule

A change touching multiple persistent surfaces must bump every affected
constant in the same release and use one fenced activation protocol to prove
their cross-surface invariants. A change touching one surface moves only that
surface's constant.

Schema constants are opaque equality tokens. Do not encode migration semantics
in decimal components or compare versions to choose a historical code path.

Before changing any registered contract:

1. map every writer, reader, mirror, persisted copy, and public renderer;
2. decide whether the change is compatible, refused, rebuilt, reset, or requires
   external fenced conversion;
3. change the single runtime owner and any intentional native-free mirror;
4. update the boundary test and the executable registry disposition; and
5. keep any one-time preparation and its fixtures outside the repository.

A version bump is required when the same token would otherwise let a current
reader accept bytes with a meaning it does not implement. A bump is not required
for comments, internal refactors, or a renderer change outside that contract's
declared shape. Coincidentally equal integers on separate surfaces remain
unrelated.

## Operational checks

`daecore doctor` and the ordinary open paths compare the stored stamps and
structural inventories with the current owners above. A mismatch is a refusal
or an explicit rebuild action, never an implicit compatibility rewrite.

Erasure-ledger schema 4 adds an explicit filtered request scope and direct/shared
impact counts; historical count is derived from total minus direct matches. Filter
text is never persisted. Current source refuses predecessor ledgers without changing
them and has no converter. Promotion must establish an absent ledger or schema 4;
source verification does not establish an installed ledger's format.
