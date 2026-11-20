# Schema versioning

Daecore versions stored data, independently exchanged messages and identity
recipes where a reader makes a compatibility decision. A change to one does not
change the others. Read current values from their source owners; this page
records how to change them.

Keep a manual counter only when its owner can name the reader, what a mismatch
does, and why the existing package or content identity cannot make that decision.
Ordinary CLI output, generated MCP schemas and same-package declarations have no
independent counter. Package stamps in setup files identify their producer;
they are not a separate format revision to maintain.

The [executable inventory](../../tests/architecture/_version_contracts.py) names
version owners, compatibility rules and test owners, including smaller journals
and caches. [Architecture checks](../../tests/architecture/test_version_contracts.py)
classify version-shaped declarations and literals and verify that declared test
owners exist and contain tests. They do not discover every reader or writer. An
inventory entry alone does not prove that its boundary behavior has been tested.

## Stored data

| Data | Token and source owner | Change rule |
|---|---|---|
| Installation settings, `daecore.toml` | `AUTHORITY_SCHEMA_VERSION` in [config/authority.py](../../src/daecore/config/authority.py) | Change when the accepted file format changes; validate before accepting settings. |
| Retrieval index | `INDEX_SCHEMA_VERSION` in [schema_versions.py](../../src/daecore/schema_versions.py), re-exported as `SCHEMA_VERSION` by [storage/index/schema.py](../../src/daecore/storage/index/schema.py) | Change when anything the index saves changes shape, including its source descriptions, manifests and reports; readers that interpret the served layout open it with `require_current_schema=True`. Build a new index and switch the pointer only after it passes validation; never alter a served index in place. |
| Memory store, `store.enc` | `ENCRYPTED_SCHEMA_VERSION` in [memory/canonical/store_schema.py](../../src/daecore/memory/canonical/store_schema.py) | Refuse unsupported table layouts without changing the file. |
| Memory records and events | `MEMORY_SCHEMA_VERSION` in [schema_versions.py](../../src/daecore/schema_versions.py), re-exported by [memory/records/schema.py](../../src/daecore/memory/records/schema.py) | Change when a record or event has a meaning an existing reader cannot implement. |
| Integrity and operation state, `meta.enc` | `ENCRYPTED_META_SCHEMA_VERSION` in [storage/encrypted_meta_schema.py](../../src/daecore/storage/encrypted_meta_schema.py) | Validate an existing file read-only; refusal leaves the file unchanged. |
| Automatic-sync choice, `sync-policy.json` | `SYNC_POLICY_SCHEMA_VERSION` in [daemon/sync_policy.py](../../src/daecore/daemon/sync_policy.py) | Keep the reader, writer and policy tests together. |
| Workspace registry, `workspaces.toml` | `REGISTRY_VERSION` in [workspace/registry.py](../../src/daecore/workspace/registry.py) | Validate the exact stored shape; do not infer missing workspace identity fields. |
| Agent memory permissions, `external_imports.json` | `CONSENT_SCHEMA_VERSION` in [memory/consent.py](../../src/daecore/memory/consent.py) | Permissions describe sources on this device. Adding saved memories from a file preserves these grants. |
| Agent memory source discovery, `native-discovery.json` | `DISCOVERY_SCHEMA_VERSION` in [sync/discovery.py](../../src/daecore/sync/discovery.py) | Keep discovery evidence distinct from permission to import a source. Scan results another version wrote are discarded and rescanned. |
| Agent memory folder countdowns, `native-folders.json` | `FOLDERS_SCHEMA_VERSION` in [memory/native_folders.py](../../src/daecore/memory/native_folders.py) | Keep only what a later absence proof needs. Another version or a damaged file reads as empty, which restarts a countdown and never shortens one. |
| Erasure ledger, `erasure.enc` | `ERASURE_LEDGER_SCHEMA_VERSION` in [memory/canonical/erasure_ledger.py](../../src/daecore/memory/canonical/erasure_ledger.py) | Preserve exact-instance restore refusals and local exclusions for agent memory and export files. Validate unsupported files without changing them. |
| Checkpoints | `CHECKPOINT_SCHEMA_VERSION` in [backup/checkpoint/contracts.py](../../src/daecore/backup/checkpoint/contracts.py) | Validate the complete backup contract and its recovery path, independently of the live store format. |

Before an update activates a runtime, that runtime reads each saved file it
accepts at only one version with the file owner's strict reader: the settings,
registry, permissions, automatic-sync choice, memory store, integrity state and
erasure ledger above, plus the classifier installation, execution profile,
corpus pause and setup records. A file it cannot read stops the update with that
file's path, and nothing changes. The index is rebuilt and restore checks each
checkpoint, so the update leaves both out. A new exact-version file joins
`validate_runtime_state_compatibility` in
[daemon/candidate_checks.py](../../src/daecore/daemon/candidate_checks.py).

The supported format of a file is not evidence of the format already installed.
A source test cannot establish which bytes an installation holds. Do not relabel
an old file to make its stamp match, or delete it to bypass a refusal.

## Results and messages

| Boundary | Token and source owner | Change rule |
|---|---|---|
| MCP inputs and replies | Tool declarations and [generated result schemas](../../src/daecore/server/result_catalog.py) | Discovery serves the current feature profile and output-schema digest, with no manual family counter. The digest does not cover inputs or behavioral meaning. Generated JSON exports are not tracked. |
| `status --json` | `STATUS_SCHEMA_VERSION` in [status/snapshot.py](../../src/daecore/status/snapshot.py) | The installation verifier rejects an unexpected version; update both sides and their tests. |
| Ordinary CLI results | [Shared result emission](../../src/daecore/cli/machine.py) and command-owned results | No independent counter. Preserve success, refusal, interruption and unknown-outcome semantics together. Search removes the daemon wire stamp when presenting local times. |
| `doctor --json` | `DOCTOR_JSON_SCHEMA_VERSION` in [doctor/contracts.py](../../src/daecore/doctor/contracts.py) | The installation verifier rejects an unexpected version; update both sides and their tests. |
| Export file and encrypted manifest | `EXPORT_FILE_VERSION` in [export_file.py](../../src/daecore/transfer/export_file.py) | The header bounds the work needed to open the file. The manifest binds the export identity, payload and store schemas, counts, member digest and one portable descriptor for each project named by the members. |
| Encrypted import job | `IMPORT_JOB_SCHEMA_VERSION` in [import_job.py](../../src/daecore/transfer/import_job.py) | The local job binds the validated manifest and verified publication to one maintenance operation and journal. |
| Verified publication identity | `PUBLICATION_RECEIPT_SCHEMA_VERSION` in [contracts.py](../../src/daecore/transfer/contracts.py) | A fresh process checks the record, event, correction and index identities, project links and affected citation judgements before the job records success. |

Additive compatibility is permitted only when the owning contract explicitly
allows it. For messages between independently running processes, test the
old/new pairing and every intentional copy of the protocol definition. An
external standard's version follows that standard's negotiation rules.

Each model worker is a private child of the same immutable runtime as its
parent. Its ready frame and operation messages validate their actual fields;
there is no independent worker protocol counter. The relay, daemon retrieval,
update probes and export files retain their separately checked boundaries.

## Identities and validation

| Meaning | Token and source owner | Change rule |
|---|---|---|
| Workspace membership digest | `REGISTRY_SIGNATURE_VERSION` in [workspace/registry.py](../../src/daecore/workspace/registry.py) | Change the digest recipe and golden vectors together; unrelated registry metadata must not change membership identity. |
| Memory record validation | Runtime fingerprint in [record_holds.py](../../src/daecore/memory/canonical/record_holds.py) | A changed runtime rechecks exact held bytes under its current validator. No additional validator counter or stored identity is needed. |
| Durable references | `DURABLE_REFERENCE_INDEX_REVISION` in [memory/canonical/reference_index.py](../../src/daecore/memory/canonical/reference_index.py) | Rebuild derived references on a writable open; read-only recovery must not rewrite them, and an unknown newer revision is refused. |
| Transferred memory's origin description | `CONTINUITY_PROVENANCE_SCHEMA` in [memory/records/continuity_provenance.py](../../src/daecore/memory/records/continuity_provenance.py) | Validate this optional record field through ordinary record validation; assess its validator, payload and inspection contracts separately. |

Digest and cache-key revisions describe recipes, not migration steps. Model and
policy identities must be derived from their actual artifacts or text and tested
at their consumers. Evaluation-file versions belong to the tools that produce
and read them; product startup must not depend on private evaluation results.

Catalog and operation-registry digests hash their actual declarations without
an extra format salt. Registry-generation mismatch checks still protect saved
maintenance decisions. Passages use the index-wide geometry contract rather
than duplicate version columns; independently exported evaluation records keep
the geometry identity needed by their own readers.

Corpus rows carry the SHA-256 digest of their exact logical-section input,
assembled by [classifier/inputs.py](../../src/daecore/classifier/inputs.py).
Overflow parents and their passages copy that digest from the canonical unit.
Labels and their inference contract belong to the canonical store's derived
label table, outside the index and its build identity. A change to input assembly
changes the digest; a classifier upgrade does not require an index generation.

## Changing a contract

Before changing a registered contract:

1. Map its writers, readers, intentional copies, stored bytes and public results.
2. Decide whether readers accept the change, refuse it, rebuild derived data,
   reset disposable state, or require external preparation.
3. Change the owning token only when an unchanged token would let a reader
   accept bytes with a meaning it does not implement. Comments and internal
   refactors do not need a bump.
4. Update the boundary tests and executable inventory. Test refusal and recovery
   as well as the successful path.
5. If multiple stored formats change together, prove their consistency through
   one guarded activation and its interruption paths.

There is no automatic version incrementer. Opaque equality tokens do not encode an
upgrade sequence; identical numbers on different contracts have no relationship.

A rebuild under a new index schema reuses earlier inference by what it reads,
not by the schema number. Vectors are kept when the earlier index's chunk, search
and vector definitions match the current ones exactly and the text and
embedding contract are unchanged. A change to how stored vectors or text digests
are encoded must therefore change the owning storage or embedding contract. The rebuild
still writes and verifies a new index, ordinary serving readers reject the
earlier schema, and anything that fails a check is recomputed.

Before 0.3.0, one-time conversion tools and their data stay outside the tracked
product. External preparation must bind the source and target formats, hold the
installation maintenance lock, test rollback or safe continuation, validate the
prepared data through normal reads and writes, and retain a runtime that can
read it.

From 0.3.0 on, a change to a stored file that cannot be rebuilt ships ordered,
forward-only steps inside the release, and `daecore update` runs whichever steps
an installation is missing, from any release back to 0.3.0. A step an
installation may have run is never rewritten; a harmful one is replaced for
installations that have not run it, and the others get a repair. Rebuildable
data is rebuilt and throwaway data is discarded. The first release that changes
such a format adds the step runner; 0.3.0 has no older format to convert.

The product owns current-format validation and recurring checkpoint, index
rebuild and update recovery operations.

Use [the test guide](tests.md) for source and installed-candidate checks.
