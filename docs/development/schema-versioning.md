# Schema versioning

This reference lists the version tokens Daecore keeps for stored data,
exchanged messages and identity recipes, and how to change one. A token exists
only where a reader decides from it whether it can use the data; changing one
does not change the others. Read current values from their source owners: this
page records how to change them, not what they are.

**On this page:** [When to keep a token](#when-to-keep-a-token) · [Stored data](#stored-data) · [Results and messages](#results-and-messages) · [Identities](#identities-and-validation) · [Changing a contract](#changing-a-contract) · [Format changes after 0.3.0](#format-changes-across-releases)

## When to keep a token

Keep a manual counter only when its owner can name:

- the reader that checks it;
- what a mismatch does;
- why the package or content identity cannot make that decision instead.

Ordinary CLI output, generated MCP schemas and declarations within one package
have no counter of their own. Package stamps in setup files identify the
package that wrote them; they are not a separate format revision.

The [executable inventory](../../tests/architecture/_version_contracts.py) names
each version's owner, its compatibility rule and its test owner, including
smaller journals and caches. [Architecture checks](../../tests/architecture/test_version_contracts.py)
classify version-shaped declarations and literals, and verify that each declared
test owner exists and contains tests.

> [!NOTE]
> The checks do not discover every reader or writer, and an inventory entry
> alone does not prove its boundary behavior is tested.

## Stored data

| Data | Token and source owner | Change rule |
|---|---|---|
| Installation settings, `daecore.toml` | `AUTHORITY_SCHEMA_VERSION` in [config/authority.py](../../src/daecore/config/authority.py) | Change when the accepted file format changes; validate before accepting settings. |
| Retrieval index | `INDEX_SCHEMA_VERSION` in [schema_versions.py](../../src/daecore/schema_versions.py), re-exported as `SCHEMA_VERSION` by [storage/index/schema.py](../../src/daecore/storage/index/schema.py) | Change when anything the index saves changes shape. Build a new index and switch to it only after it passes validation; never alter a served index in place. |
| Memory store, `store.enc` | `ENCRYPTED_SCHEMA_VERSION` in [memory/canonical/store_schema.py](../../src/daecore/memory/canonical/store_schema.py) | Refuse unsupported table layouts without changing the file. |
| Memory records and events | `MEMORY_SCHEMA_VERSION` in [schema_versions.py](../../src/daecore/schema_versions.py), re-exported by [memory/records/schema.py](../../src/daecore/memory/records/schema.py) | Change when a record or event has a meaning an existing reader cannot implement. |
| Integrity and operation state, `meta.enc` | `ENCRYPTED_META_SCHEMA_VERSION` in [schema_versions.py](../../src/daecore/schema_versions.py), checked by [storage/encrypted_meta_schema.py](../../src/daecore/storage/encrypted_meta_schema.py) | Validate an existing file read-only; a refusal leaves the file unchanged. The previous version is read as it is. The first record that version cannot replay raises the file to the current one, in the same transaction. |
| Automatic-sync choice, `sync-policy.json` | `SYNC_POLICY_SCHEMA_VERSION` in [daemon/sync_policy.py](../../src/daecore/daemon/sync_policy.py) | Keep the reader, writer and policy tests together. |
| Workspace registry, `workspaces.toml` | `REGISTRY_VERSION` in [workspace/registry.py](../../src/daecore/workspace/registry.py) | Validate the exact stored shape; do not infer missing workspace identity fields. |
| Agent memory permissions, `external_imports.json` | `CONSENT_SCHEMA_VERSION` in [memory/consent.py](../../src/daecore/memory/consent.py) | Permissions describe sources on this device; adding saved memories from a file keeps them. |
| Agent memory source discovery, `native-discovery.json` | `DISCOVERY_SCHEMA_VERSION` in [sync/discovery.py](../../src/daecore/sync/discovery.py) | Keep discovery evidence apart from permission to import a source. Results another version wrote are discarded and rescanned. |
| Agent memory folder countdowns, `native-folders.json` | `FOLDERS_SCHEMA_VERSION` in [memory/native_folders.py](../../src/daecore/memory/native_folders.py) | Keep only what a later proof of absence needs. Another version or a damaged file reads as empty, which restarts a countdown and never shortens one. |
| Erasure ledger, `erasure.enc` | `ERASURE_LEDGER_SCHEMA_VERSION` in [memory/canonical/_erasure_schema.py](../../src/daecore/memory/canonical/_erasure_schema.py) | Keep the refusals that block restoring an erased instance, and the local exclusions for agent memory and export files. Validate an unsupported file without changing it. |
| Checkpoints | `CHECKPOINT_SCHEMA_VERSION` in [backup/checkpoint/contracts.py](../../src/daecore/backup/checkpoint/contracts.py) | Validate the complete backup contract and its recovery path, independently of the live store format. |

The index's shape includes its source descriptions, manifests and reports.
Readers that interpret the served layout open it with
`require_current_schema=True`.

### What an update checks

Before an update activates a runtime, that runtime reads each saved file it
accepts at only one version, with the file owner's strict reader:

- the settings, workspace registry, agent memory permissions and automatic-sync
  choice;
- the memory store, integrity state (which it also accepts at the previous
  version) and erasure ledger;
- the execution profile, the document pause and the setup records.

A file it cannot read stops the update with that file's path, and nothing
changes. The update leaves out the index, which is rebuilt, and checkpoints,
which restore checks. A new file that is accepted at only one version joins
`validate_runtime_state_compatibility` in
[daemon/candidate_checks.py](../../src/daecore/daemon/candidate_checks.py).

The format a release supports is not evidence of the format an installation
holds, and a source test cannot establish which bytes an installation holds.

> [!WARNING]
> Do not relabel an old file to make its stamp match, or delete it to bypass a
> refusal.

## Results and messages

| Boundary | Token and source owner | Change rule |
|---|---|---|
| MCP inputs and replies | Tool declarations and [generated result schemas](../../src/daecore/server/result_catalog.py) | No manual counter: discovery serves the current feature profile and a digest of the output schemas. |
| `status --json` | `STATUS_SCHEMA_VERSION` in [status/snapshot.py](../../src/daecore/status/snapshot.py) | The installation verifier rejects an unexpected version; update both sides and their tests. |
| `sources --json` | `SOURCES_SCHEMA_VERSION` in [status/sources.py](../../src/daecore/status/sources.py) | Advance when the workspace or file-decision result changes shape. The same version identifies success and failure envelopes. |
| Ordinary CLI results | [Shared result emission](../../src/daecore/cli/machine.py) and command-owned results | No counter. Keep success, refusal, interruption and unknown-outcome meanings together. |
| `doctor --json` | `DOCTOR_JSON_SCHEMA_VERSION` in [doctor/contracts.py](../../src/daecore/doctor/contracts.py) | The installation verifier rejects an unexpected version; update both sides and their tests. |
| Export file and encrypted manifest | `EXPORT_FILE_VERSION` in [export_file.py](../../src/daecore/transfer/export_file.py) | The header bounds the work needed to open the file; the manifest binds what the export holds. |
| Encrypted import job | `IMPORT_JOB_SCHEMA_VERSION` in [import_job.py](../../src/daecore/transfer/import_job.py) | The local job binds the validated manifest and verified publication to one maintenance operation and its journal. |
| Saved import result | `IMPORT_RESULT_SCHEMA_VERSION` in [history.py](../../src/daecore/transfer/history.py) | Require the exact version before using the encrypted result to verify or repair an import report. |
| Verified publication identity | `PUBLICATION_RECEIPT_SCHEMA_VERSION` in [contracts.py](../../src/daecore/transfer/contracts.py) | A fresh process checks the identities and links an import published before the job records success. |

Notes on the rows above:

- **MCP:** the output-schema digest covers neither inputs nor behavioral
  meaning. Generated JSON exports are not tracked.
- **CLI results:** search removes the daemon's wire stamp when it shows local
  times.
- **Export manifest:** it binds the export identity, the payload and store
  schemas, the counts, a digest of the members and one portable description of
  each project the members name.
- **Publication identity:** the fresh process checks the record, event,
  correction and index identities, the project links and the affected citation
  judgements.

Additive compatibility is allowed only where the owning contract says so. For
messages between independently running processes, test the old and new pairing
and every intentional copy of the protocol definition. An external standard's
version follows that standard's negotiation rules.

Each model worker is a private child process of the same unchanging runtime as
its parent. Its ready message and operation messages validate their actual
fields, so there is no separate worker protocol counter. The relay, the
daemon's retrieval, update probes and export files keep their own checked
boundaries.

## Identities and validation

| Meaning | Token and source owner | Change rule |
|---|---|---|
| Workspace membership digest | `REGISTRY_SIGNATURE_VERSION` in [workspace/registry.py](../../src/daecore/workspace/registry.py) | Change the digest recipe and its fixed test vectors together; unrelated registry metadata must not change membership identity. |
| Memory record validation | Runtime fingerprint in [record_holds.py](../../src/daecore/memory/canonical/record_holds.py) | A changed runtime rechecks the exact held bytes with its current validator; no validator counter or stored identity is needed. |
| Durable references | `DURABLE_REFERENCE_INDEX_REVISION` in [memory/canonical/reference_index.py](../../src/daecore/memory/canonical/reference_index.py) | Rebuild derived references on a writable open. Read-only recovery must not rewrite them, and an unknown newer revision is refused. |
| Transferred memory's origin description | `CONTINUITY_PROVENANCE_SCHEMA` in [memory/records/continuity_provenance.py](../../src/daecore/memory/records/continuity_provenance.py) | Validate this optional field through ordinary record validation; assess its validator, payload and inspection contracts separately. |

Other identities follow these rules:

- **Digest and cache-key revisions** describe recipes, not migration steps.
- **Model and policy identities** are derived from their actual files or text,
  and tested where they are used.
- **Evaluation file versions** belong to the tools that write and read them;
  product startup never depends on private evaluation results.
- **Catalog and operation-registry digests** hash their actual declarations,
  with no extra format salt. Checks for a mismatched registry generation still
  protect saved maintenance decisions.
- **Passages** use the index-wide geometry contract rather than repeating a
  version on each row. Separately exported evaluation records keep the geometry
  identity their own readers need.
- **Keywords** use one index-wide rule for splitting text into words, named by
  `WORD_RULE` in [storage/index/lexical.py](../../src/daecore/storage/index/lexical.py).
  An index split by another rule is not searched or added to. A rebuild can
  still start as a copy of it and split the stored text again, so a new rule
  needs neither a new index schema nor the files.
- **Document rows** carry the SHA-256 digest of their exact section input:
  the section's text as the file's stored document holds it. Every passage
  of the instance carries the same digest, so a change to how input is read
  changes the digest, and cutting the section into other passages does not.
  A CSV, JSON or log file has no sections: each of its passages is an input
  of its own, digested from its text.

## Changing a contract

Before changing a registered contract:

1. Map its writers, readers, intentional copies, stored bytes and public
   results.
2. Decide whether readers accept the change, refuse it, rebuild derived data,
   reset disposable state, or need preparation outside the product.
3. Change the owning token only when an unchanged token would let a reader
   accept bytes whose meaning it does not implement. Comments and internal
   refactors need no bump.
4. Update the boundary tests and the executable inventory. Test refusal and
   recovery as well as the successful path.
5. If several stored formats change together, prove they stay consistent
   through one guarded activation and its interruption paths.

There is no automatic version incrementer. A token is an opaque equality check,
not a step in an upgrade sequence, and equal numbers on different contracts are
unrelated.

### Rebuilding the index

A rebuild under a new index schema reuses earlier model work by what it reads,
not by the schema number. Vectors are kept when the earlier index's chunk,
search and vector definitions match the current ones exactly, and the text and
embedding contract are unchanged. A change to how stored vectors or text digests
are encoded must therefore change the owning storage or embedding contract.

The rebuild still writes and verifies a new index, ordinary readers reject the
earlier schema, and anything that fails a check is computed again.

## Format changes across releases

Before 0.3.0, one-time conversion tools and their data stay outside the tracked
product. Preparation outside the product must:

- bind the source and target formats;
- hold the installation's maintenance lock;
- test rollback or safe continuation;
- validate the prepared data through normal reads and writes;
- keep a runtime that can read it.

> [!IMPORTANT]
> From 0.3.0 on, a change to a stored file that cannot be rebuilt ships ordered,
> forward-only steps inside the release, and `daecore update` runs whichever
> steps an installation is missing, from any release back to 0.3.0.

A change that only adds record types needs no step when every older file is
already valid under the new version. The owner reads both versions and raises
the file's version with the first new record. An update opens the file before it
saves the copy that a failed update puts back, so opening a file never raises
its version: the previous release has to read that copy.

A step an installation may have run is never rewritten: a harmful one is
replaced for installations that have not run it, and the others get a repair.
Rebuildable data is rebuilt and throwaway data is discarded. The first release
that changes such a format adds the step runner; 0.3.0 has no older format to
convert.

The product owns current-format validation and the recurring checkpoint, index
rebuild and update recovery operations.

## Related pages

- [Tests](tests.md): source tests and the checks before a push.
- [Installed verification](installed-verification.md#update-from-an-earlier-build):
  proving an update from an earlier build.
