# Limitations

Daecore provides local memory and document retrieval for an installation. It is
not a hosted knowledge service, a multi-user permission system or a replacement
for your source files. Start with [usage](usage.md) and
[privacy and security](privacy-and-security.md) for those boundaries.

## Retrieval and models

Retrieval can miss useful evidence or return irrelevant passages. Candidate
selection, document structure and query context affect what a reranker can see.
Read result notices and inspect source passages before relying on an answer;
classification and relevance scores do not establish that the content is true.

The release's model artifacts are pinned. There is no supported per-installation
model registry or arbitrary embedder/reranker selection. The published models
are English-focused; semantic quality on unrelated languages and documents is
not established by their development panels. Component scores and provider checks
have the limits described on [the evaluation page](evaluation.md).

The CPU profile deliberately runs without a reranker; `unconfirmed_no_reranker`
names that normal posture. Reranker failure or missing relevance calibration
instead produces an `unconfirmed` selection with its reason. Unconfirmed results
keep a valid reranker's order if available and fusion order otherwise; they
carry no calibrated confidence or lifecycle credit. Status, Doctor and result
notices identify what is available; keep that distinction when comparing results.

A query that exceeds a configured ranking model's query window is refused with
`query_too_long` before searching. Shorten it or split independent questions;
Daecore does not silently search only the beginning.

## Documents and synchronization

Automatic discovery supports Markdown, text markup (reStructuredText, AsciiDoc
and Org), PDF, DOCX and PPTX. Plain `.txt` files, logs, local HTML, CSV, JSON,
JSONL and NDJSON files require explicit sources.
Document extraction reads existing text with explicit coverage and resource limits.
OCR, protected files, legacy Office formats and embedded active content are
unsupported. See [document formats](reference/document-formats.md) and
[source settings](configuring.md#workspace-sources-and-discovery).

Only admitted files enter the index. Ignore policy, source containment, supported
formats and parser decisions can exclude a file even when its directory is
registered. Use `daecore sources` to inspect the stored decision. Automatic
synchronization covers local workspace files and approved agent memory imports; it is
not hosted synchronization between machines.

A workspace scan visits at most 1,000,000 files and 500,000 directories outside
excluded folders. A scan that reaches either limit is incomplete, so Daecore
keeps the last complete index instead of publishing part of the workspace.
Scan time grows with the number of folders listed: a 554,000-file tree in
72,000 folders took about 12 seconds when its folders were in the disk cache
and several minutes when they were not, so exclude large data folders with
[ignore rules](configuring.md#ignore-policy).

A background rebuild that cannot fit alongside serving is deferred. The existing
index remains available but can be stale until the reported foreground repair
completes. A foreground rebuild can require an offline maintenance window;
content reads are then refused. Available memory and the selected models limit
what a particular machine can process.

## Workspace and memory scope

Workspace selection scopes documents. Saved and imported memory is shared across
the installation, even when its metadata records an originating workspace.
Removing a workspace does not erase those memories. Disconnecting an agent memory source
removes Daecore's mirror without deleting the original host files. Separate
installations are needed when saved memory must remain isolated.

## Recovery and transfer

A checkpoint is an authenticated, installation-bound backup of the saved state
it inventories. It excludes derived indexes, model bundles, query telemetry
archives, source files and host configuration. Restore replaces that state and
rebuilds the index; it does not merge selected memories into a live store or
serve restored memory beside an unfinished index. See
[checkpoint recovery](troubleshooting.md#restoring-from-a-checkpoint).

`daecore memory send` and `daecore memory receive` perform a direct authenticated
transfer to an empty destination, with approval at both ends. They do not provide
an offline export file, merge into existing memory, move documents or configure
the destination's source connections. Transferred agent memory becomes saved
memory on the destination rather than a live mirror of the old machine's files.

Unsupported stored formats are refused. No general converter or ladder of older
readers ships with the product. Keep the files and the runtime that can read them
when a compatibility check fails; do not delete or relabel data to bypass it.
Recovery may remain blocked when its journal, key or other required evidence
cannot establish a safe continuation or rollback.

[Erasure](erasure.md) governs saved-memory records through supported Daecore
paths. It does not delete query history, source documents, host histories,
external backups or retained damaged-store copies. Encryption and purge also do
not promise physical-media sanitization. The full boundaries are on
[the privacy page](privacy-and-security.md#erasure-and-retained-copies).

## Supported operating conditions

Windows 11 x64 remains the launch support target. Linux receives automated
build and installation checks; its full operating behavior and performance
are not qualified.

Apple Silicon has a Metal execution profile. Hosted qualification covers
macOS 15 on ARM64 with uv-managed Python 3.12: automatic and explicit profile
selection, strong key storage, installed memory and document retrieval,
checkpoint restore, daemon lifecycle, update and rollback, recovery after
interruption, and retained memory after uninstall and setup. Model checks
compare CPU and Metal at varied and maximum input
lengths.

These headless hosted checks do not establish physical-Mac performance,
desktop login or sleep behavior, an unfamiliar person's setup experience,
or other macOS and Python combinations. Intel Macs have no Metal profile.

On macOS, Daecore needs a Python whose SQLite module can load extensions,
because the keyword index loads the compiled core as one. uv's own Python
builds can; the python.org installer's cannot. To have uv use its own build,
install with `uv tool install --managed-python --python 3.12 daecore` to select
the interpreter used in the hosted qualification.

The encrypted stores require a verified local filesystem and usable key storage.
A cloud-synced or network home can be refused. Changing `DAECORE_HOME` selects a
path; it does not relocate existing state. Use the reported
[relocation action](troubleshooting.md#setup-refuses-a-cloud-synced-or-network-home).

A platform being supported does not mean every GPU or driver is qualified. Setup
and Doctor check the selected execution profile, and repair can require a package
or model download. A wheel-free source installation also needs the core build
toolchain. See [core build requirements](https://github.com/tuan-hg/daecore/blob/main/core/README.md).
