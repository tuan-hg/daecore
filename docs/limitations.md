# Limitations

Daecore provides local memory and document retrieval for an installation. It is
not a hosted knowledge service, a multi-user permission system or a replacement
for your source files. Start with [usage](usage.md) and
[privacy and security](privacy-and-security.md) for those boundaries.

## Retrieval and models

Retrieval can miss useful evidence or return irrelevant passages. Candidate
selection, document structure and query context affect what a reranker can see.
Read result notices and inspect source passages before relying on an answer;
relevance scores do not establish that the content is true.

The release's model artifacts are pinned. There is no supported per-installation
model registry or arbitrary embedder/reranker selection. The published models
are English-focused; semantic quality on unrelated languages and documents is
not established by their development panels. Component scores and provider checks
have the limits described on [the evaluation page](evaluation.md).

A CPU-only installation searches much more slowly than a profile with a GPU
accelerator, and a search can sometimes time out at the default 30-second tool
limit. The CPU profile reranks with the same model on the CPU, with a
relevance mapping measured on the CPU's own scores. On the 12-core Windows
machine where it was qualified, using four threads while other work also ran,
a warm search took 18.8 seconds at the median and 28.6 seconds at the 95th
percentile; 4 of 80 searches needed more than the 29.5 seconds the 30-second
limit leaves for ranking, so they would time out, and two overlapping searches
wait for each other. Slower or busier machines take longer, faster ones less:
this is a measurement on that machine, not a guarantee. A GPU profile ranks
the same results in about two seconds; while its GPU reranker cannot serve, it
ranks on the CPU at the CPU's speed, or keeps fusion order when too little
time remains.

`unconfirmed_no_reranker` means the operator turned reranking off. Reranker
failure or missing relevance calibration instead produces an `unconfirmed`
selection with its reason. Unconfirmed results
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
synchronization covers local workspace files and connected agent memory; it is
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

Workspace selection scopes documents. Saved memories and connected agent memory are shared across
the installation, even when its metadata records an originating workspace.
Removing a workspace keeps those memories. Adding the folder again offers to link them to its new registration. Disconnecting an agent memory source
removes Daecore's mirror without deleting the original host files. Separate
installations are needed when saved memory must remain isolated.

## Recovery and transfer

A checkpoint is an authenticated, installation-bound backup of the saved state
it inventories. It excludes derived indexes, model bundles, query telemetry
archives, source files and host configuration. Restore replaces that state and
rebuilds the index; it does not merge selected memories into a live store or
serve restored memory beside an unfinished index. See
[checkpoint recovery](troubleshooting.md#restoring-from-a-checkpoint).

Because a checkpoint restores only the installation that made it, it does not
help when a device is lost. Export now and then with `daecore memory export`,
and keep the file and its code apart; see
[moving to another device](moving.md#keep-an-export-in-case-this-device-is-lost).

`daecore memory export [FOLDER]` saves an encrypted file. `daecore memory import FILE`
adds new saved memories alongside the ones already on this device. It works
without a workspace and while agent memory is connected. You can link projects with the same Git remote or a unique matching name. If several local folders share the remote, run `daecore add FOLDER` on the one you want. An exact match keeps
its local state, even if the memory is retired. Both commands need an interactive terminal.
Export is available while Daecore is disabled if no forget request is outstanding.
Enable Daecore to run a scheduled forget during export or to add memories on this device.

Agent memory from the exporting device becomes saved memory. Documents,
settings and agent app connections stay on their original device.
The file captures one point in time. Export again to capture later changes.

A stored format this version cannot read is refused, and nothing changes. When a
release changes a stored format, the conversion ships inside that release and
`daecore update` runs it; there is no separate converter. Keep the files and the
runtime that can read them when a compatibility check fails; do not delete or
relabel data to bypass it.
Recovery may remain blocked when its journal, key or other required evidence
cannot establish a safe continuation or rollback.

[Erasure](erasure.md) governs saved-memory records through supported Daecore
paths. It does not delete query history, source documents, host histories,
external backups or retained damaged-store copies. Encryption and purge also do
not promise physical-media sanitization. The full boundaries are on
[the privacy page](privacy-and-security.md#erasure-and-retained-copies).

## Supported operating conditions

Windows 11 x64 is the tested platform. macOS and Linux may work, but they have
not been fully tested. Apple Silicon can use a Metal execution profile; Intel
Macs cannot.

The encrypted stores require a verified local filesystem and usable key storage.
A cloud-synced or network home can be refused. Changing `DAECORE_HOME` selects a
path; it does not relocate existing state. Use the reported
[relocation action](troubleshooting.md#setup-refuses-a-cloud-synced-or-network-home).

Daecore supports one installation per user account. The installation keeps a
private Python for its runtime, which `daecore uninstall --purge` removes. A
second home on the same account would share it: purging either home removes it,
and the other then needs `daecore update` to rebuild its runtime.

A tested platform does not mean every GPU or driver is qualified. Setup
and Doctor check the selected execution profile, and repair can require a package
or model download. A wheel-free source installation also needs the core build
toolchain. See [core build requirements](https://github.com/tuan-hg/daecore/blob/main/core/README.md).
