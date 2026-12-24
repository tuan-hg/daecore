# Limitations

This page lists what Daecore does not do and where its results need care.
Daecore provides local memory and document search for one installation; it is
not a hosted knowledge service, a multi-user permission system or a replacement
for your source files.

**On this page:** [Retrieval and models](#retrieval-and-models) · [Documents](#documents-and-synchronization) · [Memory scope](#workspace-and-memory-scope) · [Recovery and transfer](#recovery-and-transfer) · [Operating conditions](#tested-systems-and-operating-conditions)

## Retrieval and models

Retrieval can miss useful evidence or return irrelevant passages. Candidate
selection, document structure and query context affect what a reranker can see.
Read result notices and inspect source passages before relying on an answer;
relevance scores do not establish that the content is true.

Search reads indexed passages, not your files. A passage can lag behind its
file until sync reads the edit, so check the file itself when it matters that
the text is current.

Each release pins its models: you cannot swap in another embedding model or
reranker. The published models are English-focused, and their development
measurements do not establish quality on other languages or unrelated documents.
Component scores and provider checks have the limits described on
[the evaluation page](evaluation.md).

Search on the CPU can be much slower than on a fast GPU:

- On a slower or busier machine, a search that cannot rerank all 45 candidates
  within the default 30-second tool limit reranks only the top 25 of them, or
  keeps the first-stage (fusion) order when even those do not fit; the reply
  says which. Two overlapping searches on the CPU wait for each other.
- The CPU profile reranks with the same model, with a relevance mapping
  measured on the CPU's own scores.
- While a GPU's reranker cannot serve, search reranks on the CPU at the CPU's
  speed, or keeps the first-stage (fusion) order when too little time remains.

Some GPUs, often integrated ones, rank passages more slowly than the CPU.
With automatic acceleration, setup and update choose the GPU only when it
ranks passages clearly faster. If the comparison is inconclusive, an update
keeps the current device when it can still verify it. See
[setup keeps the CPU](troubleshooting.md#setup-keeps-the-cpu-on-a-device-with-a-gpu).

Even on the current version, `daecore update` can download GPU software and
time an eligible GPU if the check is missing, stale or for a different GPU,
driver or runtime. Switching devices can require rebuilding the search index.
An explicit device choice stays in effect.

After an inconclusive check, a Linux graphics stack change or a laptop
switching between GPUs, run `daecore setup --accelerator auto` to check again.
If the driver refused the models, automatic checks retry only after a detected
device, driver or runtime change. To retry sooner, choose the GPU mode by
name, such as `daecore setup --accelerator vulkan`.
Status sees a driver update only after Daecore restarts.

Results can be unconfirmed:

- `unconfirmed_no_reranker` means reranking was turned off with
  `DAECORE_RERANK_MODE=off`.
- A reranker failure or a missing relevance calibration gives an `unconfirmed`
  selection with its reason.

Unconfirmed results keep a valid reranker's order if there is one, and the
first-stage order otherwise. They carry no calibrated confidence. A saved memory
in such a reply can add a [recall return](architecture/memory.md#recall-returns)
but cannot add a distinct return. Status, Doctor and result notices say what
is available.

A query that exceeds a configured ranking model's query window is refused with
`query_too_long` before searching. Shorten it or split independent questions;
Daecore does not silently search only the beginning.

## Documents and synchronization

Automatic discovery finds Markdown, reStructuredText, AsciiDoc, Org, PDF, Word
(`.docx`) and PowerPoint (`.pptx`) files. Plain `.txt` files, logs, local HTML
and records such as CSV, JSON, JSONL and NDJSON need a declared source.
Document extraction reads existing text with explicit coverage and resource limits.
OCR, protected files, legacy Office formats and embedded active content are
unsupported. See [document formats](reference/document-formats.md) and
[source settings](configuring.md#workspace-sources-and-discovery).

A registered directory does not index every file in it: ignore policy, source
containment, supported formats and parser decisions can leave a file out. Use
`daecore sources` to inspect the stored decision. Automatic
synchronization covers local workspace files and connected agent memory; it is
not hosted synchronization between machines.

A quote of a source file proves that its words still stand, not that the claim
resting on them holds. On a feature branch, quotes are compared with that
branch's files. A text document that no index holds, such as `requirements.txt`
or an ignored Markdown file, cannot be quoted.

A workspace scan visits at most 1,000,000 files and 500,000 directories outside
excluded folders. A scan that reaches either limit is incomplete, so Daecore
keeps the last complete index instead of publishing part of the workspace.
Scan time grows with the number of folders listed, and a large tree can take
minutes when its folders are not in the disk cache, so exclude large data folders
with [ignore rules](configuring.md#ignore-policy).

Available memory and the selected models limit what a machine can process:

- A background rebuild that cannot fit beside serving is deferred. The existing
  index stays available but can be stale until the reported foreground repair
  completes.
- A foreground rebuild can need an offline maintenance window, during which
  content reads are refused.

## Workspace and memory scope

Workspace selection scopes documents. Saved memories and connected agent memory
are shared across the installation, even when their metadata records an
originating workspace.

- Removing a workspace keeps those memories, and adding the folder again offers
  to link them to its new registration.
- Disconnecting an agent memory source removes Daecore's mirror without deleting
  the original host files.
- Memory that must stay isolated needs a separate installation.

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

`daecore memory export [FOLDER]` saves an encrypted file, and
`daecore memory import FILE` adds its memories beside the ones already on the
other device. Both need an interactive terminal.

- Import works without a workspace and while agent memory is connected. An exact
  match keeps this device's copy, even if that memory is retired.
- Projects link by the same Git remote or a unique matching name. If several
  local folders share the remote, run `daecore add FOLDER` on the one you want.
- Agent memory from the exporting device arrives as saved memory. Documents,
  settings and agent app connections stay on their original device.
- The file captures one point in time; export again to capture later changes.
- Export works while Daecore is disabled if no forget request is outstanding.
  Enable Daecore to run a forget request during export or to import.

A stored format this version cannot read is refused, and nothing changes. When a
release changes a stored format, the conversion ships inside that release and
`daecore update` runs it; there is no separate converter. When a compatibility
check fails, keep the files and the runtime that can read them, and do not
delete or relabel data to get past it. Recovery can stay blocked when its
journal, key or other required evidence cannot establish a safe continuation or
rollback.

[Erasure](erasure.md) removes saved memories through Daecore's supported
paths. It does not delete query history, source documents, host histories,
external backups or kept damaged-store copies, and neither encryption nor purge
promises to sanitize the physical disk. The full boundaries are on
[the privacy page](privacy-and-security.md#erasure-and-retained-copies).

## Tested systems and operating conditions

Daecore is tested on Windows 11 x64, macOS on Apple silicon and Linux x64 with
glibc: every change runs the full test suite on all three, and every release is
installed, set up, updated and removed on all three before it is published. A Mac
needs macOS 15 or later, and Linux needs glibc 2.28 or later.

Daecore's agent connection program and compiled core are built for those three
systems only, so an Intel Mac, ARM Linux or a musl-based Linux such as Alpine
cannot complete setup yet. Apple silicon can use a Metal execution profile; Intel
Macs cannot.

The encrypted stores need a verified local filesystem and usable key storage:

- On Linux, usable key storage means a running desktop keyring, such as GNOME
  Keyring or KWallet. A headless server, container or minimal WSL install often
  has none, and setup then refuses.
- A cloud-synced or network home can be refused. Changing `DAECORE_HOME` selects
  a path; it does not move existing state. Use the reported
  [relocation action](troubleshooting.md#setup-refuses-a-cloud-synced-or-network-home).

Daecore supports one installation per user account. The installation keeps a
private Python and the agent connection program outside its folder, and
`daecore uninstall --purge` removes both. A second home on the same account
would share them: purging either home removes them, and the other then needs
`daecore update` to repair its installation.

A tested system does not mean every GPU or driver is qualified. Setup and
Doctor check the selected execution profile, and a repair can need a package or
model download. Installing from source needs Rust to build the
[agent connection program](https://github.com/tuan-hg/daecore/blob/main/relay/README.md#build-from-a-checkout-or-source-archive),
unless the installed one already matches the source. Without a prebuilt core
wheel it also needs the core build toolchain; see
[core build requirements](https://github.com/tuan-hg/daecore/blob/main/core/README.md).

## Related pages

- [Everyday use](usage.md): saving, searching, documents and updates.
- [Privacy and security](privacy-and-security.md): what stays local and what
  agents receive.
- [Evaluation](evaluation.md): what the published measurements show.
