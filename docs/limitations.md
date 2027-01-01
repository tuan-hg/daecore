# Limitations

This page lists what Daecore does not do and where its results need care.
Daecore is a memory and a document search for one person on one device. It is not a
hosted service, it has no permissions for several users, and it does not replace your
files.

**On this page:** [Search and models](#search-and-models) · [Documents](#documents-and-sync) · [Memory scope](#workspace-and-memory-scope) · [Recovery and moving](#recovery-and-moving-memories) · [Operating conditions](#tested-systems-and-operating-conditions)

<a name="retrieval-and-models"></a>

## Search and models

A search can miss something useful, or return a passage that doesn't help. Read the
notices in a reply, and look at the source before you rely on an answer. A relevance
score says how well a passage fits the question, not whether it is true.

Search reads indexed passages, not your files. A passage can be older than its file
until sync reads the edit, so check the file itself when it matters that the text is
current.

Each release comes with its own models, and you can't use another embedding model or
reranker. How well they did in development doesn't say how well they do on your
documents. [Evaluation](evaluation.md) explains what the published measurements cover.

Search on the CPU can be much slower than on a fast GPU:

- On a slower or busier device, a search may not have the time to rerank all 50
  candidates, because a tool call has 30 seconds by default. It then reranks only the
  top 25, or keeps the first order (the *fusion order*) when even those do not fit. The
  reply says which. Two searches on the CPU at the same time wait for each other.
- After 30 minutes without use the models are unloaded, so the next search takes
  a few seconds longer and can reach that limit sooner. If other programs have
  taken the RAM by then, searches match words only until enough is free.
  [`model_idle_minutes`](configuring.md#installation-wide-tables) changes the time.
- While the reranker can't run on the GPU, search reranks on the CPU at the CPU's
  speed, or keeps the fusion order when too little time remains.

Some GPUs, often integrated ones, rank passages more slowly than the CPU. Setup
therefore times both and [uses the GPU only when it is clearly faster](troubleshooting.md#setup-keeps-the-cpu-on-a-device-with-a-gpu).

Results can be *unconfirmed*, which means that the last step, reranking, gave no usable
scores:

- `unconfirmed_no_reranker`: reranking is turned off with `DAECORE_RERANK_MODE=off`.
- `unconfirmed`: the reranker failed, or the measurement that turns its scores into a
  relevance estimate is missing. The reply gives the reason.

Unconfirmed results come in the reranker's order if it has one, and in the fusion order
otherwise. They carry no relevance estimate. A saved memory in such a reply can count as
a [recall return](architecture/memory.md#recall-returns), but not as a distinct one.
Status, Doctor and the notices in a reply say what is available.

A question that is too long for the search models is refused with `query_too_long`
before the search starts. Shorten it, or ask separate questions. Daecore never searches
only its beginning.

<a name="documents-and-synchronization"></a>

## Documents and sync

Daecore doesn't find every format by itself: plain text, logs, local HTML and record
files such as CSV and JSON need a
[declared source](configuring.md#workspace-sources-and-discovery). It reads the text a
file already holds. It doesn't recognize text in images (OCR), and it can't read
protected files, old Office formats or active content such as macros.
[Document formats](reference/document-formats.md) has the details and the limits.

Daecore doesn't index every file of a workspace. An ignore rule, the location, the
format or the content of a file can leave it out, and `daecore sources` shows why.
Automatic sync covers the files of your workspaces and connected agent memory on this
device. It does not sync two devices with each other.

A quote of a source file proves that its words still stand, not that the claim
resting on them holds. On a feature branch, quotes are compared with that
branch's files. A text document that no index holds, such as `requirements.txt`
or an ignored Markdown file, cannot be quoted.

A scan of a workspace visits at most 1,000,000 files and 500,000 folders, without the
excluded ones. A scan that reaches either limit is incomplete, so Daecore keeps the last
complete index and doesn't publish part of a workspace. A scan takes longer the more
folders there are, and a large tree can take minutes when its folders are not in the
disk cache. So exclude large data folders with
[ignore rules](configuring.md#ignore-policy).

The free RAM and GPU memory of the device limit what Daecore can build:

- A rebuild in the background waits when there is no room for it beside the running
  search. The index you have stays in use, and can be out of date until you run the
  repair that Daecore names.
- A rebuild that you start can pause Daecore. Until it ends, searches are refused.

## Workspace and memory scope

A workspace limits which documents a search covers. All your projects share saved memory
and connected agent memory, even when a memory records the workspace it came from.

- When you remove a workspace, its memories stay. When you add the folder again, Daecore
  offers to link them to it.
- When you disconnect agent memory, it leaves Daecore and the original files stay.
- Memory that must stay apart needs a separate installation.

<a name="recovery-and-transfer"></a>

## Recovery and moving memories

A [backup](backup.md) restores only the installation that made it, so it does
not help when a device is lost. Restoring replaces all saved memory; it cannot
bring back selected memories. Your settings file, your documents and the index
are not in it.

For a lost device, export now and then with `daecore memory export`, and keep
the file and its code apart; see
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
- Export works while Daecore is disabled, unless a request to erase memories is
  waiting. To run such a request, or to import, enable Daecore.

If this version can't read a stored format, it refuses and changes nothing. When a
release changes a stored format, `daecore update` converts your data; there is no
separate converter. If a check of the format fails, keep the files and the version of
Daecore that can read them, and don't delete or rename data to get past it. A recovery
stays blocked while Daecore can't tell whether it is safe to continue or to go back, for
example when a key is missing.

[Erasing](erasure.md) removes saved memories from Daecore. It does not delete your query
history, your documents, the histories of your agent apps, backups you keep elsewhere or
the copies of a damaged memory store. Neither encryption nor a purge promises that
nothing can be recovered from the physical disk.
[Privacy and security](privacy-and-security.md#erasure-and-retained-copies) lists what
each action removes.

## Tested systems and operating conditions

Daecore is tested on Windows 11 x64, macOS on Apple silicon and Linux x64 with
glibc: every change runs the full test suite on all three, and every release is
installed, set up, updated and removed on all three before it is published. A Mac
needs macOS 15 or later, and Linux needs glibc 2.28 or later.

Daecore's agent connection program and compiled core are built for those three
systems only, so an Intel Mac, ARM Linux or a musl-based Linux such as Alpine
cannot complete setup. On Apple silicon, the models can run on the GPU through Metal.

Daecore's encrypted files need a local drive and a place for their key:

- On Linux, that place is a running desktop keyring, such as GNOME Keyring or KWallet.
  A server, a container or a minimal WSL install often has none, and setup then refuses.
- Setup can refuse a folder on a network drive or in a cloud-synced folder. Changing
  `DAECORE_HOME` names another folder and moves nothing. See
  [how to move Daecore's folder](troubleshooting.md#setup-refuses-a-cloud-synced-or-network-home).

Daecore supports one installation per user account. It keeps a Python of its own and the
agent connection program outside Daecore's folder, and `daecore uninstall --purge`
removes both. A second folder on the same account would share them: purging one removes
them for the other too, which then needs `daecore update` as a repair. On Windows, both
would also share the sandbox that reads PDF, Word, PowerPoint and HTML files. It goes to
the one that starts last, unless the other is running.

Not every GPU or driver works, even on a tested system. Setup and Doctor check the one
you have, and a repair can need to download packages or models. Installing from source
needs Rust to build the
[agent connection program](https://github.com/tuan-hg/daecore/blob/main/relay/README.md#build-from-a-checkout-or-source-archive),
unless the installed one already matches the source. Without a prebuilt core
wheel it also needs the core build toolchain; see
[core build requirements](https://github.com/tuan-hg/daecore/blob/main/core/README.md).

## Related pages

- [Everyday use](usage.md): how agents recall, remember and correct.
- [Privacy and security](privacy-and-security.md): what stays local and what
  agents receive.
- [Evaluation](evaluation.md): what the published measurements show.
