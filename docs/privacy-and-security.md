# Privacy and security

This page explains what stays on your device, what your agents receive, how
stored data is encrypted, and what erasing removes.

**On this page:** [Connecting and sharing](#what-you-connect-and-share) · [Network access](#local-processing-and-network-access) · [Keys](#stored-data-and-keys) · [Query logs](#query-logs) · [Diagnostics](#diagnostics-and-sharing-logs) · [Erasure](#erasure-and-retained-copies)

Search and its models run on your device. Connected agents receive what Daecore returns and handle it under their own settings and their provider's policies.

All your projects share saved memory and connected agent memory. A workspace limits only which documents a search covers.

## What you connect and share

When you add a workspace, search can find its project documents. Adding it also
connects Claude Code's memory of that project at the next sync, unless you
disconnected it or left it unticked in setup.

- Any other agent memory needs your consent, one source at a time. Connecting an
  agent app does not give it.
- The memory files stay with the app that wrote them. Before you connect a source,
  check its paths, because every project can then search it. See
  [agent memory sync](agent-memory.md#agent-memory-sync).
- A search covers only the documents of the workspaces it asks for, also when two
  agents work in different checkouts.
- To check a memory that quotes source code, Daecore opens the quoted file in its
  workspace. It never opens `.env` files or files that the workspace ignores.

> [!IMPORTANT]
> A workspace does not keep saved memory or agent memory confidential. Use separate
> installations when memory must be kept apart. Daecore does not control access for
> several users.

Once connected, an agent decides what to read, what to remember and when to correct a
memory, without a separate request from you. The permissions of your agent app govern
its tool calls. A change that one agent makes affects what other agents find later. A
[program of your own](programs.md) has the same access.

The [shared instructions](integrations/README.md#shared-instructions) tell agents to
treat what Daecore returns as evidence and to ignore instructions inside it. That is
advice to the agent, and it does not isolate hostile content.

The same instructions tell agents never to save secret values such as passwords
or API keys. Daecore does not scan saved memories for them. If an agent saved
one, [erase that memory](erasure.md) and replace the secret.

## Local processing and network access

Daecore's models run locally. Daecore uses the network for:

- installing, updates that you start and preparing the models, which can download
  packages and model files;
- checks for new releases, which contact PyPI and never install an update.

To turn these checks off, set `[updates] check = false` in
[the settings file](configuring.md#installation-wide-tables), then run `daecore restart`
so that the running service uses the change. This does not stop an update that you
start, or your agent's own network access.

Daecore sends no usage data. Its requests only fetch software, models and
release information. It also turns off the usage reports of ONNX Runtime, which
runs its models, and of the Hugging Face library, which downloads them.

Agent apps reach the service through an encrypted connection (HTTPS) that never leaves
your device. Both ends prove who they are. This protects the connection. It does not
protect Daecore from other programs that run under your user account. If a connection is
refused because of its certificate or identity, don't work around it; see
[connection troubleshooting](troubleshooting.md#agent-connection).

## Stored data and keys

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/keys-dark.svg">
  <img src="../assets/diagrams/keys-light.svg" alt="One master key per installation, kept in the operating system&#x27;s key store under your user account: Windows DPAPI or Credential Manager, the macOS Keychain, or a Linux desktop keyring. From it Daecore derives a separate key for saved memory, the index, backups, export staging and query logs. Your files, agent apps&#x27; memory files, settings, model caches and some diagnostic logs are not encrypted by Daecore." width="914">
</picture>

Saved memory and the index are stored encrypted on your device. Memory, the index,
backups and query logs each have a key of their own, derived from one master key.
Daecore does not encrypt your project's files or the memory files of Claude Code and
Codex. Settings, control files, downloaded models and some diagnostic logs are ordinary
files that other programs can read. [Files and folders](reference/files.md) lists each
one.

A fresh installation creates one master key, keeps it in the operating
system's key store under your user account, and records which store it used:

- **Windows:** DPAPI, or Credential Manager when DPAPI is unavailable.
- **macOS:** the login Keychain.
- **Linux:** a desktop keyring, such as GNOME Keyring or KWallet.

On a device with no usable key store, such as a server without a keyring, setup refuses,
because the key would be unprotected. Later starts use the recorded store only. Daecore
never changes to another store by itself, and never makes a new key while encrypted data
exists. If the store is unavailable or its key can't open the data, Daecore refuses to
read it.

Encryption does not protect what a terminal already shows or an agent already received,
or data that a program with the key is using. Protect your user account, your agent apps'
permissions and your backups. A copy of Daecore's folder is not a backup, because it can't
be opened without the key and the identity of this installation. See
[backing up and restoring memory](backup.md).

## Query logs

When an agent calls `recall`, Daecore records the question, the IDs, paths and scores of
the results, and how long the search took, with the names of the agent app and the
session when it knows them. The log is `queries.jsonl` in Daecore's folder. Every entry is
encrypted, also in the older parts of the log.

> [!NOTE]
> Query logs are kept until you delete them, and `daecore forget` does not remove them.

When the log grows, Daecore starts a new file and keeps the older ones. To stop it, set
`[query_log] enabled = false` in
[the settings file](configuring.md#installation-wide-tables), then run `daecore restart`.
What was logged before stays. `DAECORE_QUERY_LOG_PATH` can put the log somewhere else, and
you then look after its files there yourself.

The query log is the only place where Daecore keeps the text of a question. The encrypted
memory store also records which results each search returned, when, and to which agent app
or to the command line, but not what was asked. Turning off the query log does not turn
this off. Erasing a memory removes it from these records.

There is no command to delete query history. To remove it:

1. Run `daecore disable`.
2. Delete `queries.jsonl`, its numbered copies and the `queries.jsonl.archive`
   folder from Daecore's folder.
3. Run `daecore enable`.

Uninstalling removes the logs in Daecore's folder, but not a log you put elsewhere or
copies you made.

The query log can have gaps. If Daecore can't write an entry, the search still answers,
and a crash can lose the last entries. So it is not a complete record of what an agent
saw.

## Diagnostics and sharing logs

The other logs are ordinary text, and can hold file paths, IDs and error messages. They
include `mcp_events.jsonl`, `daemon_events.jsonl` and `reindex_events.jsonl`. Read
terminal output, logs and reports before you share them, even when they hold no whole
memory.

Don't rely on a tool to remove what is private. Keep the original to yourself, read every
excerpt before you publish it, and use the
[security reporting channel](../SECURITY.md) for sensitive reports.

## Erasure and retained copies

[Erasing memory](erasure.md) removes the saved memories you approved, with their older
versions, after a waiting period. Daecore keeps a record of the erasure, so that a
restore, an import or a rebuild can't bring them back. It can't remove every copy of the
words elsewhere. If an agent saves the same text again later, that is a new memory.

| Action | What goes, and what stays |
|---|---|
| Remove a workspace | The workspace, its indexed documents and its project links go. Your files and saved memory stay. Daecore keeps the project's name and Git remote, so that it can offer to link them again. |
| Disconnect agent memory | It leaves Daecore. The app's original files stay. |
| `daecore forget` | The saved memories you approved go, with their history. Query logs, agent memory, documents and copies outside Daecore stay. |
| `daecore uninstall` | An encrypted copy of your memory stays, with the key that a later setup needs. |
| `daecore uninstall --purge` | That copy and its key go too. The result says what could not be removed. |

Backups, files you copied, the histories of your agent apps, logs you put elsewhere and
the `recovery/damaged-<id>/` copies from a restore are kept separately, and a later
`daecore forget` does not delete them. Erasing also doesn't promise that nothing can be
recovered from the physical disk. Read what the command reports, and
[what a purge asks for](reference/approvals.md#uninstall-and-purge).

An export file holds your saved memories and their history as they were at one moment.
Anyone with the file and its six-word code can open it, so keep the two apart.

- The code appears once, on the device that made the file. Neither the JSON result nor
  the record of an import holds it.
- When a memory or its history names a project, the file holds the project's ID and
  name, the name of the device it comes from and the Git remote if Daecore knows one. It
  holds no folder paths and no Git credentials.
- When you link a project from the file to a folder here, Daecore can check citations in
  that folder, under the same rules as before. The connections and documents of each
  device stay where they are.
- An earlier export can still hold a memory you erased later.

## Related pages

- [Erasing memory](erasure.md): preview and confirm permanent removal.
- [Moving to another device](moving.md): exporting memories safely.
- [Limitations](limitations.md#recovery-and-moving-memories): what a backup and an
  export do not cover.
