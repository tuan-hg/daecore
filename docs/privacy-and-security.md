# Privacy and security

This page explains what stays on your machine, what your agents receive, how
stored data is encrypted, and what erasure removes.

**On this page:** [Connecting and sharing](#what-you-connect-and-share) · [Network access](#local-processing-and-network-access) · [Keys](#stored-data-and-keys) · [Query logs](#query-logs) · [Diagnostics](#diagnostics-and-sharing-logs) · [Erasure](#erasure-and-retained-copies)

Retrieval and model inference run on your machine. Connected agents receive the evidence Daecore returns and handle it under their own settings and provider policies.

Saved memories and connected agent memory are shared across your installation; workspaces scope documents, not memory.

## What you connect and share

Adding a workspace makes the documents it indexes available to search. It also
connects Claude Code's memory for that project at the next sync, unless you
disconnected it or left it unticked in setup.

- Every other agent memory connection needs its own consent, and connecting an
  agent app does not grant it.
- Agent memory files stay owned by their source. Review the source's paths and
  sharing boundary before connecting it; see
  [agent memory consent](agent-memory.md#agent-memory-sync).
- Workspace selection limits document results, including when requests come
  from different checkouts.
- To check a memory that quotes source code, Daecore opens the quoted file in its
  workspace. It never opens `.env` files or files that the workspace ignores.

> [!IMPORTANT]
> Workspaces are not a confidentiality boundary for saved memories or connected
> agent memory. Use separate installations when memory must be kept apart.
> Daecore is not a multi-user access-control service.

Once connected, an agent can decide which records to read, what to remember
and when to correct shared memories without a separate request from you. Your agent
app's permissions govern its tool calls. A change one agent makes can affect what
other agents find in later sessions. A [program of your own](programs.md) has the
same access.

The [shared instructions](integrations/README.md#shared-instructions)
tell agents to treat retrieved material as evidence and ignore instructions
embedded in it. That guidance provides no sandbox for hostile content.
Read [Approvals and unattended commands](reference/approvals.md) before connecting
sources.

The same instructions tell agents never to save secret values such as passwords
or API keys. Daecore does not scan saved memories for them. If an agent saved
one, [erase that memory](erasure.md) and replace the secret.

## Local processing and network access

Daecore's models run locally. Daecore uses the network for:

- installation, explicit updates and model preparation, which can download
  packages and model files;
- passive release checks, which contact PyPI and never install an update.

To turn passive checks off, set `[updates] check = false` in
[settings](configuring.md#installation-wide-tables), then run `daecore restart`
so the running service adopts the change. This does not stop an explicit update
or your agent's own network access.

Daecore sends no usage data. Its requests only fetch software, models and
release information. It also turns off the usage reports of ONNX Runtime, which
runs its models, and of the Hugging Face library, which downloads them.

The service connection uses loopback HTTPS with a pinned local identity and
authenticated requests. This protects that connection; it does not make the
service a hosted one, or isolate it from programs that can use your account's
credentials. Do not bypass certificate or identity refusals; see
[connection troubleshooting](troubleshooting.md#agent-connection).

## Stored data and keys

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/keys-dark.svg">
  <img src="../assets/diagrams/keys-light.svg" alt="One master key per installation, kept in the operating system&#x27;s key store under your user account: Windows DPAPI or Credential Manager, the macOS Keychain, or a Linux desktop keyring. From it Daecore derives a separate key for saved memory, the index, backups, export staging and query logs. Your files, agent apps&#x27; memory files, settings, model caches and some diagnostic logs are not encrypted by Daecore." width="914">
</picture>

Saved memory and retrieval data use encrypted local stores and payloads. Keys
for memory, indexes, backups and query logs are derived for their
separate purposes. Daecore does not encrypt your original workspace files or
agent memory files. Settings, control files, model caches and some diagnostic logs remain
readable as ordinary files. [Files and folders](reference/files.md) lists each one.

A fresh installation creates one master key, keeps it in the operating
system's key store under your user account, and records which store it used:

- **Windows:** DPAPI, or Credential Manager when DPAPI is unavailable.
- **macOS:** the login Keychain.
- **Linux:** a desktop keyring, such as GNOME Keyring or KWallet.

On a machine with no usable key store, such as a headless server without a
keyring, setup refuses rather than keep the key unprotected. Later starts use
the recorded store, without silently switching to another
one or minting a replacement over existing encrypted data. If that store is
unavailable or its key cannot open the data, content access is refused.

Encryption at rest does not protect evidence already displayed in a terminal or
sent to an agent, or data while a process with access to the key is using it.
Protect your account, your agent apps' permissions and backups. Copying the home directory
alone is not a portable recovery method: key access and installation identity
also matter. See [backing up and restoring memory](backup.md).

## Query logs

MCP `recall` can record raw query text, result references and paths, scores,
timing, and agent app and session identifiers when supplied. The default destination is
`queries.jsonl` under the Daecore home. Each record is encrypted under the
installation's query log key, including rotated and archived segments.

> [!NOTE]
> Query logs are kept until you delete them, and `forget` does not remove them.

Rotation preserves old encrypted segments. To stop future writes, set `[query_log] enabled =
false` in [settings](configuring.md#installation-wide-tables), then run
`daecore restart`. Existing history remains. `DAECORE_QUERY_LOG_PATH` can place
the log elsewhere, so account for that path and its retained segments separately.

The query log is the only place Daecore keeps query text. The encrypted memory
database records which results each recall delivered, when and
for which agent, or the CLI, but not what was asked. Disabling query logs does
not disable those records. Memory erasure removes their links to the erased
memories, and deliveries left with no links.

There is no command to delete query history. To remove it:

1. Run `daecore disable`.
2. Delete `queries.jsonl`, its numbered copies and the `queries.jsonl.archive`
   folder from Daecore's folder.
3. Run `daecore enable`.

Uninstalling removes the logs inside Daecore's folder that its removal plan
covers, but not a log you moved elsewhere or copies you made.

Query logging is best-effort: a missing key or a write failure drops the entry
without failing the recall, and a crash can lose the last unsynced entries. It is
not a complete record of everything an agent saw.

## Diagnostics and sharing logs

Operational logs can remain plaintext and include file paths, identifiers and
failure details. These include `mcp_events.jsonl`, `daemon_events.jsonl` and
`reindex_events.jsonl`; their rotation is separate from query-history retention.
Review terminal output, logs and reports before sharing them, even when they
contain no full memory text.

A capture redactor recognizes a limited set of layouts. A successful redaction
records that the operation ran; it is never approval to publish a trace. Keep
original evidence private, review any proposed excerpt yourself, and use the
[security reporting channel](../SECURITY.md) for sensitive reports.

## Erasure and retained copies

[Erasing memory](erasure.md) removes the approved saved memories and
their older revisions after the waiting period. Supported restore, import and
rebuild paths consult the retained erasure record. This is not a wipe of every
copy of the words, and deliberately saving the same text later creates a new
record that can be admitted.

| Action | Boundary |
|---|---|
| Remove a workspace | Removes its registration, indexed documents and project links. Original files and saved memory remain. Daecore retains the project name and portable Git remote for future link offers. |
| Disconnect agent memory | Revokes that source and removes Daecore's mirror; the app's original files remain. |
| `forget` | Erases the approved saved memories and cleans up associated database history; does not remove query logs, source-owned agent memory, documents or external copies. |
| Ordinary uninstall | Retains an encrypted memory bundle and the key material needed for later setup. |
| Uninstall with purge | Also removes that retained bundle and this installation's key material, subject to the reported removal result. |

Backups, manually copied files, agent histories, external log paths and
restore's `recovery/damaged-<id>/` copies have their own retention. A later
`forget` does not delete those files. Do not treat software erasure as a promise
of physical-media sanitization. Read the reported removal outcome and the
[uninstall approval contract](reference/approvals.md#uninstall-and-purge).

An export file holds a snapshot of saved memories and their history, and anyone
with the file and its six-word code can open it, so keep them apart.

- The code appears once on the exporting device and enters neither the JSON
  result nor the saved import record.
- When a memory or its history names a project, the file includes its project ID
  (an attribution label), display name, originating device label and any known
  portable Git remote, but no local folder paths or Git credentials.
- Confirming a project link lets Daecore read citations under that local
  folder's existing access rules. Each device's connections and workspace
  documents stay in place.
- An earlier export can still contain a memory you erased later.

## Related pages

- [Erasing memory](erasure.md): preview and confirm permanent removal.
- [Moving to another device](moving.md): exporting memories safely.
- [Limitations](limitations.md#recovery-and-transfer): what recovery and transfer
  do not cover.
