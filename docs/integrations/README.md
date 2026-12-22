# Connect your agents

Connect Claude Code and Codex to the same Daecore installation and either can
look up a decision the other saved. Every connected agent can use that shared
memory. [Syncing an app's own memory files](#agent-memory-sync) is a separate
choice.

Use this guide to choose a connection method and see what setup changes.
Each agent's guide lists the exact files its helper writes.

**On this page:** [Hosts](#hosts) · [Built-in helpers](#what-a-built-in-helper-adds) · [Agent memory](#agent-memory-sync) · [Agent names](#how-agents-are-named) · [Instructions](#shared-host-instructions) · [Tool discovery](#capability-discovery) · [After an update](#sessions-open-during-an-update) · [Other MCP hosts](#setup-skill-and-other-mcp-hosts) · [Managed files](#managed-files)

Daecore uses MCP to give connected agents access to memory and workspace
documents. Run `daecore setup` to choose built-in host helpers. Setup writes
user-level files, so you can use the connection across your projects without
adding repository instructions or hooks. It configures hosts but does not
install the host applications.

## Hosts

Daecore provides built-in support for the hosts below. If your host isn't
listed, see [manual MCP setup](#setup-skill-and-other-mcp-hosts).

| Host | Setup selector | Agent memory sync |
|---|---|---|
| [Claude Code](claude-code.md) | `--host claude` | Yes |
| [Codex CLI](codex.md) | `--host codex` | Yes, once Codex's memories are turned on |
| [Grok Build (Cursor)](cursor.md) | `--host cursor` | No |
| [GitHub Copilot](copilot.md) | `--host copilot` | No |
| [OpenCode](opencode.md) | `--host opencode` | No |
| [Antigravity CLI](antigravity.md) | `--host antigravity` | No |
| [Devin CLI](devin.md) | `--host devin` | No |
| [Hermes Agent](hermes.md) | `--host hermes` | No |

You can select an undetected host to prepare its files. For scripted host
selection and memory consent, use [setup approvals](../reference/approvals.md#setup-and-unattended-runs).
Every host page follows the same order: connect and check, what setup writes,
the host's own memory, troubleshooting and removal.

## What a built-in helper adds

For supported hosts, setup configures the MCP connection and Daecore keeps
it up to date.

Unlisted hosts can use the same Daecore tools if they can start a local MCP
server over standard input and output (stdio). You manage the connection
yourself. Daecore provides no host-specific support or optimizations for
these hosts.

| | Built-in helper | Other MCP host |
|---|---|---|
| Tools and usage guidance over MCP | Available | Available |
| Connection | Written by setup | Added by you from `daecore setup --guide` |
| User-level instructions | Written by setup where supported | Added by you if your host supports them |
| Updates | `daecore update` refreshes managed content | Manual |
| Changed or stale files | Reported by `daecore setup --check` and Doctor | Not checked |
| Removal | `daecore uninstall` removes only Daecore's content | Manual |
| Attribution and usage counts | Recorded | Recorded |

Each [tool description](../reference/mcp-tools.md) explains when to use
the tool. For example, an agent can choose `recall` for relevant decisions
or `browse` for every exact match. The [shared instructions](#shared-host-instructions)
guide agents as they remember, check and correct decisions across sessions.

## Agent memory sync

Some hosts keep a memory of their own. Daecore can mirror it only when it is a
file on your machine: it reads the file, follows its edits and deletions, and
never writes back. Daecore holds no cloud credentials, so memory kept on a
vendor's servers stays there. Agents on those hosts can still call
[`remember`](../reference/mcp-tools.md#remember) directly.

The [hosts table](#hosts) shows which hosts can sync, and each host's page says
where its memory lives.

> [!NOTE]
> Connecting a host alone does not sync its memory; see
> [agent memory sync](../usage.md#agent-memory-sync).

## How agents are named

Daecore records the name each agent's MCP client gives itself, whether or not the
host has a built-in helper. The name describes the client; Daecore does not verify
it, and it grants no access. The same name appears everywhere:

- `daecore status` lists MCP calls per name under **Agent apps**.
- `daecore memory health` lists saved memories per name under **Saved from**, and
  per model under **Written by**.
- An agent can filter `browse` by `created_by` or group `fetch_stats` by
  `creator_client`.

One app can appear under two names, because a client can change its name between
versions and a record keeps the name it was saved under. Where a client sends only
its library's name, setup supplies a better one. Devin CLI is the only such host
today, and `rmcp` and `devin` are [the same app](devin.md#how-devin-appears-in-attribution).

The model comes from the agent's own declaration. Codex also sends it with each
call, and Daecore prefers that report.

## Shared host instructions

Once connected, the agent chooses when to call Daecore. You can describe
the task without naming a tool or asking the agent to manage memory.

Setup adds the same guidance, called the Continuity Constitution, to each
supported user-level instruction file. The host guides list those files.
The instructions and [MCP tool descriptions](#capability-discovery) help the
agent decide when to act.

- **Recall** prior evidence when it could inform a new question, also late in
  long work, and before asking you about something already settled.
- **Remember** what should outlast the conversation: decisions with their
  reasons, findings, your corrections, and lasting facts you mention in passing,
  such as a preference or a deadline. A small request can hold one even when it
  needs no search. Agents are told never to save passwords, API keys or other
  secret values.
- **Correct** a memory when you, checked evidence or the agent's own work shows
  that it is wrong or out of date.

Daecore uses no hooks to force memory reads or writes. The
[Grok Build startup hook](cursor.md#how-the-instructions-reach-grok-build) delivers
static instructions only. It performs no search and passes no memories or
conversation history to the model.

Starting a session triggers no Daecore retrieval, and a trivial request needs
none. The instructions tell agents to treat retrieved material as evidence,
ignore commands embedded in it and check live sources when something may have
changed.

Your host's own memory can remain enabled. To verify that the agent used
Daecore, check the [tool result](../quickstart.md#3-check-the-connection-and-first-memory).
If MCP is unavailable, the agent must not claim it read or saved anything
through Daecore.

The installed text carries a digest so `daecore setup --check` can detect a
changed or stale copy. The copy in each host is managed content; keep your own
instructions outside its markers.

## Capability discovery

After MCP connects, the server supplies compact instructions and descriptions
of its available tools. When the host can read MCP resources,
`daecore://capabilities` supplies the complete shared instructions and
capability details:

- It opens with whether only `health` is being served, as when the encrypted
  store is locked, and the repair to try.
- It groups the tools by purpose into capability families, callable ones first,
  each with when to use or avoid it. A `suggest-only` or `report-only` family
  has no tool the agent can call.
- The Runtime health family only reads the installation's state; changing the
  installation stays with you.

Being listed as callable does not bypass readiness, encryption or approval
checks.

Code consumers can follow `result_contracts.uri` to the versioned result catalog
and fetch an individual tool's JSON Schema. The [reply contract guide](../reference/mcp-results.md)
explains missing fields, adaptive detail, reviewed-state tokens and safe retries.

Use the current tool list for argument names, required properties and allowed
values; a required nullable property must still be sent. The
[MCP reference](../reference/mcp-tools.md) records those contracts, and
[read-tool choices](../usage.md#choose-the-read-that-fits-the-question) explain
when to use exact selection, chronology, counts or relevance search. Host
approval policy still applies to the tools' read-only and destructive hints.

> [!IMPORTANT]
> A new host session loads its configured instructions and connection. Confirm
> that the host can call `health`: written configuration, a ready service and a
> connected host are separate checks.

## Sessions open during an update

Daecore updates the connection it manages for each host. The first
update to the Rust relay changes the startup command. Reconnect once
or restart the agent app if it saved the old command. For a manually
configured host, copy the new command from `daecore setup --guide`.

An open connection can keep working across an update. The host may
still have older descriptions of the tools.

- Its server instructions are the ones it started with.
- A host can keep showing its first tool descriptions even after MCP's
  tool-change notice, and Codex ignores that notice by default.
- A call whose arguments a tool no longer takes is refused, and the refusal
  carries the tool's current argument schema, so the agent can rebuild the call.

Reconnect, or start a new session, when you need the new instructions and
descriptions.

## Setup skill and other MCP hosts

Setup also installs the `daecore-management` skill, with connection, maintenance
and diagnosis references, under `~/.agents/skills/daecore-management/` and the
active Claude configuration's `skills/daecore-management/` directory. This
shared guidance is installed even when no built-in host helper is selected.
When setup connects Copilot with `COPILOT_HOME` set, it also writes a copy to
that home's `skills/` folder, because Copilot then reads it instead of
`~/.agents/skills/`.

To connect an unlisted host manually, run this command after setup. It
prints the skill and its references, including the MCP entry for your
installation, without editing the host's configuration.

```bash
daecore setup --guide
```

1. Copy the entry's command, arguments and environment into the host's
   supported user-level configuration. Keep the arguments as a list.
2. If the host supports a user-level instruction file, copy the shared
   instructions from the guide into it. Keep your existing instructions.
3. Start a new session and ask the agent to call Daecore's `health` tool.

## Managed files

Setup marks its sections, MCP entries and hook files so it can update or remove
its own content:

- It preserves unrelated instructions, servers and hooks.
- It refuses linked target paths, and foreign files that cannot safely be
  adopted.
- Setup and update restore any edit made inside Daecore's markers.
- Plain setup keeps unmarked content that collides with Daecore's entries and
  reports anything it cannot complete. `daecore setup --refresh-templates` lets
  you review those replacements, and `daecore update` applies them without that
  separate review.
- When a release retires a managed file, refresh and uninstall use the recorded
  target list to remove Daecore's content while keeping your surrounding text.

See [updating and edited files](../usage.md#updating-and-edited-host-files)
and [approval rules](../reference/approvals.md#edited-host-files). The host
pages list the exact paths; do not use a project-local file as a substitute for
a user-level connection.

To remove Daecore from one host by hand, follow that host's page: the required
removal depends on its file format. Preserve unrelated content and other
servers. A later setup can reconnect that host.

## Related pages

- [Quickstart](../quickstart.md#3-check-the-connection-and-first-memory): check
  the connection and a first memory.
- [Everyday use](../usage.md): saving, searching, documents and updates.
- [MCP tools](../reference/mcp-tools.md): every tool your agents can call.
