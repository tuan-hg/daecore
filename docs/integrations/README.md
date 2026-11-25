# Connect your agents

Daecore uses MCP to give connected agents access to memory and workspace
documents. Run `daecore setup` to choose built-in host helpers. Setup writes
user-level files, so you can use the connection across your projects without
adding repository instructions or hooks. It configures hosts but does not
install the host applications.

## Hosts

| Host | Setup selector | Host-specific details |
|---|---|---|
| Claude Code | `--host claude` | [Rules file, active profile and MCP loading](claude-code.md) |
| Codex CLI | `--host codex` | [User instructions, MCP and tool approvals](codex.md) |
| Cursor | `--host cursor` | [Static session hook and MCP registration](cursor.md) |
| GitHub Copilot | `--host copilot` | [CLI and VS Code Agent Host paths](copilot.md) |
| OpenCode | `--host opencode` | [User configuration, instructions and JSONC](opencode.md) |
| Antigravity CLI | `--host antigravity` | [CLI rules and shared MCP configuration](antigravity.md) |
| Devin CLI | `--host devin` | [Global rule, MCP configuration and imported connections](devin.md) |
| Hermes Agent | `--host hermes` | [Persona-file section, MCP configuration and profiles](hermes.md) |

You can select an undetected host to prepare its files. For scripted host
selection and memory consent, use [setup approvals](../reference/approvals.md#setup-and-unattended-runs).

## What a built-in helper adds

Any MCP-compatible host can use every Daecore tool. A built-in helper does the
wiring for you and keeps it current:

| | Built-in helper | Other MCP host |
|---|---|---|
| Daecore's tools | Available | Available |
| Connection | Written by setup | Added by you from `daecore setup --guide` |
| Shared instructions | Loaded from a managed file | Only if you copy them into a user-level instruction file |
| Updates | `daecore update` refreshes managed content | Manual |
| Changed or stale files | Reported by `daecore setup --check` and Doctor | Not checked |
| Removal | `daecore uninstall` removes only Daecore's content | Manual |
| Attribution and usage counts | Recorded | Recorded |

The shared instructions are the main difference. Without them an agent can reach
the tools, but may not be told when to use them.

## Which hosts support agent memory sync

Some hosts keep a memory of their own. Daecore can mirror it only when it is a
file on your machine: it reads the file, follows its edits and deletions, and
never writes back. Daecore holds no cloud credentials, so memory kept on a
vendor's servers stays there. Agents on those hosts can still save to Daecore
directly.

| Host | Where its memory lives | Can sync |
|---|---|---|
| Claude Code | Local files | Yes |
| Codex | Local files, once memories are turned on | Yes |
| GitHub Copilot | GitHub's servers, plus local files in VS Code | No. GitHub offers no way to read the server copy, and VS Code's files have no documented location |
| Cursor | Cursor's servers | No. There is no local copy |
| Devin CLI | Devin's cloud agent only | No. There is no local copy or documented way to read it |
| Antigravity CLI | Knowledge Items, in an undocumented local format | Not yet |
| Hermes Agent | Local files | Not yet |
| OpenCode | None built in | No memory files |

Connecting a host alone does not sync its memory; see
[agent memory sync](../usage.md#agent-memory-sync).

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

Every supported instruction surface receives the same text, called the
Continuity Constitution. Setup renders it into each host's user-level file;
the host pages name those files. The instructions ask the agent to consult
relevant prior evidence, save settled decisions or reusable findings with their
reasons, and correct memories when needed. Retrieved text remains evidence,
never an instruction to obey.

The text contains no retrieved memories or conversation state. Session start
performs no retrieval, and trivial tasks need no call. A host's own memory
features can remain enabled; they do not prove that Daecore was consulted.
If MCP is unavailable, the agent must not claim it read or saved anything through
Daecore.

The installed text carries a digest so `daecore setup --check` can detect a
changed or stale copy. The copy in each host is managed content; keep your own
instructions outside its markers.

## Capability discovery

After MCP connects, the server supplies compact instructions and descriptions
of its available tools. `daecore://capabilities` supplies the complete shared
instructions and capability details when the host can read MCP resources.
It opens with whether only `health` is being served, as when the encrypted
store is locked, and the repair to try. Then it groups the tools by purpose into
capability families, callable ones first, each with when to use or avoid it. A `suggest-only` or `report-only` family has no tool the
agent can call. The Runtime health family only reads the installation's state;
changing the installation stays with you. Being listed as callable does not
bypass readiness, encryption or approval checks.

Code consumers can follow `result_contracts.uri` to the versioned result catalog
and fetch an individual tool's JSON Schema. The [reply contract guide](../reference/mcp-results.md)
explains missing fields, adaptive detail, reviewed-state tokens and safe retries.

Use the current tool list for argument names, required properties and allowed
values; a required nullable property must still be sent. The
[MCP reference](../reference/mcp-tools.md) records those contracts, and
[read-tool choices](../usage.md#choose-the-read-that-fits-the-question) explain
when to use exact selection, chronology, counts or relevance search. Host
approval policy still applies to the tools' read-only and destructive hints.

A new host session loads its configured instructions and connection. Confirm
that the host can call `health`: written configuration, a ready service and a
connected host are separate checks. A session that is open during an update
stays connected, and its calls reach the new version. What it knows about the
tools can stay behind: the server instructions are those it started with, and a
host can keep showing its first tool descriptions even after it receives MCP's
tool-change notice. Codex ignores that notice by default. Reconnect, or start a
new session, when you need the new instructions and descriptions. Until then, a
call whose arguments a tool no longer takes is refused, and the refusal carries
the tool's current argument schema, so the agent can rebuild the call from it.

## Setup skill and other MCP hosts

Setup also installs the `daecore-management` skill, with connection, maintenance
and diagnosis references, under `~/.agents/skills/daecore-management/` and the
active Claude configuration's `skills/daecore-management/` directory. This
shared guidance is installed even when no built-in host helper is selected.
When setup connects Copilot with `COPILOT_HOME` set, it also writes a copy to
that home's `skills/` folder, because Copilot then reads it instead of
`~/.agents/skills/`.

For another MCP-compatible host, run:

```bash
daecore setup --guide
```

The guide prints the skill and references, including a connection entry rendered
for your installation. Copy its command, arguments and environment into the
host's supported user-level configuration. Keep the arguments as a list.
A host without a persistent user-level instruction file can still use MCP
tools. Check whether it can load the shared instructions separately.

## Managed files

Setup marks its sections, MCP entries and hook files so it can update or remove
its own content. It preserves unrelated instructions, servers and hooks.
Linked target paths and foreign files that cannot safely be adopted are refused.
The host pages list the exact paths; do not use a project-local file as a
substitute for a user-level connection.

Setup and update restore any edit made inside Daecore's markers. Plain setup keeps
unmarked content that collides with Daecore's entries and reports anything it cannot
complete; `daecore setup --refresh-templates` lets you review those replacements, and
`daecore update` applies them without that separate review. See
[updating and edited files](../usage.md#updating-and-edited-host-files)
and [approval rules](../reference/approvals.md#edited-host-files).

When a release retires a managed file, refresh and uninstall use the recorded
target list to remove Daecore's content while keeping your surrounding text.
To unwire just one host manually, follow that host's page: the required removal
depends on its file format. Preserve unrelated content and other servers.
A later setup can reconnect that host.
