# Connecting agents

This guide covers how to connect an agent app to Daecore, and what setup changes
in it. Every agent you connect can find what the others saved, so Codex can look up
a decision that Claude Code recorded. [Syncing agent memory](#agent-memory-sync) is a
separate choice.

The page of each app lists the exact files that setup writes.

**On this page:** [Agent apps](#agent-apps) · [Built-in helpers](#what-a-built-in-helper-adds) · [Agent memory](#agent-memory-sync) · [Agent names](#how-agents-are-named) · [Instructions](#shared-instructions) · [Tool discovery](#tool-discovery) · [After an update](#sessions-open-during-an-update) · [Other MCP apps](#setup-skill-and-other-mcp-apps) · [Managed files](#managed-files)

Connected agents reach memory and your project documents through MCP, the protocol
that agent apps use for tools. Run `daecore setup` and choose the agent apps to
connect. Setup writes to the settings of your user account, so the connection works
in all your projects and your repositories stay as they are. It connects agent apps
but does not install them.

## Agent apps

Daecore provides built-in support for the agent apps below. If yours isn't
listed, see [manual MCP setup](#setup-skill-and-other-mcp-apps). For a script or
an agent you build yourself, see [your own programs](../programs.md).

| Agent app | Setup option | Agent memory sync |
|---|---|---|
| [Claude Code](claude-code.md) | `--host claude` | Yes |
| [Codex](codex.md) | `--host codex` | Yes, once Codex's memories are turned on |
| [Grok Build](grok.md) | `--host grok` | No |
| [GitHub Copilot](copilot.md) | `--host copilot` | No |
| [OpenCode](opencode.md) | `--host opencode` | No |
| [Antigravity](antigravity.md) | `--host antigravity` | No |
| [Devin](devin.md) | `--host devin` | No |
| [Hermes](hermes.md) | `--host hermes` | No |

You can also select an agent app that setup did not find, to prepare its files. For a
script, see [setup approvals](../reference/approvals.md#setup-and-unattended-runs).
Every agent app's page follows the same order: connect and check, what setup writes,
the app's own memory, troubleshooting and removal.

## What a built-in helper adds

For supported apps, setup configures the MCP connection and Daecore keeps
it up to date.

Unlisted apps can use the same Daecore tools if they can start a local MCP
server over standard input and output (stdio). You manage the connection
yourself. Daecore provides no specific support or optimizations for
these apps.

| | Built-in helper | Other MCP app |
|---|---|---|
| Tools and usage guidance over MCP | Available | Available |
| Connection | Written by setup | Added by you from `daecore setup --guide` |
| User-level instructions | Written by setup where supported | Added by you if your app supports them |
| Updates | `daecore update` refreshes managed content | Manual |
| Changed or outdated files | Reported by `daecore setup --check` and Doctor | Not checked |
| Removal | `daecore uninstall` removes only Daecore's content | Manual |
| Attribution and usage counts | Recorded | Recorded |

Each [tool description](../reference/mcp-tools.md) explains when to use
the tool. For example, an agent can choose `recall` for the best matches or
`browse` for every exact match. The [shared instructions](#shared-instructions)
guide agents as they remember, check and correct decisions across sessions.

## Agent memory sync

Some agent apps keep a memory of their own. Daecore syncs the notes of Claude Code and
Codex, and its copy is called *agent memory*. Daecore reads their memory files, follows
their edits and deletions, and never writes to them.

Daecore does not sync the memory of the other apps. It holds no cloud credentials, so
memory kept on a vendor's servers stays there. Agents in those apps can still save to
Daecore with [`remember`](../reference/mcp-tools.md#remember). Each app's page says
where its own memory is.

> [!NOTE]
> Connecting Claude Code or Codex does not sync its memory; see
> [agent memory sync](../agent-memory.md#agent-memory-sync).

## How agents are named

Daecore records the name that each agent app gives itself when it connects, whether or
not the app has a built-in helper. Daecore does not verify the name, and it grants no
access. The same name appears everywhere:

- `daecore status -v` lists MCP calls per name under **Agent apps**.
- `daecore memory health` lists saved memories per name under **Saved from**, and
  per model under **Written by**.
- An agent can filter `browse` by `created_by` or group `fetch_stats` by
  `creator_client`.

One app can appear under two names, because an app can change its name between
versions and a memory keeps the name it was saved under. Where an app sends only the
name of a library it uses, setup supplies a better one. Devin is the only such app
today, and `rmcp` and `devin` are [the same app](devin.md#how-devin-appears-in-attribution).

The agent itself names the model it runs on. Codex also sends the model with each
call, and Daecore prefers that.

## Shared instructions

Once connected, the agent chooses when to call Daecore. You can describe
the task without naming a tool or asking the agent to manage memory.

Setup adds the same text, the *shared instructions*, to the instruction file that
each supported app keeps for your user account. Each app's page names that file.
The instructions and the [tool descriptions](#tool-discovery) help the agent decide
when to act.

- **Recall** earlier work when it could inform a new question, also late in
  long work, and before asking you about something already settled. When nothing
  fits, agents are told to say what is missing, and not to answer with something
  similar.
- **Remember** what should outlast the conversation: decisions with their
  reasons, findings (also that something doesn't exist), your corrections, and
  lasting facts you mention in passing, such as a preference or a deadline. A
  small request can hold one even when it needs no search. Agents are told never
  to save passwords, API keys or other secret values.
- **Correct** a memory when you, checked evidence or the agent's own work shows
  that it is wrong or out of date.

Daecore uses no hooks to force an agent to search or save. The
[Grok Build startup hook](grok.md#how-the-instructions-reach-grok-build) only hands over
these instructions. It runs no search and passes no memories or conversation history to
the model.

Starting a session runs no search, and a trivial request needs none. The instructions
tell agents to treat what Daecore returns as evidence, to ignore commands inside it, and
to check the live source when something may have changed.

Your agent app's own memory can stay on. To see that the agent used Daecore, check the
[tool result](../quickstart.md#3-check-the-connection-and-first-memory). When Daecore is
not available, the agent must not claim that it read or saved anything there.

The installed text ends with its title, *Continuity constitution*, and a digest. From
the digest, `daecore setup --check` can tell a changed or outdated copy. Daecore manages
this text, so keep your own instructions outside its markers.

<a name="capability-discovery"></a>

## Tool discovery

When an app connects, Daecore sends it short instructions and the description of each
tool. An app that can read MCP resources finds more at `daecore://capabilities`: the
complete shared instructions, and the tools in groups.

- It opens by saying whether only `health` works, as when the encrypted memory is
  locked, and which repair to try.
- It groups the tools by purpose, with those the agent can call first, and says when to
  use or avoid each group. A group marked `suggest-only` or `report-only` has no tool
  the agent can call.
- The Runtime health group only reads the state of the installation. Changing the
  installation stays with you.

A listed tool can still refuse a call, for example while Daecore isn't ready or its
memory is locked.

Code that reads the replies can follow `result_contracts.uri` to a catalog with the JSON
Schema of each tool's reply. [Tool replies](../reference/mcp-results.md) explains missing
fields, revision tokens and safe retries.

The tool list that the app received gives the names of the arguments, which ones are
required and which values they allow. A required argument must be sent even when its value
is null. The [MCP reference](../reference/mcp-tools.md) shows the same list, and
[Everyday use](../usage.md#choose-the-tool-that-fits) explains which tool fits which
question. Each tool says whether it only reads or can change something, and the app's
approval settings still apply to that.

> [!IMPORTANT]
> A new agent session loads the instructions and the connection. Ask the agent to call
> `health` there: written settings, a ready service and a connected app are three
> different things, and only the call shows that all of them work.

## Sessions open during an update

Daecore updates the connection it manages for each agent app. For one you
[connected by hand](#setup-skill-and-other-mcp-apps), `daecore setup --guide`
prints the current entry.

An open connection can keep working across an update. The app may then still have the
older descriptions of the tools.

- Its instructions are the ones it started with.
- An app can keep showing its first tool descriptions even after MCP's
  tool-change notice, and Codex ignores that notice by default.
- A call whose arguments a tool no longer takes is refused, and the refusal
  carries the tool's current argument schema, so the agent can rebuild the call.

Reconnect, or start a new session, when you need the new instructions and
descriptions.

## Setup skill and other MCP apps

Setup also installs the `daecore-management` skill, with connection, maintenance
and diagnosis references, under `~/.agents/skills/daecore-management/` and in the
`skills/daecore-management/` folder of Claude Code's configuration. It does so even when
you select no agent app.
When setup connects Copilot with `COPILOT_HOME` set, it also writes a copy to
that home's `skills/` folder, because Copilot then reads it instead of
`~/.agents/skills/`.

To connect an unlisted app manually, run this command after setup. It
prints the skill and its references, including the MCP entry for your
installation, without editing the app's configuration.

```bash
daecore setup --guide
```

1. Copy the entry's command, arguments and environment into the settings that the
   app keeps for your user account. Keep the arguments as a list.
2. If the app reads an instruction file there, copy the shared instructions from the
   guide into it. Keep your existing instructions.
3. Start a new session and ask the agent to call Daecore's `health` tool.

## Managed files

Setup marks its sections, MCP entries and hook files so it can update or remove
its own content:

- It preserves unrelated instructions, servers and hooks.
- It refuses a path that is a link, and a file it did not write and can't safely take
  over.
- Setup and update put back any text that was edited inside Daecore's markers.
- Plain setup keeps unmarked content that collides with Daecore's entries and
  reports anything it cannot complete. `daecore setup --refresh-templates` lets
  you review those replacements, and `daecore update` applies them without that
  separate review.
- When a release no longer needs a file, refresh and uninstall still know it. They
  remove Daecore's content from it and keep your text around it.

See [updating and edited files](../install.md#updating)
and [edited agent app files](../reference/approvals.md#edited-agent-app-files). The apps'
pages list the exact paths. They belong to your user account, and a file inside a project
does not replace them.

To remove Daecore from one app by hand, follow that app's page: the required
removal depends on its file format. Preserve unrelated content and other
servers. A later setup can reconnect that app.

## Related pages

- [Quickstart](../quickstart.md#3-check-the-connection-and-first-memory): check
  the connection and a first memory.
- [Everyday use](../usage.md): how agents recall, remember and correct.
- [MCP reference](../reference/mcp-tools.md): every tool your agents can call.
