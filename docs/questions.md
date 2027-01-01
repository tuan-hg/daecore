# Questions

This page answers common questions about Daecore in a few sentences each and
links to the pages that say more.

**On this page:** [Your agents](#your-agents) · [Your privacy](#your-privacy) · [Your device](#your-device) · [Your data](#your-data)

## Your agents

### Which agents can use it?

Setup connects Claude Code, Codex, Grok Build, GitHub Copilot, OpenCode,
Antigravity, Devin and Hermes for you. Any other app that can start a local MCP
server gets the same tools, but
[you connect it by hand](integrations/README.md#setup-skill-and-other-mcp-apps).
[Your own programs](programs.md) can use it too.

### Can an agent on a website or in the cloud use it?

Not directly. An agent app starts Daecore's connection program on your device,
and the service that setup installs listens only there. An agent that runs on a
provider's servers cannot reach it.

### Do you have to tell an agent to use it?

No. Setup gives each agent [shared instructions](integrations/README.md#shared-instructions),
and the agent decides when to look something up or save it. Describe your task as
usual. If an agent skips a search you expected, ask it to call `recall`; if it has
no such tool, [check the connection](troubleshooting.md#agent-connection).

### Does it record your conversations?

No. An agent saves what should outlast a conversation: a decision with its reason,
a finding, something you corrected, or a lasting fact you mentioned in passing.

### Does it replace an agent's own memory?

No, that can stay on. With your consent, Daecore keeps a synced copy of the notes
that Claude Code and Codex write for themselves, so your other agents can search them
too. This copy is called [agent memory](agent-memory.md). Daecore never changes the
original files.

### How much of the agent's context does it use?

Part of it is fixed, and the rest depends on how often the agent asks:

| Text | Size | When the agent reads it |
|---|---|---|
| Shared instructions | At most 520 words | In every session |
| Instructions from the connection | At most 4,000 bytes | When the app passes them on |
| Tool definitions: descriptions and argument schemas | At most 60,000 characters together | In every session, or only as needed in apps that load tools on demand, such as Claude Code |
| One `recall` reply | At most 40,000 bytes | Each time the agent searches |

Starting a session runs no search, so nothing you saved is loaded until an agent
asks for it.

### How do you see everything your agents saved?

Ask a connected agent to list your saved memories, newest first. It can use
[`browse`](reference/mcp-tools.md#browse), which goes through every match, where a
search returns only the best ones. `daecore memory health` shows how many there
are, how old they are, and which apps and models saved them.

## Your privacy

### What leaves your device?

Search runs on your device. Daecore goes online to install, to update, to
download its models and to check for new releases, and you can
[turn that check off](privacy-and-security.md#local-processing-and-network-access).
What an agent finds goes to that agent, so its own settings and its provider's
policies apply.

### Does Daecore send usage data?

No. It also turns off the usage reports of the two libraries that run and download
its models. It does keep a [query log](privacy-and-security.md#query-logs) on your
device: an encrypted record of what your agents searched for, which you can turn
off.

### Do you need an API key?

You need no API key, because Daecore runs its own search models on your device.
Daecore is open source under the Apache 2.0 license, and its two models have
[their own licenses](../README.md#models). What you pay for your agents is separate,
and the text they read from Daecore counts toward it.

### Is saved memory encrypted?

Yes. Saved memory and the index are encrypted on your disk, and your system's own key
store [holds the key](privacy-and-security.md#stored-data-and-keys). Your project's
files and the memory files of Claude Code and Codex stay as they are.

### Could a password end up in it?

It could. The instructions tell agents never to save passwords or API keys, but
Daecore does not scan memories for them. If one slips in,
[erase that memory](erasure.md) and change the password.

### Can you keep two projects apart?

Documents stay with their project. Memories do not: all your projects share them.
Memory that has to stay apart needs
[a separate installation](limitations.md#workspace-and-memory-scope), and each user
account can have one.

### Can a team share one memory?

No. Daecore works for one person on one device. It is not a hosted service, and
it has no permissions for several people.

## Your device

### What does it run on?

Windows 11 x64, macOS 15 or later on Apple silicon, and Linux x64 with a desktop
keyring. Intel Macs and ARM devices with Linux
[cannot complete setup](limitations.md#tested-systems-and-operating-conditions).

### Do you need a graphics card?

No, but a search can be much slower without a fast one. Setup times both and uses
the graphics card only when it is clearly faster.

### How much room does it take?

That depends on your graphics card. Without CUDA, the two search models take most of
the space. With an NVIDIA card, Daecore can add its own CUDA libraries and needs
more. [What to expect](../README.md#what-to-expect) lists the measured download,
disk and memory sizes.

### Does it run all the time?

No. It starts when an agent app or a command needs it, and stops soon after the
last app disconnects. To keep it running, set
[`keep_running`](configuring.md#installation-wide-tables). To pause Daecore, run
`daecore disable`; your memories stay, and `daecore enable` turns it back on.

While an app stays connected, a device that runs the search models on its processor
unloads them after 30 minutes without use. That frees about 1 GB of RAM. The next
search loads them again and takes a few seconds longer. To change the time, set
[`model_idle_minutes`](configuring.md#installation-wide-tables).

### Why does Task Manager show several Daecore entries?

Each does a separate job. On Windows 11, expand the **Daecore** group to see
the service and the workers it starts and stops as needed:

| Entry | What it does |
|---|---|
| **Daecore** | The service that answers your agents |
| **Daecore CPU Worker**, **Daecore GPU Worker** | Run the search models |
| **Daecore Document Reader** | Reads PDF, Word, PowerPoint and HTML files |
| **Daecore File Check** | Tests whether a folder can be reached. It can have a row of its own |
| **Daecore Runtime Check** | Checks the graphics card and the software that runs the models |
| **Daecore Agent Connection** | Connects one agent app. The app starts it, so it appears outside the group, often under the app |

If the workers appear on separate rows after an update, close and reopen Task
Manager. In a Git workspace you may briefly see `git` too, while Daecore checks a
document's date.

On Linux, `ps -eo pid,comm` can show `daecore-host` and `daecore-relay`; some
systems show Python instead. For the RAM that all of them use together, run
`daecore status`.

## Your data

### What if a memory is wrong?

Tell your agent, and it corrects the memory. You can also
[do it yourself](usage.md#correct-a-memory) with `daecore memory correct`. The old
text stays in the history, with who changed it, when and why, and
`daecore memory revert` undoes the correction.

### What if the document behind a memory changes?

If the memory cites the document, Daecore flags it and shows the old and the new
wording. It rewrites nothing by itself. Your agent
[checks](architecture/memory.md#review-flagged-memories) whether the rule changed
or only its words.

### Is saved memory backed up?

Yes, on this device. Daecore [makes backups](backup.md) by itself and before
each update and import. They are lost if the disk is lost, so also keep an export.

### How do you move to a new device?

`daecore memory export` saves one encrypted file and shows a six-word code. On the
new device, `daecore memory import` [adds the memories](moving.md) from that
file. Keep the code: without it, nobody can open the file. Store the two apart, because
anyone with both can read your memories.

### Can you erase a memory for good?

Yes. `daecore forget` [erases it](erasure.md) with all its older versions, after a
wait of 24 hours in which you can undo the request. A file that you exported
earlier can still hold it.

### What happens when you uninstall?

`daecore uninstall` [removes Daecore](install.md#uninstalling) and keeps an
encrypted copy of your memories, in case you come back. With `--purge`, that copy
goes too.

## Related pages

- [How Daecore works](how-daecore-works.md): the basic ideas on one page.
- [Everyday use](usage.md): how agents recall, remember and correct.
- [Troubleshooting](troubleshooting.md): find a problem by its symptom.
- [Limitations](limitations.md): tested systems and what Daecore does not do.
