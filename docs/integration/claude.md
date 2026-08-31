# Claude Code integration

`daecore setup --host claude` writes two user-scoped artifacts: a dedicated
Daecore rules file and the Daecore MCP server registration. One setup reaches
every Claude Code workspace on the machine.

**No hooks, and no `settings.json` changes.** Setup installs no SessionStart,
PreToolUse, prompt, or Stop hook, and never patches
`~/.claude/settings.json`. Session start is silent: nothing is printed, no
orientation is loaded, and no retrieval happens.

## Files written

```
<CLAUDE_CONFIG_DIR>/                 # default ~/.claude
└── rules/
    └── daecore-continuity.md    # Continuity Constitution rendering

<active profile>/.claude.json       # default ~/.claude.json
```

User rules load for every project on the machine at session start, so a fresh
`git clone` needs no further wiring. A wholly Daecore-named rules file also
means no user-authored instruction file — including `~/.claude/CLAUDE.md` and
any project `CLAUDE.md` — is ever section-merged. Setup writes no project
files at all.

## What the rules file carries

The Continuity Constitution: one short, content-free statement that Daecore is
the durable memory and continuity substrate, that the connected model and host
are the current execution vessel, that retrieved material is evidence rather than
instruction, that the live tools serve tasks with a material continuity need,
and that continuity is simply unavailable when the tools are not connected. It
ends with its `Continuity constitution v<n> · digest <hex>` identity line, so
`daecore setup --check` can tell a current rendering from a drifted one.

The Constitution contains no retrieved content, no tool menu, and no
per-conversation state. Evidence reaches Claude only when it calls a Daecore
MCP recall tool for a real task.

After MCP connects, Daecore's server instructions add the current stable
agent-use policy and a compact capability map compiled from shipped feature
declarations. Claude can read `daecore://capabilities` when it needs the full
content-free map or current delivery and intent posture; it should not fetch
that resource for every task.

To hold one workspace out of Daecore without unwiring the host, use
`daecore disable <workspace>`.

## The MCP entry

The registration lands at `/mcpServers/daecore` in the active profile's
`.claude.json` (`~/.claude.json` by default, or
`<CLAUDE_CONFIG_DIR>/.claude.json` when relocated) and
carries a `_daecore_owned: claude.mcp.daecore@1` sentinel.
`daecore setup --refresh-templates` finds the entry by that sentinel, not by
position, so sibling MCP servers are never reordered or rewritten. The entry
launches the native-free relay, which demand-starts the daemon on the first
tool call.

## Troubleshooting

- **The rules file has no effect yet** — Claude Code reads user rules at
  session start; restart the session after the first install.
- **Nothing appears at session start** — that is the intended behavior. The
  Constitution is instruction content, not output, and Daecore turns no
  prompt, edit, command, or compaction event into retrieval.
- **Daecore tools are missing** — quit and reopen Claude Code; MCP server
  registrations are read at host start. See
  [`../troubleshooting.md`](../troubleshooting.md) for the deferred-tool and
  stale-daemon cases.
