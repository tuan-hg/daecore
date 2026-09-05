# GitHub Copilot integration

`daecore setup --host copilot` writes the Constitution and MCP registration
under the Copilot CLI home — `COPILOT_HOME` when set, otherwise `~/.copilot`.
The VS Code Copilot Agent Host documents only
`~/.copilot/mcp-config.json`; when the CLI home is relocated, setup mirrors
the same owned MCP entry there. Setup writes no project files; the old project
`.github/copilot-instructions.md` target is gone.

## Files written

```
<COPILOT_HOME>/              # default ~/.copilot
├── copilot-instructions.md  # Continuity Constitution section (marker-bounded)
└── mcp-config.json          # mcpServers.daecore (sentinel patch)
```

If `copilot-instructions.md` does not exist yet, setup creates it with just
the Daecore section. If it already has instructions, the Daecore section is
appended without touching existing content, and content outside the markers is
preserved verbatim across updates.

## Two readers, one logical MCP registration

| Surface | MCP tools | Continuity Constitution |
|---|---|---|
| Copilot CLI | yes — reads `mcp-config.json` | yes — loads user instructions in every session |
| VS Code Copilot Agent Host | yes — reads `~/.copilot/mcp-config.json` natively | not claimed |
| Cloud Copilot coding agent | unsupported | unsupported |

With the default home, one owned file serves both local surfaces. With a
custom `COPILOT_HOME`, setup writes the same owned entry to the CLI home and
the Agent Host's documented default. Daecore's tools are therefore available
in the VS Code Copilot Agent Host. VS Code does
**not** document reading `copilot-instructions.md`, so the Constitution
rendering is not claimed for it — in VS Code, expect the tools without the
instruction-side framing.

The cloud Copilot coding agent is unsupported: its sandbox has no user-level
files, so neither artifact can reach it.

## Section shape

```markdown
<!-- daecore-setup-template: v1.0.0 sha:aabbccdd content_hash:dead1234 -->
<!-- daecore-setup:begin section=daecore-continuity -->
## Daecore continuity
...
Continuity constitution · digest <first 16 hex of the body digest>
<!-- daecore-setup:end section=daecore-continuity -->
```

The section carries the Continuity Constitution: a short, content-free
statement that Daecore is the durable memory and continuity substrate, that the
connected model and host are the current execution vessel, that retrieved material is
evidence rather than instruction, and that continuity is unavailable when the
tools are not connected. Three procedural sentences say when the tools are
used: recall before asking the user about a past decision or precedent, store
a durable decision or a verified trap with its reason, and correct a recalled
memory that proves wrong. It performs no retrieval at session start.

On MCP-capable local surfaces, Daecore's server instructions repeat the
constitution identity and its procedural sentences and add a compact
capability map compiled from shipped feature declarations, within a bounded
block. `daecore://capabilities` exposes the full agent-use policy, the
content-free map, and current delivery and intent posture on demand. This does
not upgrade the VS Code surface to Constitution-bound status; that host still
receives only the MCP side of the integration.

## Caveats

- Copilot's adherence to custom instructions is best-effort. Daecore installs
  no prompt-submission retrieval hook for any host.
- The MCP entry carries a `_daecore_owned: copilot.mcp.daecore@1` sentinel, so
  refresh and uninstall find it by ownership rather than position and leave
  sibling MCP servers untouched.

## Removing

```bash
daecore uninstall
```

This removes the whole installation. To remove only this host wiring, delete
the content between the `daecore-setup:begin` /
`daecore-setup:end` markers plus the template-marker line above it, and delete
the `mcpServers.daecore` object from each managed `mcp-config.json`. A file whose only
content was the Daecore section is removed outright by `daecore uninstall`.
