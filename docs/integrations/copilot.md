# GitHub Copilot

This guide covers what `daecore setup` changes in GitHub Copilot, which Copilot
surfaces it reaches, how to check the connection and how to remove it.
[Connecting agents](README.md) covers what every agent shares: the instructions,
tool discovery and managed files.

## Connect

```bash
daecore setup --host copilot
```

1. Start a new Copilot CLI session, so it loads the instructions and the
   connection.
2. Ask the agent to call Daecore's `health` tool. It should report `healthy`,
   or name the checks that are unavailable.
3. Run the [first-memory check](../quickstart.md#3-check-the-connection-and-first-memory)
   to confirm that a fresh session recalls a saved note.

In VS Code, check the Agent Host's MCP connection the same way. Tool calls
remain subject to each host's own policy.

## What setup writes

| File | What setup adds |
|---|---|
| `~/.copilot/instructions/daecore-continuity.instructions.md` | The shared instructions, which the CLI loads in every session |
| `~/.copilot/mcp-config.json` | The `mcpServers.daecore` connection, read by the CLI and the VS Code Agent Host |

The CLI loads Daecore's instruction file beside your own
`copilot-instructions.md`; setup only removes a Daecore section an earlier
version placed in yours. Setup writes no project
`.github/copilot-instructions.md` files.

With `COPILOT_HOME` set, the CLI's files are in that folder instead, and setup
adds two more:

- The same connection in `~/.copilot/mcp-config.json`, for the VS Code Agent
  Host. With the default home, these are one file.
- The `daecore-management` skill in `<COPILOT_HOME>/skills/daecore-management/`,
  because the CLI then stops reading the shared `~/.agents/skills/` folder. Setup
  writes it even when the variable names the default home.

## Which Copilot surfaces connect

| Surface | Connection | User-level instruction file |
|---|---|---|
| Copilot CLI | `<COPILOT_HOME>/mcp-config.json` | Loaded in every session |
| VS Code Copilot Agent Host | `~/.copilot/mcp-config.json` | Not documented to load |
| Cloud Copilot coding agent | Not reached by this local setup | Not reached |

Both Copilot CLI and the VS Code Agent Host receive Daecore's
[tool descriptions](../reference/mcp-tools.md) over MCP. Each description
explains when to use the tool.

## Copilot's own memory

Copilot can store repository facts and personal preferences on GitHub. VS Code
also offers local memory, including an experimental option to store repository
facts in the working tree. Daecore does not sync these stores. A connected
Copilot agent can save to Daecore directly. See [Copilot Memory](https://docs.github.com/en/copilot/concepts/prompting-and-context/copilot-memory)
and [memory in VS Code](https://code.visualstudio.com/docs/agents/run/memory).

## Troubleshooting

- **One surface connects and the other does not.** Compare their connection
  paths above, and the environment used to start each host.
- **Something else is wrong.** Run `daecore setup --check` in the environment
  that starts Copilot, then review
  `daecore setup --host copilot --refresh-templates`. For a connection that
  still fails, follow [MCP troubleshooting](../troubleshooting.md#mcp-wiring).

## Remove Daecore from Copilot

1. Delete Daecore's instruction file.
2. Delete any `skills/daecore-management/` folder setup wrote in the Copilot
   home.
3. Remove the `mcpServers.daecore` entry from each MCP file setup manages.

Keep your other servers. To remove Daecore itself, see
[uninstalling](../usage.md#uninstalling).

## Related pages

- [Connecting agents](README.md): what every agent shares, and how setup manages
  its files.
- [Everyday use](../usage.md): saving, searching, documents and updates.
- Copilot CLI documentation:
  [custom instructions](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-custom-instructions),
  [MCP servers](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-mcp-servers)
  and [skills](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-skills).
