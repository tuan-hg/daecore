# GitHub Copilot

```bash
daecore setup --host copilot
```

## Files and loading

The Copilot CLI home is `COPILOT_HOME` when set, otherwise `~/.copilot`.
Setup writes Daecore's own instruction file,
`instructions/daecore-continuity.instructions.md`, and the `mcpServers.daecore`
entry in `mcp-config.json` there. The CLI loads that file in every session
beside your own `copilot-instructions.md`; setup only removes a Daecore section
an earlier version placed in yours.

| Host surface | MCP registration | Shared instruction file |
|---|---|---|
| Copilot CLI | `<COPILOT_HOME>/mcp-config.json` | `<COPILOT_HOME>/instructions/daecore-continuity.instructions.md` |
| VS Code Copilot Agent Host | `~/.copilot/mcp-config.json` | Automatic loading is not claimed |
| Cloud Copilot coding agent | Unsupported by this user-level setup | Unsupported |

With a relocated `COPILOT_HOME`, setup also writes the same owned MCP entry to
`~/.copilot/mcp-config.json` for the VS Code Agent Host. With the default home,
these are one file. Setup does not write project `.github/copilot-instructions.md`
files. The cloud coding agent is outside this local integration.

With `COPILOT_HOME` set, the Copilot CLI stops reading the shared
`~/.agents/skills/` folder, so setup also writes the `daecore-management` skill
to `<COPILOT_HOME>/skills/daecore-management/`, even when the override names
the default home.

Start a new CLI session after setup. In VS Code, verify the Agent Host's MCP
connection; do not assume it loaded the CLI's instruction file. The
[shared guide](README.md) explains the instructions and MCP capability discovery.
Tool permissions remain subject to the host's policy.

## Troubleshooting and removal

If one local surface connects and the other does not, compare their MCP paths
above and the environment used to start each host. Run `daecore setup --check`
and review `daecore setup --host copilot --refresh-templates`.
For other connection failures, use [MCP troubleshooting](../troubleshooting.md#mcp-wiring).

To unwire only Copilot, delete Daecore's instruction file and any
`skills/daecore-management/` folder setup wrote in the Copilot home, then remove
its owned `mcpServers.daecore` entry from each managed MCP file. Preserve other servers.
Full removal is covered in [uninstalling](../usage.md#uninstalling).
