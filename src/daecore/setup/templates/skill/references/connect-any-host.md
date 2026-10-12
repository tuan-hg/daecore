---
metadata:
  _daecore_owned: shared.skill.daecore-management@1
---

# Connect an MCP host

Daecore works through MCP; automatic setup helpers are conveniences for
specific hosts, not a limit on compatible agents. Check this host's current
documentation for its user-level MCP configuration and instruction surface.
Do not assume its file format or use workspace files for global setup.

For a built-in helper, `daecore setup --host NAME` prepares the user-level
configuration; `daecore setup --help` lists available helpers. A host need
not have been detected to be selected. Setup configures it but does not
install the host application.

Use the following stdio server entry, rendered for this installation. Place
it under the host's documented server mapping; the wrapper varies by host.
Keep the command and argument list separate, without shell interpolation.

```json
{{mcp_entry_json}}
```

Run `daecore setup --host detected` once if the shared relay and setup
guidance have not been installed. Review its plan before approval; it may
also offer connections for detected hosts.

If this host supports persistent user-level instructions, add the following
Constitution as one managed block. Preserve existing instructions. If no
such surface exists, say that automatic instruction loading is unavailable;
MCP access can still work.

{{continuity_constitution}}

Start a new host session if required. Verify that the host can initialize
Daecore and call `health`. Configuration written, service ready and host
connected are separate claims; report only the evidence observed.
