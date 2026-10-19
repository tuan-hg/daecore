---
metadata:
  _daecore_owned: shared.skill.daecore-management@1
---

# Connect an MCP host

Daecore's connection below requires a client that can launch a local stdio
MCP server. Check the client's current documentation for that capability,
its user-level server mapping and instruction surface. A hosted client that
only accepts remote URLs cannot use this entry directly. Do not assume its
file format or use workspace files for global setup.

For a built-in helper, `daecore setup --host NAME` prepares the user-level
configuration; `daecore setup --help` lists available helpers. A host need
not have been detected to be selected. Setup configures it but does not
install the host application. `--host detected` selects every detected
built-in host; use it only when that entire scope is intended.

For a custom client only, first prepare Daecore's shared relay and guidance
if absent: save `daecore setup --emit-plan` output as a UTF-8 plan file, set
every host's `enabled` value to `false`, then run `daecore setup --plan FILE`.
Add `--yes` for an already-approved unattended run. This selects no built-in
host connections; native-memory consent remains separate. Obtain the current
connection entry and Constitution with `daecore setup --guide` after setup
or an update.

Use the following stdio server entry, rendered for this installation. Place
it under the host's documented server mapping; the wrapper varies by host.
Keep the command and argument list separate, without shell interpolation.

```json
{{mcp_entry_json}}
```

If this host supports persistent user-level instructions, add the following
Constitution as a separate section, preserving existing instructions. These
manual entries are maintained by the user or assisting agent: Daecore's
drift checks, template refresh and uninstall do not manage an unknown
client's files. Reconcile them with the current guide after updates. If no
instruction surface exists, report that automatic instruction loading is
unavailable; MCP access can still work.

{{continuity_constitution}}

Start a new host session if required. Verify that the host can initialize
Daecore and call `health`. Configuration written, service ready and host
connected are separate claims; report only the evidence observed.
