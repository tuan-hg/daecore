---
metadata:
  _daecore_owned: shared.skill.daecore-management@1
---

# Install Daecore or connect an MCP host

## Install or switch launchers

If the `daecore` command is missing, confirm the release is available, then
use one persistent installer: `uv tool install daecore` or `pipx install daecore`.
The launcher needs Python 3.12 or newer. If the default is older, add
`--python 3.14`. With pipx 1.12 or later, also add `--fetch-python=missing`.
Setup fetches Daecore's own Python without changing the system default.
Ephemeral `uvx` launches are unsupported.

Keep the current package manager unless the user requests a switch. For a
switch, remove the old launcher package with its own manager first. Both
managers can use the same command directory. Keep the Daecore home, run
`daecore setup` through the new launcher, and verify the affected host.
`daecore uninstall` removes host connections and the runtime, so it is
unsuitable for this handover.

## Select hosts and memory sources

Setup applies to this user account. Workspace registration is separate.
Run the wizard in an interactive terminal. For an unattended run, select
the intended hosts with `--host NAME`, `--host detected` or `--plan FILE`,
and pass `--yes` for already-approved changes. `--confirm-detected` imports
every newly detected agent-memory source. Use it only when the user has
authorized that full scope. For one source, use the
[individual connection steps](maintain.md). `--yes` alone grants no new
source consent.

## Connect a client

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
if absent: save this plan as a UTF-8 file, then run `daecore setup --plan FILE`.

```yaml
version: 1
hosts: {}
```

Add `--yes` for an already-approved unattended run. This selects no built-in
host connections; native-memory consent remains separate. Obtain the current
connection entry and Constitution with `daecore setup --guide` after setup
or an update.

Use the following stdio server entry, rendered for this installation. Place
it under the host's documented server mapping; the wrapper varies by host.
Copy the command, argument list and environment values. The environment
identifies the launcher and port for starting Daecore when it is offline.
Pass the arguments as a list without shell interpolation.

```json
{{mcp_entry_json}}
```

If this host supports persistent user-level instructions, add the following
Constitution as a separate section, preserving existing instructions. These
manual entries are maintained by the user or assisting agent: Daecore's
drift checks, template refresh and uninstall do not manage an unknown
client's files. Reconcile them with the current guide after updates.

If the host lacks support for a user-level instruction file, report that
you skipped this step. Daecore supplies tool descriptions over MCP that
explain when to use each tool.

{{continuity_constitution}}

## Connect a program

For a script or an agent that the user writes, setup keeps a connection file
current, even when no host is selected:

```text
{{program_connection}}
```

The program reads `mcpServers.daecore` from this file each time it starts, and
launches that `command` with its `args` and `env`. Do not copy the values into the
code: setup changes them. Do not pass on the program's own environment, because a
service that it starts would keep it. Tell the user that the program can read
every indexed document, and read, save and correct every saved memory. Follow the
[guide for programs](https://github.com/tuan-hg/daecore/blob/main/docs/programs.md)
for a complete Python example, framework time limits and errors.

## Check the connection

Read setup's readiness summary and report any unfinished checks. Start a
new host session if required. Verify that the host can initialize Daecore
and call `health`. If you can only verify the local service, say so.
