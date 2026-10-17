# Quickstart

Daecore gives your AI agents one local memory system through MCP. Its fourteen
MCP tools support memory work; CLI `search` and `remember` provide simple manual
entrypoints alongside installation and workspace management.

## Prerequisites

- Python 3.12 or newer.
- Local disk space for model bundles and your encrypted memories.
- An MCP-compatible AI agent. A workspace and a GPU are optional.

## Install and set up

```bash
pip install daecore
daecore setup
```

Use `pipx install daecore` instead of `pip install daecore` if you prefer an
isolated CLI environment. Both provide the same `daecore` command. There is no
separate `daecore install` command.

If pip reports "Defaulting to user installation", it put Daecore in Python's
per-user folder, which setup refuses because it cannot build the managed runtime
from there. Uninstall that copy and use `pipx install daecore` or a virtual
environment instead.

Setup prepares a managed runtime from the same installed release, downloads and
verifies the release's model bundles, connects your selected agents and checks
readiness. No first-use update is required. Download and verification time depend
on your connection and device.

The full-screen wizard shows your system and automatic execution profile, agent
connections, detected memory sources and the exact changes for approval. Use the
arrow keys and Space to select, Enter to continue, Esc to go back, and Ctrl-C to
cancel. Pipes and unattended runs use plain progress output.

Setup applies to your user account, wherever it runs. It never registers the
launch folder. Existing memories, source consent and workspaces remain; setup
repairs existing workspace indexes when necessary and reuses valid work. An
unavailable source is reported without replacing its last usable index.

A detected agent can be selected automatically; an undetected agent can also be
selected to prepare its configuration. Daecore does not install that agent.
Open a new session in your configured agent after setup. File configuration is
not proof that an agent has loaded it: confirm its MCP connection and `health`.

For any other MCP-compatible host, use the rendered user-level connection guide:

```bash
daecore setup --guide
```

Newly detected memory sources are preselected in the interactive wizard, including
supported account-wide and project-specific sources. Review the exact paths:
selected memory becomes available to connected agents through Daecore. Original
files stay in place. Previous disconnections are respected.

### Unattended setup

```bash
daecore setup --host detected --yes
```

You may instead repeat exact `--host NAME` choices or supply `--plan FILE`.
`--yes` approves the resolved plan; it does not choose hosts or new memory sources.
Add `--confirm-detected` only when importing every newly detected memory source
has been explicitly approved. See [approval rules](reference/approvals.md).

### Hardware and completion

Daecore selects CUDA for supported NVIDIA hardware on Windows/Linux x64, Vulkan
for supported AMD/Intel hardware there, and CPU otherwise. Required models and
providers are verified before readiness is reported. CPU retrieval works without
a GPU; reranking is disabled on the CPU profile. Models are fixed by the release
and qualified on English material; other languages have not been qualified.

Success means live daemon, MCP and full diagnostic verification completed.
A partial result exits `4` and states what remains; a required failure exits `1`.
Cancelled work exits `130`. Completed work is retained for a later `daecore setup`.
Accelerator troubleshooting belongs in [diagnosis](troubleshooting.md), not the
first-use choices. Keep Daecore's home on local, non-synced storage.

## Add your first workspace

```bash
daecore add <path>
```

Or enter that folder and run `daecore add`. Review the file-intake plan before
approval. `--dry-run` previews it. Agents can already save and recall memories
without adding files.

Workspace policy lives in `~/.daecore/daecore.toml`. Repository-local
`daecore.toml` and `.daecoreignore` are inert; setup and intake do not change them.
See [configuration](configuring.md) for source policy.

```bash
daecore search "how should releases be verified?"
daecore sources
daecore status
```

Automatic sync keeps approved sources current. `daecore sync` catches them up
immediately. `sources --path PATH` explains one file's stored decision; use
`-w WORKSPACE` outside that workspace, and `--all` with `-w` for a detailed list.

## Later use

Run `daecore update` when you want a newer release. Repeating `pip install daecore`
usually leaves an already installed version alone; setup verifies and repairs the
active release without silently upgrading it. Package-manager upgrades alone do
not prove which managed runtime your agents use.

`daecore doctor` runs full checks and reports the next action for a problem.
`daecore status --watch` observes ongoing work; Ctrl-C stops only the view.
Installed agent guidance includes focused connection, maintenance and diagnosis
references. See the [CLI reference](reference/cli.md), [setup details](setup.md)
and [troubleshooting](troubleshooting.md) for the complete contracts.
