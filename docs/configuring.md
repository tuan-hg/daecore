# Configuring Daecore

Daecore has one operator-owned configuration file per installation:

```text
~/.daecore/daecore.toml
```

`DAECORE_HOME` relocates the whole installation, including this file. There is
no `--config` flag and no `DAECORE_CONFIG` selector. Repository-local
`daecore.toml` and `.daecoreignore` files are not live configuration. A first
`absorb` or install refuses either leftover so it cannot silently change the
installation. Remove or archive it, then configure the registered workspace
only in the installation authority above.

`~/.daecore/config.toml` is different: it is the machine-written workspace
registry. Do not put operator settings in it.

## Document shape

The authority carries `schema_version = 2` as an internal format check. It is
not a user-selectable configuration generation: the product has one
`daecore.toml`, one shipped `global-config.toml` template, and no parallel
"v2" configuration surface. Installation-wide settings live at the top
level. Every registered workspace, including a disabled one, has exactly one
stanza keyed by its stable workspace ID.

`daecore absorb <path>` creates the registry entry and authority stanza
together, minting that root its own workspace ID. The ID is internal: it is
never derived from the repository and never recomputed, so ordinary commands
take the workspace's name instead — and `NAME@SUFFIX` when two workspaces
share a name (any command refusing an ambiguous name prints the qualified
forms to copy). The registry itself lives in `~/.daecore/config.toml`,
written by `daecore absorb`; each workspace's stanza in the authority file
below is keyed by the same ID.

```toml
schema_version = 2

[ignore]
patterns = ["node_modules/", "dist/", "tests/"]

[workspace."ws-example"]

[workspace."ws-example".discovery]
cascade = true

[workspace."ws-example".ignore]
patterns = ["docs/archive/", "!docs/archive/INDEX.md"]

[[workspace."ws-example".sources]]
name = "operator_notes"
path = "docs/notes"
recursive = true
glob = "*.md"
exclude_globs = ["docs/notes/private/*"]
```

The shipped starting file is
`src/daecore/templates/global-config.toml`. It carries the default ignore
list and a commented workspace example. Those shipped ignore rules remain the
minimum noise floor even when a hand-authored file omits `[ignore]` or leaves
its pattern list empty. Later authored rules may still deliberately re-allow a
default with `!`. Runtime tuning defaults are omitted so upgrades can improve
them without rewriting operator intent.

The schema is closed and strictly typed. Unknown tables, misspelled keys,
quoted numbers, wrong scalar types, unknown workspace IDs, missing stanzas,
and duplicate source names fail validation instead of being ignored.

## Workspace sources and discovery

A workspace stanza accepts only `sources`, `ignore`, and `discovery`.
Installation-wide model, index, daemon, retrieval, and setup settings are not
valid inside a workspace stanza.

When a stanza has no `[[sources]]`, convention discovery chooses knowledge
documents through the admission cascade. When it has declared sources:

- declared sources are authoritative and bypass discovery ignore patterns;
- intrinsic safety boundaries still apply, including workspace containment,
  symlink escape protection, VCS metadata, and Daecore state;
- `exclude_globs` is the explicit way to carve files out of a declared source;
- `discovery.cascade = true` (the default) also scans the undeclared remainder
  of the workspace through admission and ignore policy;
- `discovery.cascade = false` indexes declared sources only.

Supported source fields are:

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Required stable provenance name matching `^[a-z][a-z0-9_]{0,31}$`. |
| `path` | string | One file or directory relative to the workspace root. Use this or `path_glob`. |
| `path_glob` | string | POSIX-style glob relative to the workspace root. Use this or `path`. |
| `glob` | string | File pattern within a directory source. |
| `recursive` | boolean | Walk nested directories; default `false`. |
| `exclude_globs` | list of strings | Per-source exclusions. |
| `reconstitute` | boolean | Recombine related dated-incident sections at retrieval time. |
| `parser_options` | table | Shape-specific parser options, such as `labels`. |
| `purpose` | string | Human-readable source intent. |
| `examples` | list of strings | Representative questions or uses. |
| `embedding_eligible` | boolean | Whether the source participates in dense embedding. |
| `sealed` | boolean | Mark the whole source as sealed evidence. |
| `sealed_globs` | list of strings | Mark matching paths within the source as sealed. |

The parser is always selected automatically; a `parser` field is rejected.
Source paths must remain inside the registered workspace root. There is no
containment override. Overlapping declared sources are discouraged because
incremental updates use first-match ownership; `daecore doctor` reports
overlaps.

## Ignore policy

Ignore patterns use a documented gitignore subset and are evaluated in order,
last match wins:

1. the shipped noise-floor patterns;
2. top-level `[ignore].patterns`;
3. the workspace stanza's `ignore.patterns`.

A later `!` pattern can re-allow a path. Patterns govern convention discovery
and the cascade remainder, not declared sources. Use `exclude_globs` for a
declared source.

Ignore matching is case-sensitive on every platform. Paths are workspace-
relative and slash-normalized; `/` anchors a rule at the workspace root, a
trailing `/` means a directory tree, `*`, `?`, and bracket classes stay within
one path segment, and `**` may cross segments.

Declared-source `glob` and `path_glob` use a separate, anchored POSIX-path
matcher. They are workspace-relative, `*` stays within one segment, and `**`
crosses segments. `exclude_globs` retains its established whole-path matching:
`*` may cross `/`, so `archive/*` excludes both direct and nested content.
These source matchers follow filesystem case behavior: case-insensitive on
Windows and case-sensitive elsewhere.

## Installation-wide tables

The authority accepts these top-level tables:

| Table | Supported keys | Application owner |
|---|---|---|
| `[index]` | `path` | `daecore refresh` |
| `[fusion]` | `mode`, `alpha`, `rrf_k` | daemon restart |
| `[live_reindex]` | `quiet_window_ms`, `max_wait_ms` | daemon restart |
| `[daemon]` | `keep_running` | daemon restart |
| `[posture]` | `trusted_principals` | daemon restart |
| `[mcp]` | `rate_limit_per_min`, `tool_timeout_sec` | daemon restart |
| `[recall.cross_workspace]` | `default` (`active`, `all`, or `global`) | daemon restart |
| `[memory]` | `near_dup_dedup`, `near_dup_threshold` | daemon restart |
| `[maintenance]` | `artifact_prune_enabled` | daemon restart |
| `[setup.daemon]` | `port`, `bind_host` | `daecore setup` |
| `[setup.codex]` | `approval_mode` (`approve` or `auto`) | `daecore setup` |

`[posture] trusted_principals` lists the principals you have deliberately
granted access to the Daecore home, its relay directory, or its pidfile: a
Windows SID or an account name such as `CodexSandboxUsers`, with or without
the local machine's `MACHINE\` prefix, matched case-insensitively. A principal
of any other authority (a domain, `BUILTIN`, `NT AUTHORITY`) is named in full
or by SID, so a same-named account elsewhere never inherits the grant. Health
and Doctor report a listed principal as trusted, naming the grant, instead of
raising `home_posture_exposed`; any other trustee is still exposure. The list
has no effect on POSIX, where posture is mode bits and ownership.

You do not need to list a managed host's own sandbox account. When Codex is
one of the hosts `daecore setup` manages, the read grant its Windows
`CodexSandboxUsers` group holds on the home is reported as the Codex sandbox
by name, and `daecore setup` says so whenever Codex is among its selected
hosts on Windows. Only the local machine's group is recognised; the grant is
a Codex sandbox mechanism, and removing it is undone by Codex. The daemon
learns which hosts it manages at start and again when a host file changes,
so a setup change is recognised on a later health read without a restart.

`[embedder]`, `[reranker]`, `[induce]`,
`live_reindex.enabled`, `update.auto`, `update.auto_reconcile`,
`maintenance.decay_enabled`, and
`maintenance.synthesis_enabled` are retired and rejected. Package-data
migrations are always explicit: the daemon and the affected commands report
an owed `daecore refresh --all` or `daecore memory reclassify`, and
the operator runs it. The former
`maintenance.interval_sec` setting is also rejected because no configurable
periodic memory task remains. `daemon.idle_timeout_sec` is retired and
rejected: the daemon is demand-lived and stops a fixed 30 seconds after its
final attachment; `daemon.keep_running = true` is the one residency choice.
The three model roles are fixed by each Daecore release; model/provider
artifacts cannot be substituted through configuration or environment
variables, even by repeating the release model ID. The one operator choice is the execution
profile (`daecore install --accelerator` / `daecore update --accelerator
auto|cpu|dml|cuda`), which selects among release-registered profiles only.
Automatic synchronization is controlled
installation-wide with `daecore sync --auto` or `daecore sync --off`.
Owned-memory lifecycle is derived from creation, acknowledged delivery, and
exact reaffirmation against a dormancy deadline, so there is no decay sweep
to arm or disarm. Qualifying evidence reactivates a dormant memory by moving
its derived deadline; reactivation is part of the same lifecycle derivation,
not a separate control. An annotation is additive context only and never
moves that deadline.

Generated/imported memory remains installation-global regardless of
`[recall.cross_workspace]`; that setting scopes only canonical corpus recall.

See [environment variables](env-vars.md) for the remaining process and
operational controls. Retired model, index, and config-path overrides are not
registered; `daecore doctor` reports them as ignored unknown variables.

## What happens after a save

While the daemon is running, it polls the authority once per second and waits
for two matching observations before applying a save. Normal editor saves are
therefore classified in about one to two seconds. Atomic rename saves work;
torn in-place writes do not apply.

| Change | Response |
|---|---|
| Comment, formatting, or explicit-default-only change | No rebuild; recovery copy and audit receipt update. |
| One workspace's sources, ignore, or discovery policy | Automatic cache-aware rebuild of that workspace. |
| Global ignore or several workspace policies | One cache-aware all-workspace generation build. |
| Index path | Staged until plain `daecore refresh`. Refresh automatically selects the required all-workspace cold build. |
| Process-stable table | Staged until `daecore restart` when the daemon is running. |
| `[setup.*]` | Staged until `daecore setup`. |

Automatic builds reuse compatible chunks, facets, and embeddings and publish
through one atomic generation pointer flip. Recall continues serving the last
published generation until the new one verifies. A second save during a build
coalesces into the final pending state.

An automatic configuration rebuild makes at most three attempts. If none
publishes, Daecore records a durable installation-wide pause and continues
serving the last good generation. `daecore sync status` and `daecore doctor`
show the failure. Run `daecore sync` to retry the cache-aware build after fixing
the cause; use `daecore refresh` when an explicit repair is needed.

An edit made while the daemon is stopped is compared with the served
generation at the next start and queues the same cache-aware catch-up; it does
not require another save. If an enabled workspace root is unavailable, its
work remains pending. The one-second lifecycle poll detects the root when it
returns, rebuilds it through the same generation path, and then starts corpus
watching for subsequent file edits.

If automatic sync is off, a valid save is still validated and backed up, but
corpus work remains pending for `daecore sync`. `daecore sync status` and
`daecore doctor` show pending refresh, sync, restart, and setup actions.

An invalid authority never overwrites the file and never replaces the served
generation. It pauses automatic corpus work only. Generated-memory processing
and consented native-memory mirroring continue; Daecore's mirror lifecycle
never mutates or deletes the live host files. Fixing and saving the file clears
the pause automatically, and corpus edits observed during the pause remain
queued for the repaired policy. A deleted authority is restored byte-for-byte
from `daecore.toml.last-valid` when possible; if both copies are missing,
corpus synchronization fails closed.

Use plain `daecore refresh` for a requested hard configuration swap. The
command chooses the minimum correct rebuild and internally goes all-workspace
and cold when geometry changed. `daecore refresh --all --cold` remains the
explicit clean-room repair path for intentionally discarding reusable work.
