# Configuring Daecore

Daecore has one operator-owned configuration file per installation:

```text
~/.daecore/daecore.toml
```

`DAECORE_HOME` relocates the whole installation, including this file. There is
no `--config` flag and no `DAECORE_CONFIG` selector. Repository-local
`daecore.toml` and `.daecoreignore` files are inert: installation and `add`
neither import their settings nor require their removal. Configure each
registered workspace only in the installation authority above.

`~/.daecore/workspaces.toml` is different: it is the machine-written workspace
registry. Do not put operator settings in it.

A leftover `<home>/config.toml` is refused, even when `workspaces.toml` also
exists. With the daemon stopped, rename the old registry to `workspaces.toml`;
if both files exist, preserve them and resolve the duplicate first. No automatic
migration or index rebuild accompanies the rename.

## Document shape

The authority carries `schema_version = 2` as an internal format check. It is
not a user-selectable configuration generation: the product has one
`daecore.toml`, one shipped `global-config.toml` template, and no parallel
"v2" configuration surface. Installation-wide settings live at the top
level. Every registered workspace, including a disabled one, has exactly one
stanza keyed by its stable workspace ID.

`daecore add <path>` creates the registry entry and authority stanza
together, minting that root its own workspace ID. The ID is internal: it is
never derived from the repository and never recomputed, so ordinary commands
take the workspace's name instead — and `NAME@SUFFIX` when two workspaces
share a name (any command refusing an ambiguous name prints the qualified
forms to copy). The registry itself lives in `~/.daecore/workspaces.toml`,
written by `daecore add`; each workspace's stanza in the authority file
below is keyed by the same ID.

```toml
schema_version = 2

[ignore]
patterns = ["node_modules/", "dist/", "tests/"]

[workspace."ws-example"]

[workspace."ws-example".discovery]
cascade = true

[workspace."ws-example".ignore]
patterns = ["docs/private/", "!tests/knowledge-fixtures/"]

[workspace."ws-example".archive]
sealed_globs = ["docs/history/**"]
live_globs = ["docs/archive/README.md"]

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

Values are strictly typed. Quoted numbers, wrong scalar types, unknown
workspace IDs, missing stanzas, and duplicate source names fail validation. A
key this release does not use, such as one from an older release, is ignored;
`daecore status` and `daecore doctor` list it by its full path so you can
correct or remove it. A near-miss of a real key in the same table, such as
`keep_runing` for `keep_running`, fails validation and names the key it
resembles, because ignoring a misspelt setting could silently reverse your
choice. Exact names retired by earlier releases remain reported and ignored,
even when they resemble a current key.

Save as UTF-8 without BOM and keep `schema_version` as the integer `2`.
Edit the stanza that `daecore add` created instead of copying the example
ID into a live file. TOML keys stay inside the most recent table header;
place installation settings in their named top-level tables, not inside a
workspace or source table. Each table must be declared only once.

On Windows, use forward slashes (`"C:/notes"`) or literal strings
(`'C:\notes'`); backslashes inside double quotes introduce TOML escapes.
Ignoring a path prevents discovery. Use archive rules to retain a document
as history, and a `live_globs` exception to keep an admitted document in
ordinary search. Existing authored files are not rewritten when the shipped
template improves; new settings remain optional.

## Workspace sources and discovery

A workspace stanza holds only `sources`, `ignore`, `discovery`, and `archive`.
An installation-wide setting placed inside a workspace stanza is ignored and
listed like any other unknown key.

When a stanza has no `[[sources]]`, convention discovery chooses knowledge
documents through the admission cascade. When it has declared sources:

- declared sources are authoritative and bypass discovery ignore patterns;
- intrinsic safety boundaries still apply, including workspace containment,
  symlink escape protection, VCS metadata, and Daecore state;
- `exclude_globs` is the explicit way to carve files out of a declared source;
- `discovery.cascade = true` (the default) also scans the undeclared remainder
  of the workspace through admission and ignore policy;
- `discovery.cascade = false` indexes declared sources only.

Automatic discovery considers Markdown and plain-text document formats. JSON,
JSONL, NDJSON and CSV require an explicit source declaration, even inside a
documentation directory. For example:

```toml
[[workspace."ws-example".sources]]
name = "decisions"
path = "records/decisions.jsonl"
```

After upgrading from a version that discovered JSONL automatically, the next
sync removes undeclared JSONL from the index. Files remain on disk; declare a
source to keep those records searchable.
If this would empty the entire index, the existing empty-rebuild safeguard
requires an explicit override before publication.

Supported source fields are:

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Required stable provenance name matching `^[a-z][a-z0-9_]{0,31}$`. |
| `path` | string | One file or directory relative to the workspace root. Use this or `path_glob`. |
| `path_glob` | string | POSIX-style glob relative to the workspace root. Use this or `path`. |
| `glob` | string | File pattern within a directory source. |
| `recursive` | boolean | Walk nested directories; default `false`. |
| `exclude_globs` | list of strings | Per-source exclusions. |
| `parser_options` | table | Shape-specific parser options: `labels`, `chunking`, `lead_field`, `title_field`, `date_field`, `date_from_filename`, `doc_title_from_first_h1`, `title_from_filename` and `csv_rows_per_chunk`. |
| `sealed` | boolean | Mark the whole source as sealed evidence. |
| `sealed_globs` | list of strings | Mark matching paths within the source as sealed. |

The parser is always selected automatically, so a source has no `parser`
setting. Source paths must remain inside the registered workspace root. There is no
containment override. Overlapping declared sources are discouraged because
incremental updates use first-match ownership; `daecore doctor` reports
overlaps.

### Archived documents

Archiving keeps admitted documents indexed but leaves them out of ordinary
recall. Exact folder components named `archive` or `archived`, ignoring case,
mark their files as sealed. Names such as `archives`, `old`, `legacy`, or
`history` do not. A sealed source or its `sealed_globs` also marks its files.

Agents reach archived passages only by asking: `browse`, `fetch_stats` and
`timeline` take `archived: true`, `explore_link` with `history: true` follows
links into archived files, and `inspect` reads an archived passage by its id.
Each such item is marked `archived: true`. `recall`, `recent_context` and new
citations never use archived passages; `health` counts them per workspace.

Workspace archive policy applies to declared and automatically discovered
sources alike:

```toml
[workspace."ws-example".archive]
sealed_globs = ["docs/history/**"]
live_globs = ["docs/archive/README.md"]
```

`live_globs` wins over every sealing rule, including a source marked `sealed`.
It does not admit an ignored, excluded, or unsupported file. Patterns match
the full workspace-relative path, are case-sensitive, and use `*`, `?`, and
character classes; `*` can cross directory separators. Negation, absolute
paths, and parent traversal are rejected. Each list permits at most 128
patterns, each at most 1,024 characters. Omitted lists are empty.

The parser also recognizes an explicit `status` in leading YAML/TOML front
matter or an opening metadata header. Supported historical values are
`archived`, `sealed`, `superseded`, `retired`, `withdrawn`, and `deprecated`.
For Markdown, an optional H1 can precede plain or blockquoted metadata, and
emphasis is accepted: `> **Status:** Archived`. An explicit status saying
`Promoted; sealed as history` also qualifies; `Promoted` alone does not.
An opening metadata block accepts `status`, `title`, `date`, `created`,
`updated`, `owner`, `author`, `authors`, and `version`. Other fields such as
`Example:` or `History:` end that block, so their contents cannot seal the document.

Only the opening 80 lines and 8,192 characters are considered. Body sections,
examples, code blocks, HTML, titles alone, ambiguous or malformed declarations,
and incomplete metadata do not seal a file. A file's text cannot override an
archive path or explicit configuration. JSON, JSON Lines, CSV and log contents
are records, not publication declarations; their path and configuration rules
still apply. Sealing neither creates historical copies nor prevents file edits.

Policy edits use the existing workspace rebuild flow. File edits recalculate
the state during indexing; removing the sealing conditions restores ordinary
search eligibility. Previously published results remain in force until the
replacement index is ready.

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

The installation-wide settings normally changed by users are listed below.

<!-- Generated from the settings catalogue by scripts/gen_settings_doc.py. -->
Unset settings use their defaults. An invalid value keeps the last accepted settings; `daecore status` and `daecore doctor` name the setting and reason. Without a valid copy, commands that need settings fail. Setup, update and corpus builds require a valid file.

| Setting | Type | Allowed values | Default | Takes effect | What it does |
|---|---|---|---|---|---|
| `[daemon]` `keep_running` | boolean | `true` or `false` | `false` | next daemon start (`daecore restart`) | Keep the background service running after the last agent disconnects. |
| `[query_log]` `enabled` | boolean | `true` or `false` | `true` | next daemon start (`daecore restart`) | Write local sealed recall logs. Disabling stops future entries after restart; retained history is unchanged. |
| `[updates]` `check` | boolean | `true` or `false` | `true` | daemon: next start (`daecore restart`); commands run without it: when they start | Check for stable releases and show cached update notices. Explicit `daecore update` still checks for updates. |
| `[resources]` `gpu_reserve_mb` | integer | at least 0 | `0` | daemon: next start (`daecore restart`); commands run without it: when they start | Extra GPU headroom in MiB beyond memory other programs are measured to use and its recent peak. Zero adds no fixed reserve. |
| `[setup.codex]` `approval_mode` | string | `"approve"` or `"auto"` | `"approve"` | next `daecore setup` or `daecore update` | Allow Daecore tools without asking (`approve`) or follow Codex's approval policy (`auto`). |
<!-- End of the generated settings table. -->

Agent tool calls have two fixed limits that are not settings: each call has a
30-second execution deadline, and each agent session may call one tool
at most 180 times a minute. Agents keep their own limits too: `daecore setup`
gives Codex `tool_timeout_sec = 60`, so Daecore's own timeout reply reaches it
first, while an agent that stops waiting sooner than 30 seconds ends the call
before that reply arrives. CLI search uses the same 30-second execution deadline.
Starting and attaching the daemon has a separate preparation budget (default
30 seconds); after attachment, the CLI waits 45 seconds for the answer, as the
relay does.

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

Package-data migrations are always explicit: the daemon and the affected
commands report an owed `daecore refresh --all` or `daecore memory
reclassify`, and the operator runs it. The daemon is demand-lived and stops a
fixed 30 seconds after its final attachment; `daemon.keep_running = true` is
the one residency choice.
The three model roles are fixed by each Daecore release; model/provider
artifacts cannot be substituted through configuration or environment
variables, even by repeating the release model ID. Installation selects the
execution profile automatically. A troubleshooting override is documented in
the [troubleshooting guide](troubleshooting.md); it keeps the installed release.
Automatic synchronization is controlled
installation-wide with `daecore sync --auto` or `daecore sync --off`.
Owned-memory lifecycle is derived from creation, qualifying response returns, and
exact reaffirmation against a dormancy deadline, so there is no decay sweep
to arm or disarm. Qualifying evidence reactivates a dormant memory by moving
its derived deadline; reactivation is part of the same lifecycle derivation,
not a separate control. An annotation is additive context only and never
moves that deadline.

Generated/imported memory remains installation-global. Corpus scope follows
each request's `workspaces` argument; it defaults to the current workspace.
Ranking is fixed by the release. The updater never rewrites authored
configuration: a setting an older release used is ignored and listed until
you remove it.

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
| One workspace's sources, ignore, discovery, or archive policy | Automatic cache-aware rebuild of that workspace. |
| Global ignore or several workspace policies | One cache-aware all-workspace generation build. |
| Process-stable table | Staged until `daecore restart` when the daemon is running. |
| `[setup.*]` | Staged until `daecore setup`. |

Automatic builds reuse compatible chunks, facets, and embeddings and publish
through one atomic generation pointer flip. Recall continues serving the last
published generation until the new one verifies. A second save during a build
coalesces into the final pending state.

An automatic configuration rebuild makes at most three attempts. If none
publishes, Daecore records a durable installation-wide pause and continues
serving the last good generation. Run `daecore sync` to retry the cache-aware build after fixing
the cause; use `daecore refresh` when an explicit repair is needed.

An edit made while the daemon is stopped is compared with the served
generation at the next start and queues the same cache-aware catch-up; it does
not require another save. If an enabled workspace root is unavailable, its
work remains pending. The one-second lifecycle poll detects the root when it
returns, rebuilds it through the same generation path, and then starts corpus
watching for subsequent file edits.

If automatic sync is off, a valid save is still validated and backed up, but
corpus work remains pending for `daecore sync`. Apply staged changes with
the command listed in the table above.

An invalid settings file is never rewritten and never replaces the served
generation. Daecore keeps the last settings it accepted, the validated copy in
`daecore.toml.last-valid`, instead of falling back to defaults, so a mistyped
opt-out never turns a feature back on; a daemon that starts meanwhile uses the
same copy. `daecore status` and `daecore doctor` name the file, the setting
and the problem. Automatic corpus work pauses, and corpus builds,
`daecore add`, `daecore setup` and `daecore update` refuse, until the file
is fixed; a successful `daecore setup` keeps the settings it applied as the
copy. Generated-memory processing
and consented native-memory mirroring continue; Daecore's mirror lifecycle
never mutates or deletes the live host files. Fixing and saving the file clears
the pause automatically, and corpus edits observed during the pause remain
queued for the repaired policy. A deleted authority is restored byte-for-byte
from the validated bytes of `daecore.toml.last-valid` when possible. Recovery
preserves a file recreated by an editor while the backup is being checked;
that new save goes through normal validation. If neither a valid active file
nor a valid recovery copy is available, commands that need the settings fail
until the file is fixed.

Use plain `daecore refresh` for a requested hard configuration swap. The
command chooses the minimum correct rebuild and internally goes all-workspace
and cold when geometry changed. `daecore refresh --all --cold` remains the
explicit clean-room repair path for intentionally discarding reusable work.
