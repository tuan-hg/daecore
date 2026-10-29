# Configuring Daecore

Edit the installation's `daecore.toml`, normally `~/.daecore/daecore.toml`.
`DAECORE_HOME` selects a different home; it does not move existing data there.
For an existing installation, follow the relocation action reported by
[filesystem troubleshooting](troubleshooting.md#setup-refuses-a-cloud-synced-or-network-home).

This is the settings file for the whole installation and its registered
workspaces. There is no `--config` flag. Repository-local `daecore.toml` and
`.daecoreignore` files have no effect; setup and `add` do not import them.

`workspaces.toml` is a separate, machine-written registry. Do not put settings
in it. A leftover `<home>/config.toml` is refused even beside `workspaces.toml`.
With the daemon stopped, rename the old registry to `workspaces.toml`; if both
exist, preserve them and resolve the duplicate first. The rename does not
rebuild indexes.

**On this page:** [Edit settings](#editing-the-file) · [Installation](#installation-wide-tables) · [Sources](#workspace-sources-and-discovery) · [Ignore rules](#ignore-policy)

## Editing the file

Let setup create the starting file, and keep its `schema_version` line unchanged.
`daecore add` creates a settings section for each registered workspace. Edit that
section instead of inventing an ID: every registered workspace, including a
disabled one, needs exactly one matching section.

Commands normally take the workspace name shown by `daecore sources`, or the
qualified `NAME@SUFFIX` it prints when names collide. Inside the settings file,
sections use the stable workspace ID assigned by `add`.

Save as UTF-8 without a byte-order mark. Known settings are strictly typed:
quoted numbers and strings used as booleans are invalid. TOML keys stay inside
the most recent table header, so place installation settings in their own
top-level tables. Do not declare the same table twice. On Windows, use forward
slashes in double-quoted paths or a TOML literal string such as `'C:\notes'`.

Unrecognized keys are ignored and listed by `daecore status` and `daecore doctor`.
A near-miss of a current key in the same table, such as `keep_runing`, is refused
and names the likely intended key. Exact retired names remain reported and
ignored, even when they resemble a current key.

## Installation-wide tables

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

The table lists settings intended for routine use. For a port conflict, use
[the port repair instructions](troubleshooting.md#the-daemon-cannot-bind-its-port).
For deliberately shared Windows access, see
[trusted-account diagnostics](troubleshooting.md#doctor-reports-access-by-another-account).
[Environment variables](reference/environment.md) cover temporary troubleshooting
and process controls. [Tool timeout diagnosis](troubleshooting.md#tool-call-or-cli-search-hangs-or-times-out)
explains the fixed execution limits.

## Workspace sources and discovery

A workspace section accepts `sources`, `ignore`, `discovery` and `archive`.
Putting an installation setting inside it does not configure that setting; it
is reported as an unknown key.

Without declared sources, Daecore discovers supported documents and checks
whether their content is suitable for indexing. Declared sources explicitly
select files and bypass discovery ignore rules, but still obey safety checks,
including workspace containment, protected paths and symlink escape prevention.
A declared source names one file, or one folder and the files it takes: the
folder's `files` list reads as a `.gitignore` placed in that folder would, so
the last matching line decides and a `!` line drops a path again.

With declared sources, `discovery.cascade = true` also checks the undeclared
remainder of the workspace; this is the default. Set it to `false` to index only
declared sources. For example, adapt these tables under the workspace ID already
present in your file:

```toml
[workspace."ws-example".discovery]
cascade = false

[[workspace."ws-example".sources]]
name = "site_notes"
path = "docs/notes"
files = ["*.md", "!drafts/**"]
```

Automatic discovery covers Markdown, text markup (reStructuredText, AsciiDoc
and Org), PDF, DOCX and PPTX.
The [format reference](reference/document-formats.md) lists exact
extensions, extracted content and limits.
Plain `.txt` files, logs, local HTML (`.html` and `.htm`), CSV, JSON, JSONL and
NDJSON require explicit source declarations. Declare a file or a selected
directory, for example:

```toml
[[workspace."ws-example".sources]]
name = "build_records"
path = "records/builds.jsonl"

[[workspace."ws-example".sources]]
name = "handbook"
path = "handbook"
files = ["*.html", "*.htm"]
```

HTML stays explicit because generated sites and coverage reports often contain
large amounts of repeated content. Declared HTML retains text extraction, links
and automatic refresh. Use `files = ["*"]` to take every supported file in the
folder and below it, or `files = ["/*"]` for the folder's own files only.

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Stable source name matching `^[a-z][a-z0-9_]{0,31}$`; unique within the workspace. |
| `path` | string | One file or folder relative to the workspace root. |
| `files` | list of strings | Required for a folder and refused for a file: the files the folder source takes, as `.gitignore` lines relative to that folder. |
| `parser_options` | table | Options for the detected shape: `labels`, `chunking`, `lead_field`, `title_field`, `date_field`, `date_from_filename`, `doc_title_from_first_h1`, `title_from_filename` and `csv_rows_per_chunk`. |
| `sealed` | boolean | Treat every file the source takes as archived material. |

The parser is selected automatically; there is no `parser` setting. Paths must
stay within the workspace. Avoid overlapping source declarations: incremental
updates use first-match ownership, and Doctor reports overlaps.

## Ignore policy

Discovery applies ignore rules in this order, with the last match winning:

1. The repository's own rules, as git applies them: your global excludes file
   (`core.excludesFile`, by default `~/.config/git/ignore`), the repository's
   `.git/info/exclude`, and the `.gitignore` files from the top of the
   repository down to each folder.
2. The shipped defaults that exclude common non-document files and directories.
3. Installation-wide `[ignore].patterns`.
4. The workspace's `ignore.patterns`.

A workspace outside any git repository starts at the second layer. Omitting
`[ignore]` or leaving it empty does not remove the shipped defaults. Edit these
tables where they already exist rather than adding duplicate table headers:

```toml
[ignore]
patterns = ["scratch/"]

[workspace."ws-example".ignore]
patterns = [
  "docs/drafts/*",
  "!docs/drafts/review-notes.md",
  "site/generated/",
  "site/private.html",
  "!.agents/",
  "!AGENTS.md",
]
```

Each pattern works exactly like a line in a `.gitignore` file, matched against
the path from the workspace root, written with forward slashes:

- A pattern without a `/`, or with only a trailing one, matches a name at any
  depth: `scratch/` excludes every folder named `scratch`.
- A `/` at the start or in the middle anchors the pattern to the workspace
  root: `site/generated/` and `/site/generated/` match only that folder.
- A trailing `/` matches folders only.
- `*` and `?` match within one name, and `[...]` matches one character from a
  set. `**/` matches zero or more folders, and a trailing `/**` matches
  everything inside a folder.
- A `!` pattern brings back a path that an earlier pattern excluded, but
  nothing inside an excluded folder can come back until the folder does.
  Above, `docs/drafts/*` excludes the folder's contents rather than the
  folder, so `review-notes.md` can return. To keep `tests/knowledge-fixtures/`
  while the shipped defaults exclude every `tests` folder, use `"!/tests/"`,
  `"/tests/*"` and `"!/tests/knowledge-fixtures/"`.
- A pattern starting with `#` is a comment, and unescaped trailing spaces are
  dropped. A `\` makes the next character literal, as in `'\#notes.md'`; write
  such patterns as TOML literal strings, in single quotes.

Because `daecore.toml` comes after the repository's rules, it can bring back
what a repository ignores. Many repositories ignore folders that hold knowledge
an agent needs, such as agent instructions or local notes; the `!.agents/` and
`!AGENTS.md` lines above bring those back. Bring back each excluded folder on
the way down: a pattern cannot reach inside a folder that stays excluded.

Matching follows the repository's `core.ignoreCase` setting, which git chooses
when it creates the repository; outside a repository it ignores case on Windows
and macOS and respects it elsewhere. Daecore reads `core.ignoreCase` and
`core.excludesFile` from your global git configuration (`~/.config/git/config`
or `$XDG_CONFIG_HOME/git/config`, then `~/.gitconfig`, including files they
include) and from the repository's configuration. It does not read the
system-wide configuration or conditional includes, and it never runs git.

A repository nested inside the workspace applies its own rules below its
folder; the rules around it decide whether that folder is entered at all. If
the repository that holds a workspace ignores the workspace's own folder,
Daecore treats the workspace as outside that repository.

When automatic sync is on, editing a `.gitignore` file or `.git/info/exclude`
inside a workspace rescans that workspace in the background, as a
`daecore.toml` edit does; a `.gitignore` inside a folder discovery skips
changes nothing. Edits Daecore does not see while it runs, because it was
stopped or because they touched your global excludes file, are applied at its
next start when they change an ignore file the last scan read. A new
`.gitignore` in a folder that had none, or a change to your git configuration,
is applied by the next `daecore sync` or rebuild of that workspace.

These rules affect discovery and the undeclared remainder, not declared
sources.

If a file is reachable through both routes, exclude it from discovery and from
every declared source that includes it. A `!` line in a source's `files` alone
does not prevent discovery from admitting the same file.

A source's `files` lines follow these same rules, read from the source's
folder: a line with a `/` at its start or in its middle is anchored to that
folder, `*` stays within one name, `**` crosses folders, and a matched folder
takes everything inside it. So a `!` line cannot drop a file inside a folder
another line takes; take the folder's contents instead, as in
`["notes/*", "!notes/drafts/"]`. A `!` line naming a folder does not drop the
files a broader line still matches: `"!drafts/**"` drops everything below the
`drafts` folder. Letter case follows the rule above, and the archive patterns
below work the same way from the workspace root.

## Archived documents

Archived documents remain indexed but are excluded from ordinary recall.
Folder components named `archive` or `archived`, ignoring case, mark files
as archived. Names such as `history`, `old` or `archives` do not do so by
themselves. A source's `sealed = true` marks every file it takes, and the
workspace's archive patterns can mark others, declared or discovered:

```toml
[workspace."ws-example".archive]
patterns = [
    "docs/history/",
    "docs/old/*",
    "!docs/old/INDEX.md",
    "!docs/archive/README.md",
]
```

The patterns read as `.gitignore` lines relative to the workspace. A path they
match, alone or through a folder they match, is archived. A `!` line matching a
file itself keeps it current over every other archive rule, including archive
folder names, status metadata and `sealed = true`, so the last line above keeps
that README current. As in git, a `!` line cannot bring a file back from a
folder another line archives: archive the folder's contents, as `docs/old/*`
does, to make an exception inside it. The patterns never admit ignored,
excluded or unsupported files.

Opening YAML or TOML metadata, or a leading metadata header, can also mark a
text document with a `status` value of `archived`, `sealed`, `superseded`, `retired`,
`withdrawn` or `deprecated`. Only bounded opening metadata is examined; a
mention in body text, an example or an incomplete declaration does not archive
the document. File content cannot override an archive path or explicit rule.
Structured-record contents are not treated as document-status declarations.

Agents can request archived passages with `filters.archived: true` in `browse` and
`fetch_stats`, follow them with `explore_link` using
`history: true`, or inspect a known reference. `recall`, `recent_context` and
new citations exclude archived passages. Archiving changes search eligibility;
it does not create historical copies or prevent edits. See the
[MCP reference](reference/mcp-tools.md) for exact arguments.

## What happens after a save

The daemon waits for unchanged bytes and validates them before applying a save.
A valid intermediate file can still be applied if it remains unchanged long
enough. Use an editor that saves by atomic replacement to avoid exposing
intermediate edits. `daecore status` reports staged settings and pending work.

| Change | Response |
|---|---|
| Comments, formatting, or explicitly writing an unchanged default | No rebuild. |
| One workspace's sources, ignore, discovery or archive policy | A cache-aware rebuild of that workspace. |
| Global ignore or several workspace policies | A cache-aware rebuild across the affected installation. |
| A setting in the catalogue above | The timing shown in its Takes effect column. |

Automatic builds reuse compatible work and keep serving the last published
index until a replacement has passed verification. A later save during a build
is retained for the next catch-up. If repeated attempts fail, automatic rebuilding
pauses with a reported reason; fix it and run `daecore sync` to retry.

Edits made while the daemon is stopped are checked at the next start. An
unavailable workspace stays pending until it returns. If automatic sync is off,
valid settings are still accepted and backed up, while document-index work waits
for `daecore sync`.

An invalid file is left untouched. Ordinary reads keep using the last accepted
settings from `daecore.toml.last-valid`; they do not substitute defaults that
could reverse a choice. Status and Doctor report the file, key and reason.
Setup, update, `add` and document builds require a valid file and refuse until
it is fixed. Saved-memory processing and already-approved agent memory imports
continue without changing the original host files.

Fixing and saving the file clears the settings pause and lets queued document
work proceed under the repaired policy. If the file was deleted, Daecore can
restore the accepted copy without replacing a file an editor recreated in the
meantime. Without a valid file or accepted copy, commands that need settings fail.
Existing authored settings are not rewritten when a release improves its starting
template; new settings remain optional.

Use [synchronization](usage.md#synchronization) for routine catch-up, and follow
[repair guidance](troubleshooting.md#when-to-use-daecore-sync-refresh-and---cold)
when a rebuild is required.
