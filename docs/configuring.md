# Settings

Daecore has one settings file. This guide covers where it is, the tables that apply to
the whole installation, which files each workspace includes, and ignore rules.

**On this page:** [Edit settings](#editing-the-file) · [Installation](#installation-wide-tables) · [Sources](#workspace-sources-and-discovery) · [Ignore rules](#ignore-rules) · [After a save](#what-happens-after-a-save)

Edit the installation's `daecore.toml` in Daecore's folder, normally
`~/.daecore/daecore.toml`. Setup or `daecore relocate` may have recorded another
folder; `daecore status -v` shows where it is. `DAECORE_HOME` is a temporary
override, for a one-off setup into a chosen folder; it does not move existing
data. To move an existing installation, see
[moving Daecore's folder](moving.md#moving-daecores-folder-on-the-same-device).

It is the settings file for the whole installation and all its workspaces. There is no
`--config` flag. A `daecore.toml` or `.daecoreignore` file inside a project has no
effect.

`workspaces.toml` is another file, the list of your workspaces. Daecore writes it, so do
not edit it: use `daecore add` and `daecore remove`. If somebody deleted a workspace from
it by hand, `daecore remove WORKSPACE` still clears what Daecore holds of it.

If that list is damaged or deleted, Daecore uses its last good copy,
`workspaces.toml.last-valid`, and puts the file back by itself. So an edit that
Daecore cannot read is undone. The edited file stays in the same folder as
`workspaces.damaged.toml`.

## Editing the file

Let setup create the file, and leave its `schema_version` line as it is. `daecore add`
creates a section for each workspace. Edit that section, and don't make up an ID: every
workspace, also a disabled one, needs exactly one section of its own.

`daecore sources -w NAME --ignore LINE` and `--declare PATH` add an ignore
pattern or a declared source to that section, so you do not have to find it.
They change nothing else in the file.
[Leave files out](project-documents.md#leave-files-out) shows both.

Commands take the workspace name that `daecore sources` shows, or `NAME@SUFFIX` when two
have the same name. In the settings file, a section has the ID that `daecore add` gave
the workspace.

- Save the file as UTF-8 without a byte-order mark.
- Write numbers and `true` or `false` without quotes.
- In TOML, a key belongs to the table header above it. So put the settings of the
  installation in tables of their own, and don't write the same table twice.
- On Windows, use forward slashes in a path, or single quotes, as in `'C:\notes'`.

Daecore ignores a key it doesn't know, and `daecore status` and `daecore doctor` list it.
A key that looks like a slip, such as `keep_runing`, is refused, and the message names the
key you probably meant.

## Installation-wide tables

<!-- Generated from the settings catalogue by scripts/gen_settings_doc.py. -->
Unset settings use their defaults. An invalid value keeps the last accepted settings; `daecore status` and `daecore doctor` name the setting and reason. Without a valid copy, commands that need settings fail. Setup, update and document builds require a valid file.

| Setting | Type | Allowed values | Default | Takes effect | What it does |
|---|---|---|---|---|---|
| `[daemon]` `keep_running` | boolean | `true` or `false` | `false` | next service start (`daecore restart`) | Keep the background service running after the last agent disconnects. |
| `[query_log]` `enabled` | boolean | `true` or `false` | `true` | next service start (`daecore restart`) | Write local sealed recall logs. Disabling stops future entries after restart; retained history is unchanged. |
| `[search]` `results` | string or integer | `"auto"`, or 3 to 20 | `"auto"` | next service start (`daecore restart`) | How many results a `recall` or `daecore search` reply shows. `auto` decides from their estimated relevance. A number always shows that many, or every result when fewer were found. `daecore search` shows at most 10. |
| `[updates]` `check` | boolean | `true` or `false` | `true` | service: next start (`daecore restart`); commands run without it: when they start | Check for stable releases and show cached update notices. Explicit `daecore update` still checks for updates. |
| `[resources]` `gpu_reserve_mb` | integer | at least 0 | `0` | service: next start (`daecore restart`); commands run without it: when they start | Extra GPU headroom in MiB beyond memory other programs are measured to use and its recent peak. Zero adds no fixed reserve. |
| `[resources]` `model_idle_minutes` | integer | 0 to 10080 | `30` | next service start (`daecore restart`) | Minutes without a search, a save or indexing after which Daecore unloads its models on a computer where they run on the processor. The next search loads them again and takes a few seconds longer. Zero keeps them loaded. On a graphics card they always stay loaded. |
| `[setup.codex]` `approval_mode` | string | `"approve"` or `"auto"` | `"approve"` | next `daecore setup` or `daecore update` | Allow Daecore tools without asking (`approve`) or follow Codex's approval policy (`auto`). |
<!-- End of the generated settings table. -->

[Set a fixed number](architecture/search.md#set-a-fixed-number) explains what a
number in `[search]` changes in a reply.

These are the settings for everyday use. Three others help with a problem:

- [The service cannot bind its port](troubleshooting.md#the-service-cannot-bind-its-port).
- [Another Windows account has access on purpose](troubleshooting.md#doctor-reports-access-by-another-account).
- [A tool call or a search runs out of time](troubleshooting.md#tool-call-or-cli-search-hangs-or-times-out).

[Environment variables](reference/environment.md) change a setting for one run, or for
troubleshooting.

## Workspace sources and discovery

A workspace section takes `sources`, `ignore` and `discovery`. A setting of the whole
installation has no effect there, and Daecore reports it as an unknown key. Files reach the
index in two ways:

- **Discovery** finds the documents in the folder by itself, and your
  [ignore rules](#ignore-rules) keep files out.
- **A declared source** names one file, or one folder and the files it takes. Ignore
  rules don't apply to it. It still can't leave the workspace, follow a link that leads
  outside or open a protected path.

The `files` list of a declared folder works like a `.gitignore` file in that folder: the
last line that matches decides, and a `!` line drops a path again.

Discovery also takes files outside the declared sources. To index only what you declare,
set `discovery.enabled = false`. A workspace without declared sources then has no
documents. Write these tables under the workspace ID that is already in your file:

```toml
[workspace."ws-example".discovery]
enabled = false

[[workspace."ws-example".sources]]
name = "site_notes"
path = "docs/notes"
files = ["*.md", "!drafts/**"]
```

Daecore finds Markdown, other text markup, PDF, Word and PowerPoint files by
itself. Plain text, logs, local HTML and record files such as CSV and JSON need a
declared source. [Document formats](reference/document-formats.md#supported-inputs)
lists every extension. Declare a file or a selected directory, for example:

```toml
[[workspace."ws-example".sources]]
name = "build_records"
path = "records/builds.jsonl"

[[workspace."ws-example".sources]]
name = "handbook"
path = "handbook"
files = ["*.html", "*.htm"]
```

HTML needs a declaration because generated sites and coverage reports often repeat a lot
of text. Use `files = ["*"]` to take every supported file in the folder and below it, or
`files = ["/*"]` for the folder's own files only.

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Stable source name matching `^[a-z][a-z0-9_]{0,31}$`; unique within the workspace. |
| `path` | string | One file or folder relative to the workspace root. |
| `files` | list of strings | Required for a folder and refused for a file: the files the folder source takes, as `.gitignore` lines relative to that folder. |
| `parser_options` | table | Options for reading the files: `title_field`, `date_field`, `lead_field`, `title_from_filename`, `date_from_filename`, `doc_title_from_first_h1` and `csv_rows_per_chunk`. |

A file and all its passages share one date, the first of these that holds a
real day: the front matter's `date` field, or the field that `date_field`
names; its `updated` field; a `**Date:**`, "Updated" or "Superseded" line near
the top of the text; a day at the start of the file name, such as
`2026-11-30-standup.md`, unless `date_from_filename = false`; and the file's
last commit while the file is unchanged since it. A file with none of these
shows when it was first indexed.

The format of a file decides how Daecore reads it; there is no `parser` setting. Don't
let two declared sources select the same file. The first one then owns it, and Doctor
reports the overlap.

<a name="ignore-policy"></a>

## Ignore rules

Ignore rules keep files out of search. Some messages call them the *ignore policy*.

Discovery applies them in this order, and the last match wins:

1. The repository's own rules, as git applies them: your global excludes file
   (`core.excludesFile`, by default `~/.config/git/ignore`), the repository's
   `.git/info/exclude`, and the `.gitignore` files from the top of the
   repository down to each folder.
2. The shipped defaults that exclude dependencies, caches and tool folders.
   Folders with general names, such as `build` or `dist`, are left to your
   own rules.
3. Installation-wide `[ignore].patterns`.
4. The workspace's `ignore.patterns`.

A workspace outside any git repository starts at step 2. The shipped defaults apply even
without an `[ignore]` table, or with an empty one. If a table already exists in your file,
edit it there and don't add it a second time:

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
  folder, so `review-notes.md` can return. To keep `vendor/our-docs/`
  while the shipped defaults exclude every `vendor` folder, use `"!/vendor/"`,
  `"/vendor/*"` and `"!/vendor/our-docs/"`.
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
include) and from the repository's configuration. It reads these files itself,
without running git, and skips the system-wide configuration and conditional
includes.

A repository nested inside the workspace applies its own rules below its
folder; the rules around it decide whether that folder is entered at all. If
the repository that holds a workspace ignores the workspace's own folder,
Daecore treats the workspace as outside that repository.

When an ignore rule changes:

- **With automatic sync on,** editing a `.gitignore` file or `.git/info/exclude`
  inside a workspace rescans that workspace in the background, as a
  `daecore.toml` edit does. A `.gitignore` inside a folder discovery skips
  changes nothing.
- **Edits Daecore does not see while it runs,** because it was stopped or
  because they touched your global excludes file, are applied at its next start
  when they change an ignore file the last scan read.
- **A new `.gitignore` in a folder that had none, or a change to your git
  configuration,** is applied by the next `daecore sync` or rebuild of that
  workspace.

These rules affect discovery, and not declared sources. If both ways reach a file, leave
it out of both: with an ignore rule, and with a `!` line in the `files` of every declared
source that takes it.

A source's `files` lines follow these same rules, read from the source's
folder: a line with a `/` at its start or in its middle is anchored to that
folder, `*` stays within one name, `**` crosses folders, and a matched folder
takes everything inside it. So a `!` line cannot drop a file inside a folder
another line takes; take the folder's contents instead, as in
`["notes/*", "!notes/drafts/"]`. A `!` line naming a folder does not drop the
files a broader line still matches: `"!drafts/**"` drops everything below the
`drafts` folder. Letter case follows the rule above.

## What happens after a save

When you save the file, Daecore waits until it stops changing, checks it, and then uses
it. If you save several times while you edit, it can use a valid state in between. An
editor that replaces the whole file at once avoids that. `daecore status` shows which
settings and which work are still waiting.

| You change | Daecore |
|---|---|
| Comments or formatting, or you write a default value out | Does nothing |
| The `sources`, `ignore` or `discovery` of a workspace | Applies the new rules to the index in use. It removes the files they leave out, and reads files that are new or whose reading options changed. It rebuilds nothing |
| `[ignore]`, or several workspaces | Does the same in each enabled workspace |
| A setting in the table above | Uses it at the time in the column Takes effect |

- If you save again while Daecore applies a change, the new save comes next.
- If applying a change fails, Daecore tries again by itself, at most a minute
  apart.
- Edits made while the service is stopped are checked at the next start, and an
  unavailable workspace stays pending until it returns.
- With automatic sync off, Daecore still takes over valid settings and keeps a copy, but
  the work on your documents waits for `daecore sync`.

### An invalid file

Daecore leaves an invalid file as it is, and status and Doctor name the file, the key and
the reason.

- Searches keep using the last valid settings, from `daecore.toml.last-valid`. Daecore
  never falls back to defaults, because they could reverse a choice of yours.
- An agent cannot quote a project file in a memory, and earlier quotes stay
  unchecked, because the invalid file may hold a new ignore rule for a file that
  agents must not see. The refusal names the setting to correct.
- Setup, update, `daecore add` and builds of the index need a valid file, and refuse until
  it is fixed.
- Agents can still save memories, and agent memory stays in sync.

Once you fix and save the file, the waiting work continues under the new rules. If the
file was deleted, Daecore can put the last valid copy back, unless an editor wrote a new
file in the meantime. Without a valid file or such a copy, commands that need settings
fail.

An update never rewrites the settings you wrote, and new settings are always optional.

## Related pages

- [Automatic sync](usage.md#automatic-sync): how Daecore follows your files.
- [Rebuild guidance](troubleshooting.md#when-to-use-daecore-sync-refresh-and---cold):
  when a rebuild is required.
- [Environment variables](reference/environment.md): settings for one run or for
  troubleshooting.
- [Architecture](architecture/README.md#settings-and-packages): how the
  service reads settings, and when it uses the last accepted copy.
- [Documents and indexing](architecture/documents.md#declared-sources-and-discovery-take-different-routes):
  how a declared source and discovery each reach a file.
- [How discovery chooses files](architecture/discovery.md): which files discovery
  takes, and what the ignore rules leave out.
