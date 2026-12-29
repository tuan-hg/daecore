# Adding project documents

This guide covers how to let agents search a project's documents, how to see
and choose what is indexed, and how to write documents that search finds.

**On this page:** [Add a folder](#add-a-folder) · [See what is indexed](#see-what-is-indexed) · [Leave files out](#leave-files-out) · [Stop indexing](#stop-indexing-a-folder) · [Writing documents](#writing-retrievable-documents)

## Add a folder

Memory works without workspace documents. To include a project directory,
replace `/path/to/your-project` with its path. Preview what Daecore would
index, then add the folder.

```bash
daecore add /path/to/your-project --dry-run
```

```bash
daecore add /path/to/your-project
```

Inside the directory, `daecore add` needs no path. In the commands below,
replace `your-project` with the workspace name shown by `daecore sources`.

When you add a new workspace, Daecore tries a small overview such as the
project README first. Once you see **Search available**, your agent can
search completed files. Each new search includes the files that finished
indexing since the previous search. A large file appears all at once.

Search results warn you while coverage is partial. A missing file may still
be waiting for its turn. Leave `add` running until it reports **Workspace
ready**. If it stops early, completed files remain searchable. Run
`daecore add` again for the same folder to approve and finish indexing.

If Daecore cannot open a folder in the project, it indexes the rest and names the
folder under **Not readable** before it asks. It adds those files by itself once it
can open the folder. A file or folder whose name Daecore cannot use is left out too,
until you rename it.

If you move or rename a workspace's folder, run `daecore add` with its new path.
Daecore recognizes the folder and keeps the same workspace. When only the files
look the same, `add` asks whether the workspace moved there. A copy looks the
same too, so `--yes` cannot answer that, and `add` then changes nothing.

> [!NOTE]
> Adding a workspace also connects that project's Claude Code memory at the next
> sync, unless you disconnected it or left it unticked in setup; see
> [agent memory](agent-memory.md#agent-memory-sync).

Source selection and ignore rules belong in [the settings file](configuring.md).
Repository-local `daecore.toml` and `.daecoreignore` files have no effect.

## See what is indexed

`daecore sources` shows what Daecore reads: your workspaces, their files that
need attention, and connected agent memory.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/sources-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/sources-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/sources-dark.svg">
  <img src="../assets/terminal/sources-light.svg" alt="daecore sources lists the workspaces cedar and handbook with their searchable files and passages. In cedar, notes/scan.pdf was left out because it has no text layer, and the row beneath it gives the fix. The connected Claude Code and Codex memory follows." width="640">
</picture>

*Example data. The scanned PDF holds only images, so it has no text to index.*

To see why a file was or wasn't indexed and whether a source includes it now,
run `daecore sources --path docs/previews.md` inside the workspace. The file
path is relative to your current folder. From elsewhere, name the workspace and
give the path from its root:
`daecore sources -w your-project --path docs/previews.md`.

`daecore sources -w your-project --all` lists every stored file decision.
If discovery left out a file made almost entirely of unreadable
tokens, both reports show the `!` pattern to add to the workspace's ignore
lines in `daecore.toml`. Run `daecore sync` to read it again.

Each workspace shows its searchable files and passages. Its files follow under
`Files in` and the workspace name: up to ten file or folder rows, problems
first. A count below them tells you how many more there are. An out-of-date
file still has searchable passages from its last good read. A file marked “not indexed yet” has none. A left-out file shows
its reason and any available fix. Empty files share one counted line. Partial
and recovered reads are informational. For an ignored path, `--path` shows
the matching rule and where it came from.

A fixable refusal, such as a scanned PDF with no text layer, or a file or folder
still awaiting attention after 24 hours can make `sources` and Doctor exit with
code 3. Suggestions, unreadable-token exclusions and empty files are
informational.

## Leave files out

Below the rows, a `Suggestions` row counts the flagged files for each kind of
suggestion. A file can have several suggestions.
`daecore sources -w your-project --review` lists suggested exclusions and shows why
each file was flagged. Suggested patterns cover only flagged files in the
current listing and leave cited files searchable. An ignore pattern applies
to discovered files. For a declared file the report names its declaration. Add `--json` to
read each group's file counts, evidence and memory citations. To see which
files a set of patterns would exclude or keep, pass each pattern separately,
for example `daecore sources -w your-project --test-ignore "/drafts/" --test-ignore "/old.md"`.
In Git Bash prefix the command with `MSYS_NO_PATHCONV=1` to keep the leading
slashes. As in Git, a later pattern overrides an earlier one, but a `!`
pattern cannot bring back a file whose folder is excluded: exclude the
folder's contents (`/drafts/*`) instead of the folder.

To save a pattern, use `--ignore` in place of `--test-ignore`:

```bash
daecore sources -w your-project --ignore "/drafts/"
```

Daecore adds it to the workspace's settings in `daecore.toml` at once. It names
the first files it will no longer index (`-v` names them all) and any of them
that a saved memory cites.
The files themselves stay where they are. With automatic sync on, Daecore
updates search in the background. Otherwise run `daecore sync`. To undo the
change, delete the line from `daecore.toml`.

## Add files Daecore does not find by itself

Plain text, logs, HTML and records such as CSV and JSON are indexed only when
you declare them. Declare one file by its path:

```bash
daecore sources -w your-project --declare records/builds.csv
```

For a folder, also name the files to take, as `.gitignore` patterns relative to
that folder. Repeat `--files` for more than one pattern, or use `--files "*"`
for every file that Daecore can read:

```bash
daecore sources -w your-project --declare handbook --files "*.html"
```

Inside the workspace's folder you can leave out `-w`; the path then starts at
your current folder.

## Stop indexing a folder

To stop indexing a workspace, preview the removal, then approve it:

```bash
daecore remove your-project --dry-run
```

```bash
daecore remove your-project
```

Original files and saved memories remain, and the workspace's agent memory stays
connected.

## Writing retrievable documents

Search finds passages, so write each one to make sense on its own:

- Use focused headings, and keep a decision and its reason together.
- For an incident, record what failed, why, what changed and how the fix was
  checked.
- Add a date when timing matters, and a link when another document supplies
  needed context.

For example, a page about a static-site preview can say:

```markdown
## Isolate preview output

Preview builds write to a temporary directory. A missing image can stop a
build midway, so publishing directly into the served directory could leave
an incomplete site. Copy the finished output only after link checks pass.

The preview check builds a page with a deliberately missing image and
confirms that the previously published site stays unchanged.
```

There is no required folder layout or document size. To keep older material
out of search, ignore it. These are writing practices, not a guarantee of
retrieval quality.

## Related pages

- [Settings](configuring.md#workspace-sources-and-discovery): sources, ignore rules
  and what happens after a change.
- [Document formats](reference/document-formats.md): which files are found
  automatically, and what is read from each.
- [Indexing problems](troubleshooting.md#indexing): a file is missing or not read.
- [Documents and indexing](architecture/documents.md): how documents are read,
  indexed and kept in step with their files.
- [How discovery chooses files](architecture/discovery.md): which undeclared files
  enter the index.
