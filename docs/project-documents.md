# Adding project documents

This guide covers how to let agents search the documents of a project, how to see
and choose what is indexed, and how to write documents that search finds.

**On this page:** [Add a folder](#add-a-folder) · [See what is indexed](#see-what-is-indexed) · [Leave files out](#leave-files-out) · [Stop indexing](#stop-indexing-a-folder) · [Writing documents](#write-documents-that-search-finds)

## Add a folder

Memory works without project documents. To add a project folder, replace
`/path/to/your-project` with its path. Preview what Daecore would index, then
add the folder. From then on it is a *workspace*.

```bash
daecore add /path/to/your-project --dry-run
```

```bash
daecore add /path/to/your-project
```

Inside the folder, `daecore add` needs no path. In the commands below,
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
> Adding a workspace also connects Claude Code's memory of that project at the
> next sync, unless you disconnected it or left it unticked in setup; see
> [agent memory](agent-memory.md#agent-memory-sync).

Which files a workspace includes is set in
[the settings file](configuring.md#workspace-sources-and-discovery). A `daecore.toml` or
`.daecoreignore` file inside the project has no effect.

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

For each workspace you see how many files and passages a search can find, and then up to
ten files, with problems first:

- **Out of date:** a later read failed. Search still finds the text of the last good one.
- **Not indexed yet:** the file waits for its turn, and search doesn't find it.
- **Left out:** the row gives the reason, and a fix if there is one.

Two options show more:

- `daecore sources -w your-project --all` lists every file.
- `daecore sources --path docs/previews.md` explains one file: whether it is indexed, and
  which rule or source decides about it. The path starts at your current folder. From
  elsewhere, add `-w your-project` and give the path from the workspace's root.

Sometimes Daecore leaves out a file because it seems to hold no readable words. Both
options then show the `!` line that brings it back. Add it to the workspace's ignore lines
in `daecore.toml`, and run `daecore sync`.

In a script, `daecore sources` and `daecore doctor` exit with code 3 when a file was left
out for a reason you can fix, such as a scanned PDF without text, or when a file or folder
has waited for more than 24 hours.

## Leave files out

An *ignore line*, written like a line in a `.gitignore` file, keeps files out of search.

1. **Look for files you don't need.** The row `Suggestions` counts files that may not help
   a search, such as copies and older versions. This command lists them with the reasons,
   and then the ignore lines that would leave them out:

   ```bash
   daecore sources -w your-project --review
   ```

   A file that a memory cites gets no ignore line, so it stays searchable. Add `--json` to
   read all the details.

2. **Test a line before you save it.** Daecore shows which files it would leave out:

   ```bash
   daecore sources -w your-project --test-ignore "/drafts/"
   ```

   Repeat `--test-ignore` to test several lines together. In Git Bash, write
   `MSYS_NO_PATHCONV=1` in front of the command, or the slash at the start gets lost.

3. **Save it** with `--ignore`:

   ```bash
   daecore sources -w your-project --ignore "/drafts/"
   ```

   Daecore adds the line to the workspace's settings in `daecore.toml` at once. It names
   the first files it will no longer index (`-v` names them all), and any of them that a
   saved memory cites.

The files themselves stay where they are. With automatic sync on, the index follows in the
background; otherwise run `daecore sync`. To undo the change, delete the line from
`daecore.toml`.

As in Git, a later line overrides an earlier one. But a `!` line can't bring back a file
while its folder is left out. Leave out the contents of the folder instead, as in
`/drafts/*`. Ignore lines apply only to files that Daecore finds by itself, and not to
[files you declared](#add-files-daecore-does-not-find-by-itself).
[Ignore rules](configuring.md#ignore-policy) explains the patterns.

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

<a name="writing-retrievable-documents"></a>

## Write documents that search finds

Search returns passages, not whole files, so write each section to make sense on its
own:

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

There is no required folder layout or document size. To keep older material out of
search, ignore it. Writing this way helps a search, and can't guarantee that it finds
the right passage.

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
