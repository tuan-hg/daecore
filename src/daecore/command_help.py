"""The words of every command's help, in one place.

Each command a person can type has one entry: the one-line summary that root
help, the front door and the command's own page all show, the notes below its
options, one to three examples, and its exit codes. The parsers that build
those pages and the generated CLI reference read it from here, so a command is
described one way everywhere.

``serve`` and ``_drift-plan`` have no entry: programs start them and no help
lists them.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from daecore import exit_codes

DOCS_URL = 'https://github.com/tuan-hg/daecore/blob/main/docs/README.md'

# What each exit code means unless a command says something more exact.
_MEANINGS: Mapping[int, str] = MappingProxyType({
    exit_codes.OK: 'success',
    exit_codes.FAILED: 'failed',
    exit_codes.USAGE: 'invalid usage',
    exit_codes.DRIFT: 'needs attention',
    exit_codes.PARTIAL: 'partly complete',
    exit_codes.DISABLED: 'Daecore or this workspace is disabled, or its on/off state could not be read',
    exit_codes.INTERRUPTED: 'cancelled',
})
# Every command can be given invalid arguments or cancelled with Ctrl-C.
_SHARED = (exit_codes.USAGE, exit_codes.INTERRUPTED)


@dataclass(frozen=True, slots=True)
class CommandHelp:
    """One command's help. ``exits`` holds the command's own codes, each with
    its meaning or ``None`` for the usual one; invalid usage and Ctrl-C apply
    to every command and are added for it."""

    summary: str
    notes: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()
    exits: Mapping[int, str | None] = field(default_factory=dict)
    see_also: str | None = None


_OK = exit_codes.OK
_FAILED = exit_codes.FAILED
_DRIFT = exit_codes.DRIFT
_PARTIAL = exit_codes.PARTIAL
_DISABLED = exit_codes.DISABLED

COMMANDS: Mapping[str, CommandHelp] = MappingProxyType({
    # --- Memory --------------------------------------------------------------
    'search': CommandHelp(
        "Search your agents' memory and workspace files",
        notes=("Results come in the order your agents' recall uses. --inspect shows one result in full.",),
        examples=('daecore search "why was this approach chosen?"',
                  'daecore search "release checks" -w Atlas', 'daecore search --inspect MEM_ID'),
        exits={_OK: None, _FAILED: None, _DISABLED: None},
    ),
    'remember': CommandHelp(
        'Keep information available across future sessions',
        examples=('daecore remember "Verify the changed behavior before committing"',),
        exits={_OK: None, _FAILED: None, _DISABLED: None},
    ),
    'forget': CommandHelp(
        'Permanently erase memory Daecore owns, after a 24-hour undo window',
        notes=(
            'Choose one memory by its mem_ reference, a workspace, a filter or --all. Earlier versions of '
            'a corrected memory go with it; newer replacements stay unless selected.',
            'Each request waits 24 hours unless you choose to run it early during a memory export. '
            'You can undo it until it starts. After that, nothing in Daecore can bring the memory back.',
            'Agent memories and workspace files belong to their sources and cannot be erased here. To '
            'fix a memory, run `daecore memory correct` instead. Copies outside Daecore are not affected.',
        ),
        examples=('daecore forget MEM_ID --dry-run', 'daecore forget -w Atlas --dry-run',
                  'daecore forget undo REQUEST'),
        exits={_OK: 'scheduled, undone or reported', _FAILED: None, _DISABLED: None},
    ),
    'memory': CommandHelp('Back up, transfer and correct saved memories'),
    'memory health': CommandHelp(
        'Show which memories need attention and how memory is made up',
        examples=('daecore memory health', 'daecore memory health -v'),
        exits={_OK: None, _FAILED: None, _PARTIAL: 'some sections could not be read', _DISABLED: None},
    ),
    'memory backup': CommandHelp(
        'Back up saved memories and their history',
        examples=('daecore memory backup D:/daecore-backups',),
        exits={_OK: None, _FAILED: None, _DISABLED: None},
    ),
    'memory restore': CommandHelp(
        'Recover from a verified backup; replaces current memory state',
        notes=('For recovery from damage, such as a failed integrity check. It verifies the backup and '
               'previews what it replaces, then asks before restoring.',),
        examples=('daecore memory restore --dry-run', 'daecore memory restore D:/daecore-backups --dry-run'),
        exits={_OK: None, _FAILED: None, _DISABLED: None},
    ),
    'memory export': CommandHelp(
        'Save memories in an encrypted export file',
        notes=('Choose a folder outside the Daecore home. Keep the code separate from the file. '
               'You need both to add the memories on another device. If a forget request is waiting, '
               'export asks whether to erase its memories now. Press Enter to keep its undo window and cancel the export. '
               'You can export while Daecore is disabled once all forget requests have run or been undone.',),
        examples=('daecore memory export .',),
        exits={_OK: None, _FAILED: None, _DISABLED: 'the on/off state could not be read'},
    ),
    'memory import': CommandHelp(
        'Add saved memories from an export file',
        notes=('Enter the code in an interactive terminal. Review which memories will be added. '
               'This device keeps its own copy of any exact match. After approval, you can link matching projects. '
               'Import the file again to reconsider a link.',),
        see_also=('For Claude Code or Codex agent memory on this device, run `daecore sources -v`, '
                  'then `daecore sync connect SOURCE` with the source reference it shows.'),
        examples=('daecore memory import memories.daecore',),
        exits={_OK: None, _FAILED: None, _DISABLED: None},
    ),
    'memory reclassify': CommandHelp(
        'Label memories and documents that are not labeled yet',
        notes=('Daecore does the same work in the background; while it is labeling, this command shows its '
               'progress instead. It needs the optional classifier, which '
               '`daecore update --models --classifier install` adds.',),
        examples=('daecore memory reclassify --dry-run', 'daecore memory reclassify'),
        exits={_OK: None, _FAILED: None, _PARTIAL: 'some texts are still not labeled', _DISABLED: None},
    ),
    'memory rebuild-word-index': CommandHelp(
        'Rebuild the word index that exact-word search reads',
        notes=('Compares the index with the stored memories and rebuilds it from them if they differ. The '
               'index holds no text of its own, so no memory changes. `daecore doctor` names this command '
               'when the two disagree.',),
        examples=('daecore memory rebuild-word-index --check', 'daecore memory rebuild-word-index'),
        exits={_OK: None, _FAILED: None, _DRIFT: '--check found a difference', _DISABLED: None},
    ),
    'memory correct': CommandHelp(
        'Replace, retire or merge memories after reviewing them',
        notes=('It shows the current text first and asks before applying. The earlier memories stay '
               'retained, and `daecore memory revert` undoes a correction.',),
        examples=('daecore memory correct MEM_ID --replace "The service listens on port 3002" '
                  '--reason "The port changed"',
                  'daecore memory correct MEM_ID --retire --reason "No longer true"'),
        exits={_OK: None, _FAILED: None, _DISABLED: None},
    ),
    'memory revert': CommandHelp(
        'Undo a correction and restore the earlier memory',
        examples=('daecore memory revert CORRECTION_ID',),
        exits={_OK: None, _FAILED: None, _DISABLED: None},
    ),
    # --- Workspaces ----------------------------------------------------------
    'add': CommandHelp(
        "Add a workspace's files to Daecore",
        notes=('When a removed project or a project from another device matches this folder, you can link its saved memories here. '
               'With --yes, links stay available to review the next time you run daecore add interactively.',),
        examples=('daecore add .', 'daecore add ../notes --dry-run', 'daecore add ../notes --yes'),
        exits={_OK: None, _FAILED: None, _PARTIAL: 'workspace added but indexing incomplete', _DISABLED: None},
    ),
    'remove': CommandHelp(
        "Remove a workspace's files from Daecore; keep saved memories",
        notes=("Removes the workspace's indexed files from Daecore and stops syncing it. Saved memories keep "
               'their project names, and the files on disk are untouched. Removing the workspace clears its project links. You can link the memories '
               'again with daecore add FOLDER.',),
        examples=('daecore remove Atlas --dry-run', 'daecore remove Atlas', 'daecore remove Atlas --cancel'),
        exits={_OK: None, _FAILED: None, _PARTIAL: 'removal pending; it finishes later', _DISABLED: None},
    ),
    'sources': CommandHelp(
        'Show connected sources and which files each workspace includes',
        notes=('Each workspace shows up to ten file or folder rows, with problems first. '
               'Use --review for the files behind each suggestion count, or --path to check a file or folder against the current rules.',),
        examples=('daecore sources', 'daecore sources -w Atlas --all', 'daecore sources --path notes/plan.md -v'),
        exits={_OK: 'nothing needs attention', _FAILED: None, _DRIFT: 'a source needs attention',
               _PARTIAL: 'the report is incomplete'},
    ),
    'sync': CommandHelp(
        'Catch up sources or control automatic syncing',
        examples=('daecore sync', 'daecore sync --auto', 'daecore sync connect SOURCE --dry-run'),
        exits={_OK: 'complete', _FAILED: None, _PARTIAL: None, _DISABLED: None},
    ),
    'refresh': CommandHelp(
        'Rebuild the index from workspace files',
        notes=('Builds a new index and switches to it in one step. Without --all it refreshes the current '
               'workspace, unless a settings change needs every index rebuilt; then it rebuilds them all. '
               'Unchanged work is reused, and an interrupted refresh resumes on its own.',),
        examples=('daecore refresh', 'daecore refresh --all'),
        exits={_OK: None, _FAILED: None, _DRIFT: 'the new index is incomplete',
               _PARTIAL: 'some workspaces were unavailable', _DISABLED: None},
    ),
    # --- Installation --------------------------------------------------------
    'setup': CommandHelp(
        'Prepare Daecore and connect your AI agents',
        notes=('Use --guide to connect any other app that supports MCP.',),
        examples=('daecore setup', 'daecore setup --host detected --yes', 'daecore setup --check'),
        # Setup acts for the whole user account, so only Daecore's own switch refuses it.
        exits={_OK: 'complete', _FAILED: 'failed, or --check found settings out of date',
               _PARTIAL: None, _DISABLED: 'Daecore is disabled, or its on/off state could not be read'},
    ),
    'update': CommandHelp(
        'Update Daecore, or repair the current version',
        notes=('Installs the newest stable release, or a local source tree with --source, beside the current '
               'version. It then refreshes agent connections, finishes any index rebuild it needs, verifies '
               'the result and restarts Daecore. It reuses earlier work and never starts a from-scratch '
               "rebuild on its own. With --models it only repairs the installed version's models.",),
        examples=('daecore update', 'daecore update --models'),
        exits={_OK: None, _FAILED: None, _PARTIAL: None},
    ),
    'doctor': CommandHelp(
        'Check that every part of Daecore works',
        notes=('Checks settings, models, storage, search, agent apps and backups.',),
        examples=('daecore doctor', 'daecore doctor -v', 'daecore doctor --json'),
        exits={_OK: 'checks completed without failure or actionable file or folder findings',
               _DRIFT: 'workspace files or folders need attention', _FAILED: 'failed or incomplete'},
    ),
    'status': CommandHelp(
        'Show installation and workspace status; -v for details',
        examples=('daecore status', 'daecore status -v', 'daecore status --watch'),
        exits={_OK: None, _FAILED: None, _PARTIAL: 'some parts could not be read'},
    ),
    'enable': CommandHelp(
        'Re-enable Daecore entirely, or enable one workspace',
        notes=('Without a workspace, Daecore turns back on, then restarts and is verified even if it was '
               'already on. With a workspace (its name, or NAME@SUFFIX when names collide), only that '
               'workspace turns back on. With automatic sync on, Daecore catches up its file changes while '
               'it runs or at its next start; otherwise run `daecore sync`.',),
        examples=('daecore enable', 'daecore enable Atlas'),
        exits={_OK: None, _FAILED: None, _DRIFT: None},
    ),
    'disable': CommandHelp(
        'Disable Daecore entirely, or disable one workspace',
        notes=("Without a workspace, Daecore turns off: your agents' requests are refused and Daecore stops. "
               'With a workspace (its name, or NAME@SUFFIX when names collide), only that workspace turns '
               'off: recall, indexing and watching skip it until it is enabled again.',),
        examples=('daecore disable', 'daecore disable Atlas'),
        exits={_OK: None, _FAILED: None, _DRIFT: None},
    ),
    'restart': CommandHelp(
        'Restart Daecore so settings read at start take effect',
        notes=('Connected agents stay attached. It starts Daecore if it is stopped; if Daecore is disabled, '
               'run the `daecore enable` command it reports first.',),
        examples=('daecore restart',),
        exits={_OK: None, _FAILED: None, _DISABLED: None},
    ),
    'uninstall': CommandHelp(
        'Remove this Daecore installation while preserving memory',
        examples=('daecore uninstall --dry-run', 'daecore uninstall', 'daecore uninstall --purge --dry-run'),
        exits={_OK: None, _FAILED: None},
    ),
    'relocate': CommandHelp(
        "Move Daecore's folder to another folder on a fixed local drive",
        notes=('Daecore copies its folder once, checks the copy and records the new place; every program and '
               'agent app finds it there without a restart, and the old copy is removed automatically.',),
        examples=('daecore relocate D:/Daecore --dry-run', 'daecore relocate D:/Daecore'),
        exits={_OK: None, _FAILED: None, _DISABLED: None},
    ),
})


def summary(path: str) -> str:
    """The command's one-line summary."""
    return COMMANDS[path].summary


def exit_note(path: str) -> str:
    """The command's exit codes as one note, lowest first."""
    own = COMMANDS[path].exits
    codes = sorted({*own, *_SHARED})
    return 'Exit codes: ' + '; '.join(f'{code} {own.get(code) or _MEANINGS[code]}' for code in codes)


def page(path: str) -> dict:
    """Keyword arguments that give a parser this command's help page."""
    entry = COMMANDS[path]
    return {
        'description': entry.summary,
        'notes': entry.notes,
        'examples': entry.examples,
        'see_also': entry.see_also,
        'epilog': exit_note(path) if entry.exits else None,
    }


__all__ = ['COMMANDS', 'DOCS_URL', 'CommandHelp', 'exit_note', 'page', 'summary']
