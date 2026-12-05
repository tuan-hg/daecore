"""Check or rebuild the word index that exact-word search reads."""
from __future__ import annotations

import sys

from daecore import exit_codes, term
from daecore.cli.commands.memory.common import _memory_store, complete_memory_write

_COMMAND = 'daecore memory rebuild-word-index'


def cmd_rebuild_word_index(args):
    """Compare the word index with the stored memories, and rebuild it unless ``--check`` was given.

    The body index holds no text of its own and the note index only a copy of
    each memory's notes, so a rebuild reads every memory and changes none. Doctor names this command when the two disagree; ``--check``
    also finds words changed behind the index, which Doctor's read-only
    comparison cannot see.
    """
    from daecore.cli.common import shown_error
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.store import MemoryStoreLockError, MemoryStoreLockTimeout

    check_only = bool(args.check)
    title = 'Checking the word index' if check_only else 'Rebuilding the word index'
    with term.lifecycle(title, stream=sys.stdout) as flow:
        try:
            with term.loading('Comparing the word index with the stored memories', flow=flow):
                store = _memory_store()
                found, _warning = complete_memory_write(
                    store, lambda: store.repair_word_index(rebuild=not check_only))
        except KeyboardInterrupt:
            flow.finish('interrupted', detail='nothing was changed')
            return exit_codes.INTERRUPTED
        except (MemoryStoreLockTimeout, StoreAccessBusyError) as exc:
            term.step('fail', 'Memory store busy', detail=shown_error(exc), fix=_COMMAND, stream=sys.stdout)
            flow.finish('failed', title='Nothing changed')
            return exit_codes.FAILED
        except (MemoryStoreLockError, RuntimeError, OSError) as exc:
            term.step('fail', 'The word index could not be proven', detail=shown_error(exc), fix='daecore doctor',
                      stream=sys.stdout)
            flow.finish('failed', title='Nothing changed')
            return exit_codes.FAILED
        return _finish(found, flow=flow)


def _finish(found: dict, *, flow) -> int:
    """Close the flow with what the comparison found, and return the command's exit code."""
    if not found['entry_faults'] and found['text_error'] is None:
        flow.finish('complete', title='The word index matches the stored memories')
        return exit_codes.OK
    # SQLite's own reason stays out of the screen: it names internals, not what to do.
    detail = (term.count(found['entry_faults'], 'memory', 'memories') + ' missing from or left over in the index'
              if found['entry_faults'] else 'indexed words differ from the stored text')
    if found['rebuilt']:
        flow.finish('complete', title='Word index rebuilt from the stored memories', detail=f'it had {detail}')
        return exit_codes.OK
    term.step('warn', 'The word index differs from the stored memories', detail=detail, fix=_COMMAND,
              stream=sys.stdout)
    flow.finish('partial', title='Rebuild needed')
    return exit_codes.DRIFT
