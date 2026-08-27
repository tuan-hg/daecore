"""Module entry point — makes ``python -m daecore <verb>`` work.

The installed ``daecore`` console script is the normal invocation path.
When that script's directory is absent from ``PATH`` (common on Windows
when the user profile contains a space), ``python -m daecore`` is the
documented recovery spelling — see ``docs/setup.md`` § Troubleshooting.

Both spellings share one runtime-selection authority: this module delegates
to the same ``_daecore_entry`` redirect stub the console script targets, so
module invocation resolves ``runtime/current`` and hands off to the active
managed runtime exactly as the script does — it never runs a stale seed
package or diagnoses a different runtime than the one ``daecore`` serves.
``daecore.__init__`` stays metadata-only so nothing heavier than the stub
loads before that handoff decision.
"""
from __future__ import annotations

from _daecore_entry import main

if __name__ == '__main__':
    main()
