"""Put the workspace list back while the service runs."""
from __future__ import annotations

import logging

from daecore.config import StableSaveDetector, file_stamp
from daecore.workspace.registry import put_registry_back, registry_is_lost, registry_path


class WorkspaceListKeeper:
    """Looks at the list once a second. A list that is damaged or gone is replaced by its last good copy once it has
    held still for two looks: until then a person may be saving it."""

    def __init__(self) -> None:
        self._saves = StableSaveDetector()

    def look(self) -> None:
        path = registry_path()
        seen, held = self._saves.observe(path)
        if seen not in ('stable-change', 'stable-absent'):
            return
        # Taken before the list is judged, so that a change made meanwhile is seen at the next look.
        stamp = file_stamp(path)
        if not registry_is_lost() or self._put_back(held):
            self._saves.mark_applied(stamp)

    def _put_back(self, held: bytes | None) -> bool:
        """False when maintenance or a new save came first. The next look then tries again."""
        from daecore.daemon.quiescence import background_mutation_unit
        from daecore.observability.event_log import append_reindex_event
        from daecore.workspace.config_transaction import configuration_change

        with background_mutation_unit('workspace-availability', trace_routine_lifecycle=False) as admitted:
            if not admitted:
                return False
            with configuration_change():
                if not put_registry_back(held):
                    return False
        state = 'gone' if held is None else 'damaged'
        logging.getLogger(__name__).warning('The workspace list was %s. Put its last good copy back.', state)
        append_reindex_event('workspace_list_restored', 'warn', state=state)
        return True


__all__ = ['WorkspaceListKeeper']
