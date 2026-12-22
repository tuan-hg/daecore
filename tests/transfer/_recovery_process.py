"""Run one populated publication or recovery in an isolated interpreter."""
import errno
import sys

from daecore.daemon import operation_hooks
from daecore.transfer import verification
from tests.transfer._import_process import main

operation_hooks.install()

mode = sys.argv[2]
if mode == 'disk-full':
    from daecore.transfer import index_additions
    project = index_additions.project_additions
    def fill_volume(*args, undo, **kwargs):
        def full():
            print('projection write reached ENOSPC', file=sys.stderr, flush=True)
            raise OSError(errno.ENOSPC, 'projection volume full')
        undo.seal_rows = full
        return project(*args, undo=undo, **kwargs)
    index_additions.project_additions = fill_volume
if mode == 'recover':
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.daemon.maintenance.completion import collect_completed_operation_work
    from daecore.memory.store import MemoryStore
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.paths import home
    read_identity = MemoryStore.read_identity_snapshot
    def observed_identity(self, **options):
        # Daecore reads an identity that raises as a damaged store, so this must accept every argument the real one does.
        print('scanned the live memory identity', file=sys.stderr, flush=True)
        return read_identity(self, **options)
    MemoryStore.read_identity_snapshot = observed_identity
    original = verification.verify_in_fresh_process
    def verify(*args, **kwargs):
        print('entered the fresh verifier', file=sys.stderr, flush=True)
        return original(*args, **kwargs)
    verification.verify_in_fresh_process = verify
    (op,) = CLI_ENTRYPOINT_OPERATION_TYPES['memory import']
    outcome = attempt_automatic_maintenance_recovery(restart_daemon=False)
    print(outcome, flush=True)
    if outcome.state.value in {'recovered', 'not_needed'}:
        with operation_scope(op, initiator=Initiator.CLI):
            print(collect_completed_operation_work(home()))
    raise SystemExit(0 if outcome.state.value in {'not_needed', 'recovered'} else 3)
raise SystemExit(main())
