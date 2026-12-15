"""Start the installed, model-free service and count only completed request methods."""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

if __name__ == '__main__':
    import daecore
    from daecore.daemon import operation_hooks

    assert Path(daecore.__file__).is_relative_to(Path(sys.prefix))
    operation_hooks.install()
    from daecore.server.tool_requests import ToolRequestMiddleware

    original = ToolRequestMiddleware.__call__
    log = Path(os.environ['DAECORE_HOME']).parent / 'methods'

    async def observe(self, context, call_next):
        result = await original(self, context, call_next)
        with log.open('a', encoding='utf-8') as stream:
            stream.write(f'{context.method}\n')
        return result

    ToolRequestMiddleware.__call__ = observe
    # Only the offline word counter comes from the test checkout.
    sys.path.append(str(Path(__file__).resolve().parents[3]))
    runpy.run_path(str(Path(__file__).with_name('_service.py')), run_name='__main__')
