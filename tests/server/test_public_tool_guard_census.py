"""Every public MCP tool is protected by construction, not by call sites.

Rate limiting used to be a line inside each tool body: fourteen call sites, and
a new tool was unprotected until someone remembered the fifteenth. The common
guard (`run_mcp_tool`) now checks the cap before any other gate, so protection
follows from registration. This census proves that: the registered function for
every name in the authoritative inventory carries the guard's marker, the
retired per-tool helper is gone from the import surface, and the guard really
does consult the limiter before it runs a tool body.
"""
from __future__ import annotations

import sys

import pytest

from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests._server_test_helpers import _BASIC_TOML, _load_server_with_config


@pytest.fixture
def registered_tools(monkeypatch):
    """Reload the server against a double that keeps the registered function.

    The suite-wide MCPServer stub records tool NAMES only, and two recall tools
    are factory-produced with no module attribute to reach them by — so the
    registration seam itself is the only place their functions are observable.
    """
    mcpserver = sys.modules['mcp.server.mcpserver']

    class _RecordingMCPServer(mcpserver.MCPServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._registered_tool_fns: dict = {}

        def tool(self, name=None, *, structured_output=None):
            register = super().tool(name=name)

            def _decorator(fn):
                self._registered_tool_fns[name or fn.__name__] = fn
                return register(fn)

            return _decorator

    monkeypatch.setattr(mcpserver, 'MCPServer', _RecordingMCPServer)
    server, _authority = _load_server_with_config(_BASIC_TOML)
    return server.mcp._registered_tool_fns


class PublicToolGuardCensusTests:
    """The inventory and the guard marker must agree, name for name."""

    def test_the_registration_seam_sees_exactly_the_public_inventory(
        self, registered_tools,
    ):
        """Without this, the marker sweep below could pass over an empty map."""
        assert set(registered_tools) == set(PUBLIC_MCP_TOOL_NAMES)

    def test_every_registered_tool_carries_its_own_guard_marker(
        self, registered_tools,
    ):
        assert set(registered_tools) == set(PUBLIC_MCP_TOOL_NAMES)
        unguarded = sorted(
            name for name, fn in registered_tools.items()
            if getattr(fn, '_daecore_tool_guard', None) != name
        )

        assert unguarded == [], (
            'public MCP tools registered outside the common guard (and so '
            f'outside its rate limiter): {unguarded}'
        )

    def test_only_embedding_dependent_tools_request_the_readiness_wait(
        self, registered_tools,
    ):
        guarded = sorted(
            name for name, fn in registered_tools.items()
            if getattr(fn, '_daecore_content_readiness', False)
        )
        assert guarded == ['recall', 'recall_timeline']

    def test_the_retired_per_tool_rate_limiter_is_gone_from_the_surface(self):
        """No tool body can reach a private limiter that no longer exists."""
        import daecore.server as server_package

        assert not hasattr(server_package, '_check_mcp_rate_limit')


class GuardRateLimitEnforcementTests:
    """The cap is the guard's first act, ahead of every other gate."""

    def _run(self, monkeypatch, recorder):
        from daecore.server import rate_limit, tool_runtime

        monkeypatch.setattr(rate_limit, 'check_mcp_rate_limit', recorder)
        return tool_runtime

    def test_the_limiter_runs_once_with_the_tool_name_before_the_body(
        self, monkeypatch,
    ):
        events: list[tuple] = []

        def _recorder(tool_name, ctx, *, config=None):
            events.append(('limit', tool_name, ctx))

        def _body():
            events.append(('body',))
            return 'ok'

        tool_runtime = self._run(monkeypatch, _recorder)

        assert tool_runtime.run_mcp_tool('health', None, _body) == 'ok'
        assert events == [('limit', 'health', None), ('body',)]

    def test_the_cap_is_scoped_to_one_tool_at_a_time(self, monkeypatch, tmp_path):
        """One busy tool must not lock a client out of the whole surface."""
        from daecore.server import rate_limit
        from daecore.server.tool_runtime import _enforce_public_tool_rate_limit

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_MCP_RATE_LIMIT_PER_MIN', '1')
        rate_limit._LIMITERS.clear()

        _enforce_public_tool_rate_limit('recall', None)
        _enforce_public_tool_rate_limit('remember', None)

        with pytest.raises(rate_limit.McpError):
            _enforce_public_tool_rate_limit('recall', None)

    def test_a_denied_call_never_reaches_the_tool_body(self, monkeypatch):
        from daecore.server.rate_limit import RATE_LIMIT_ERROR_CODE

        ran: list[int] = []

        def _denier(tool_name, _ctx, *, config=None):
            from daecore.server.tool_runtime import ErrorData, McpError

            raise McpError(ErrorData(
                code=RATE_LIMIT_ERROR_CODE,
                message='Daecore MCP rate limit exceeded',
                data={'tool': tool_name},
            ))

        tool_runtime = self._run(monkeypatch, _denier)

        with pytest.raises(tool_runtime.McpError) as excinfo:
            tool_runtime.run_mcp_tool('health', None, lambda: ran.append(1))

        assert excinfo.value.error.code == RATE_LIMIT_ERROR_CODE
        assert ran == []
