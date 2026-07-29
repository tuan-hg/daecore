"""Session-identity precedence for MCP request attribution."""
from types import SimpleNamespace

from daecore.server import attribution


def _meta_ctx(episode=None, extra_cls=True):
    """ctx whose request_context.meta carries daecore/episode in model_extra."""
    extra = {} if episode is None else {attribution.EPISODE_META_KEY: episode}
    meta = SimpleNamespace(model_extra=extra) if extra_cls else extra
    request_context = SimpleNamespace(meta=meta)
    session = SimpleNamespace(client_params=None)
    return SimpleNamespace(session=session, request_context=request_context)


def _conn_ctx(protocol_version, state=None, episode=None):
    conn = SimpleNamespace(protocol_version=protocol_version, state=state)
    session = SimpleNamespace(client_params=None, _connection=conn)
    ctx = _meta_ctx(episode=episode)
    ctx.session = session
    return ctx


class EpisodePrecedenceTests:
    def test_relay_episode_wins_over_everything(self):
        ctx = _conn_ctx('2025-06-18', state={}, episode='ep-abc')
        _, session = attribution.extract_agent_attribution(ctx)
        assert session == 'ep-abc'

    def test_episode_read_from_plain_dict_meta(self):
        ctx = _meta_ctx(episode='ep-dict', extra_cls=False)
        _, session = attribution.extract_agent_attribution(ctx)
        assert session == 'ep-dict'

    def test_blank_episode_ignored(self):
        ctx = _conn_ctx('2026-07-28', state={}, episode='   ')
        _, session = attribution.extract_agent_attribution(ctx)
        assert session == attribution.UNATTRIBUTED_SESSION

    def test_overlong_episode_truncated(self):
        ctx = _meta_ctx(episode='x' * 500)
        _, session = attribution.extract_agent_attribution(ctx)
        assert session == 'x' * 128


class ConnectionScratchTests:
    def test_legacy_connection_state_is_stamped_once(self):
        state = {}
        ctx = _conn_ctx('2025-06-18', state=state)
        _, first = attribution.extract_agent_attribution(ctx)
        _, second = attribution.extract_agent_attribution(ctx)
        assert first == second
        assert state[attribution.CONNECTION_STATE_KEY] == first

    def test_two_legacy_connections_get_distinct_sessions(self):
        _, a = attribution.extract_agent_attribution(_conn_ctx('2025-06-18', state={}))
        _, b = attribution.extract_agent_attribution(_conn_ctx('2025-06-18', state={}))
        assert a != b

    def test_modern_connection_never_uses_scratch(self):
        state = {}
        ctx = _conn_ctx('2026-07-28', state=state)
        _, session = attribution.extract_agent_attribution(ctx)
        assert session == attribution.UNATTRIBUTED_SESSION
        assert attribution.CONNECTION_STATE_KEY not in state

    def test_unusable_state_falls_closed(self):
        ctx = _conn_ctx('2025-06-18', state=None)
        _, session = attribution.extract_agent_attribution(ctx)
        assert session == attribution.UNATTRIBUTED_SESSION


class StubCompatibilityTests:
    """Test doubles without _connection keep pre-v2 stamp-once semantics."""

    def test_stub_session_stamped_once(self):
        ctx = _meta_ctx()
        _, first = attribution.extract_agent_attribution(ctx)
        _, second = attribution.extract_agent_attribution(ctx)
        assert first == second

    def test_unsettable_stub_falls_back_to_process_id(self):
        class Frozen:
            __slots__ = ('client_params',)

            def __init__(self):
                self.client_params = None

        ctx = SimpleNamespace(session=Frozen(), request_context=None)
        _, session = attribution.extract_agent_attribution(ctx)
        assert session == attribution._PROCESS_SESSION_ID


class ProcessIdentityTests:
    def test_ctx_less_uses_process_session(self):
        runtime, session = attribution.extract_agent_attribution(None)
        assert runtime == 'unknown'
        assert session == attribution._PROCESS_SESSION_ID

    def test_process_session_shared_across_consumers(self):
        from daecore.server import rate_limit, search, tool_runtime
        assert search._PROCESS_SESSION_ID == attribution._PROCESS_SESSION_ID
        assert rate_limit._PROCESS_SESSION_ID == attribution._PROCESS_SESSION_ID
        assert tool_runtime._PROCESS_SESSION_ID == attribution._PROCESS_SESSION_ID


class RuntimeNameTests:
    def test_client_info_name_normalised(self):
        info = SimpleNamespace(name='Claude  Code')
        params = SimpleNamespace(client_info=info)
        session = SimpleNamespace(client_params=params)
        ctx = SimpleNamespace(session=session, request_context=None)
        runtime, _ = attribution.extract_agent_attribution(ctx)
        assert runtime == 'claude-code'

    def test_wire_alias_clientinfo_tolerated(self):
        info = SimpleNamespace(name='codex')
        params = SimpleNamespace(client_info=None, clientInfo=info)
        session = SimpleNamespace(client_params=params)
        ctx = SimpleNamespace(session=session, request_context=None)
        runtime, _ = attribution.extract_agent_attribution(ctx)
        assert runtime == 'codex'
