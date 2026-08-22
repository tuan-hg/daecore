"""Install decides readiness from typed health facts, never from health prose.

The live MCP probe used to join the `health` tool's text blocks and match
labels — `memory_path`, `memories`, `chunk_count`, `index_status` — out of
them. A harmless wording or spacing change could therefore fail a healthy
install, or let an incomplete one pass. These tests pin the replacement at
both ends: the probe reads the structured block, and a block that is missing
or does not validate fails readiness honestly rather than falling back.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from daecore.health_readiness import (
    HEALTH_READINESS_META_KEY,
    HEALTH_READINESS_SCHEMA,
    HealthReadiness,
)
from daecore.setup import install
from daecore.setup.install.readiness import _result_metadata

INSTALL_SRC = Path(install.__file__).parent


class _Result:
    """The parsed shape an MCP client hands back from `call_tool`."""

    def __init__(self, meta):
        self.meta = meta
        self.content = ()
        self.isError = False


# ------------------------------------------------------------ metadata access


def test_the_probe_reads_the_readiness_block_from_result_metadata():
    payload = {
        'schema': HEALTH_READINESS_SCHEMA,
        'memory': 'ready',
        'index': 'ready',
        'chunk_count': 4,
    }
    assert _result_metadata(_Result({HEALTH_READINESS_META_KEY: payload})) == payload


def test_metadata_is_read_under_the_wire_spelling_too():
    """Client versions differ on whether they expose `meta` or `_meta`."""
    payload = {'schema': HEALTH_READINESS_SCHEMA}

    class _Wire:
        meta = None
        _meta = {HEALTH_READINESS_META_KEY: payload}

    assert _result_metadata(_Wire()) == payload


@pytest.mark.parametrize(
    'meta', [None, {}, {'daecore/other': {}}, 'not-a-mapping'],
    ids=['none', 'empty', 'other-key', 'not-a-mapping'],
)
def test_an_absent_block_reads_as_none_rather_than_a_guess(meta):
    assert _result_metadata(_Result(meta)) is None


# --------------------------------------------------------------- probe verdict


def _probe(readiness, **overrides):
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

    fields = {
        'initialized': True,
        'tool_names': tuple(sorted(PUBLIC_MCP_TOOL_NAMES)),
        'health_ok': True,
        'health_text': 'daecore health',
        'readiness': readiness,
    }
    fields.update(overrides)
    return install.McpReadinessProbe(**fields)


def test_a_probe_without_a_readiness_block_is_not_verified():
    """Missing structure must fail, not degrade to a prose read."""
    assert _probe(None).verified is False


def test_a_probe_with_a_valid_block_is_verified():
    assert _probe(HealthReadiness('ready', 'ready', 3)).verified is True


@pytest.mark.parametrize('posture', ['locked', 'unavailable'])
def test_memory_that_is_not_readable_is_never_verified(posture):
    """Locked or unreadable memory cannot be usable."""
    assert _probe(HealthReadiness(posture, 'unavailable', 0)).verified is False


@pytest.mark.parametrize(
    ('posture', 'detail'),
    [
        ('locked', 'OS keychain'),
        ('unavailable', 'daecore doctor'),
    ],
)
def test_unusable_memory_has_an_actionable_failure(posture, detail):
    probe = _probe(HealthReadiness(posture, 'unavailable', 0))
    assert detail in (probe.readiness_error or '')


# ------------------------------------------------------------- final verdicts


class TestVerdicts:
    def _readiness(self, tmp_path, monkeypatch, readiness, **kwargs):
        monkeypatch.setattr(
            install, '_ensure_install_daemon',
            lambda **_kw: ('http://127.0.0.1:7424/mcp', None),
        )
        monkeypatch.setattr(
            install, '_probe_mcp_readiness', lambda _url: _probe(readiness),
        )
        return install._verify_install_readiness(
            _opts(tmp_path), _results(), **kwargs,
        )

    @pytest.mark.parametrize(
        ('memory', 'index', 'chunks', 'status', 'exit_code'),
        [
            ('ready', 'ready', 5, 'ready', 0),
            ('ready', 'ready', 0, 'memory-ready', 0),
            ('ready', 'building', 0, 'memory-ready', 0),
            ('ready', 'missing', 0, 'memory-ready', 0),
            ('locked', 'unavailable', 0, 'failed', 1),
            ('unavailable', 'missing', 0, 'failed', 1),
        ],
        ids=[
            'populated', 'ready-but-empty', 'building', 'missing',
            'locked-memory', 'unavailable-memory',
        ],
    )
    def test_every_posture_maps_to_its_documented_exit(
        self, tmp_path, monkeypatch, memory, index, chunks, status, exit_code,
    ):
        verdict = self._readiness(
            tmp_path, monkeypatch, HealthReadiness(memory, index, chunks),
        )
        assert (verdict.status, verdict.exit_code) == (status, exit_code)

    def test_an_applicable_corpus_without_a_populated_index_is_refused(
        self, tmp_path, monkeypatch,
    ):
        verdict = self._readiness(
            tmp_path, monkeypatch, HealthReadiness('ready', 'ready', 0),
            corpus_applicable=True,
        )
        assert (verdict.status, verdict.exit_code) == ('failed', 1)
        assert 'applicable workspace corpus' in verdict.detail

    def test_structured_state_alone_moves_the_verdict(self, tmp_path, monkeypatch):
        """No matching phrase is needed anywhere; the block is sufficient."""
        empty = self._readiness(
            tmp_path, monkeypatch, HealthReadiness('ready', 'ready', 0),
        )
        populated = self._readiness(
            tmp_path, monkeypatch, HealthReadiness('ready', 'ready', 1),
        )
        assert empty.status == 'memory-ready'
        assert populated.status == 'ready'

    def test_human_health_wording_cannot_change_the_verdict(
        self, tmp_path, monkeypatch,
    ):
        typed = HealthReadiness('ready', 'ready', 7)
        monkeypatch.setattr(
            install, '_ensure_install_daemon',
            lambda **_kw: ('http://127.0.0.1:7424/mcp', None),
        )
        monkeypatch.setattr(
            install,
            '_probe_mcp_readiness',
            lambda _url: _probe(
                typed,
                health_text='completely different wording, no labels at all',
            ),
        )

        verdict = install._verify_install_readiness(_opts(tmp_path), _results())

        assert verdict.status == 'ready'
        assert '7 chunks' in verdict.detail


def _opts(tmp_path):
    return install.InstallOptions(
        skip=frozenset(),
        yes=True,
        refresh_templates=False,
        project_root=tmp_path,
        host=('detected',),
        scope=None,
    )


def _results():
    return [install.StepResult(name=name, status='ok') for name in install.STEP_NAMES]


# ------------------------------------------------------------------- census


HEALTH_PROSE_FIELDS = ('memory_path', 'index_status', 'chunk_count:', 'memories:')


def test_install_reads_no_health_prose_field_names():
    """A blanket `import re` ban would be wrong — `re` has other uses here.

    What must not come back is a reader keyed on the labels the health text
    happens to print, so the census names those labels instead.
    """
    offenders: dict[str, list[str]] = {}
    for path in INSTALL_SRC.rglob('*.py'):
        text = path.read_text(encoding='utf-8', errors='replace')
        found = sorted(field for field in HEALTH_PROSE_FIELDS if field in text)
        if found:
            offenders[path.name] = found
    assert offenders == {}, (
        'install reads health prose again; readiness must come from the '
        f'daecore/health-readiness metadata block: {offenders}'
    )


def test_install_never_matches_against_the_health_text():
    """`health_text` may only be quoted back, never parsed."""
    pattern = re.compile(r'(?:re\.\w+|search|match|findall)\([^)]*health_text')
    offenders = [
        path.name for path in INSTALL_SRC.rglob('*.py')
        if pattern.search(path.read_text(encoding='utf-8', errors='replace'))
    ]
    assert offenders == [], (
        f'install parses the human health text again: {offenders}'
    )
