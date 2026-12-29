"""The undo dependency check reads every text but parses only text that could name the memory."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.documents import links
from daecore.documents.links import written_links
from daecore.documents.text import normalize_document_text
from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind, parse_lookup
from daecore.memory import correction_dependencies as dependencies

TARGET = 'mem_' + '0123456789abcdef' * 4
SHORT = TARGET[:20]
OTHER = 'mem_' + 'f' * 64


def _parser_names_target(text):
    """Whether the written-link parser itself reads an ID naming TARGET, with no screen in front of it."""
    for link in written_links(normalize_document_text(text), markdown_text=True, id_mentions=True):
        try:
            parsed = parse_lookup(link.target)
        except EvidenceIdentityError:
            continue
        if parsed.kind is EvidenceKind.MEMORY and TARGET.startswith(parsed.text):
            return True
    return False


def _found(text):
    """The documents the dependency check finds naming TARGET in one Markdown text."""
    references = dependencies.source_dependencies([('unit', 'doc_1', 'markdown', 'digest', text)], deadline=None)
    return {entry[:3] for entry in references(TARGET)}


@pytest.mark.parametrize('text', [
    f'Use {SHORT} for the port decision.',
    f'[port]({SHORT.replace("_", "%5F")})',
    f'[port](%6D{SHORT[1:]})',
    f'[port]({SHORT.replace("_", "&#95;")})',
    f'[port]({SHORT.replace("_", "&#x5f;")})',
    f'[port]({SHORT.replace("_", "&lowbar;")})',
    f'[port]({SHORT.replace("_", chr(92) + "_")})',
    f'[port]({SHORT.replace("_", "&#37;5F")})',
    f'<a href="{SHORT.replace("_", "&#95;")}">port</a>',
    f'[port](./{SHORT.replace("_", "%5F")})',
    f'See [[{SHORT}]].',
])
def test_every_spelling_the_parser_reads_is_still_found(text):
    assert _parser_names_target(text), 'this spelling must name the memory for the case to test anything'
    assert _found(text) == {('document', 'unit', 'doc_1')}


def test_a_double_encoded_spelling_names_no_memory_either_way():
    text = f'[port]({SHORT.replace("_", "%255F")})'
    assert not _parser_names_target(text)
    assert _found(text) == set()


def test_text_that_cannot_spell_the_memory_is_not_parsed(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError('parsed text that cannot name the memory')

    monkeypatch.setattr(links, 'written_links', refuse)
    assert _found(f'A note about {OTHER[:20]}, 50% of [x](y) & more.') == set()


def test_documents_are_parsed_only_when_they_can_name_a_requested_memory(monkeypatch):
    texts = [
        ('unit-1', 'doc_1', 'markdown', 'digest-1', f'Depends on [port]({SHORT.replace("_", "%5F")}).'),
        ('unit-2', 'doc_2', 'markdown', 'digest-2', f'Depends on {OTHER[:20]}.'),
        ('unit-3', 'doc_3', 'text', 'digest-3', 'No memory is named here.'),
    ]
    parsed = []
    monkeypatch.setattr(links, 'written_links',
                        lambda text, **options: parsed.append(text) or written_links(text, **options))

    references = dependencies.source_dependencies(texts, deadline=None)

    assert parsed == []
    assert {entry[:3] for entry in references(TARGET)} == {('document', 'unit-1', 'doc_1')}
    assert {entry[:3] for entry in references(OTHER)} == {('document', 'unit-2', 'doc_2')}
    assert references(TARGET) and references('mem_' + 'e' * 64) == set()
    assert parsed == [texts[0][4], texts[1][4]]


def test_the_proof_stops_in_time_for_its_call_to_answer_and_has_no_clock_of_its_own(tmp_path):
    import time

    from daecore.request_deadline import REPLY_RESERVE, RequestDeadline, bind_deadline

    store = SimpleNamespace(correction_index_path=tmp_path / 'index.db', database=object())
    # Outside a call nothing limits the proof's time.
    with dependencies.dependency_scope(store) as (_references, deadline):
        assert deadline is None
    # Inside one, reading every source and the proof under the writer lock share the call's deadline, less the
    # time its reply takes.
    expected = time.monotonic() + 3600.0 - REPLY_RESERVE
    with bind_deadline(RequestDeadline(time.perf_counter(), 3600.0)):
        with dependencies.dependency_scope(store) as (_references, deadline):
            assert deadline == pytest.approx(expected, abs=REPLY_RESERVE / 2)
    with bind_deadline(RequestDeadline(time.perf_counter() - 3600.0, 3600.0)):
        with pytest.raises(dependencies.CorrectionIsolationError) as stopped, dependencies.dependency_scope(store):
            pytest.fail('a proof with no time left reached the writer lock')
    assert (stopped.value.code, stopped.value.retryable) == ('correction_isolation_unavailable', True)
