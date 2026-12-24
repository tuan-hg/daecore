"""Agent-memory imports pack every file through import mode under the active tokenizers."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import ByteLevel, Whitespace
from tokenizers.processors import TemplateProcessing

from daecore import input_budget
from daecore.chunking.counter import CompositeTotalTokenCounter
from daecore.inference import passage_geometry
from daecore.inference.model import registry
from daecore.inference.roles import lora_reranker, reranker_files
from daecore.inference.sequence_budget import (
    RETRIEVAL_PASSAGE_TOTAL_TOKENS,
    RerankSequenceProfile,
    content_tokenizer_fingerprint,
)
from daecore.memory.consent import consent_state
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES
from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY
from daecore.memory.store import MemoryStore
from tests._helpers.native_import import (
    _file_version,
    _grant_consent,
    _reconciliation,
    _wire_home,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture(autouse=True)
def _offline_passage_geometry():
    """These tests stage real tokenizer JSON files and exercise real passage_geometry_for_config."""


def _whitespace_tokenizer(extra_vocab: dict[str, int] | None = None, *, template: bool = False) -> Tokenizer:
    vocab = {'[UNK]': 0, '[CLS]': 1, '[SEP]': 2, **(extra_vocab or {})}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    if template:
        tokenizer.post_processor = TemplateProcessing(
            single='[CLS] $A [SEP]',
            special_tokens=[('[CLS]', 1), ('[SEP]', 2)],
        )
    return tokenizer


def _byte_tokenizer(*, template: bool = True) -> Tokenizer:
    alphabet = list(ByteLevel.alphabet())
    vocab = {'[CLS]': 0, '[SEP]': 1, **{ch: i + 2 for i, ch in enumerate(alphabet)}}
    tokenizer = Tokenizer(BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    if template:
        tokenizer.post_processor = TemplateProcessing(
            single='[CLS] $A [SEP]',
            special_tokens=[('[CLS]', 0), ('[SEP]', 1)],
        )
    return tokenizer


def _whole_input_tokenizer() -> Tokenizer:
    """Count any whole text as one token (plus template) to reach the stored byte ceiling."""
    tokenizer = Tokenizer(WordLevel(vocab={'[UNK]': 0, '[CLS]': 1, '[SEP]': 2}, unk_token='[UNK]'))
    tokenizer.post_processor = TemplateProcessing(
        single='[CLS] $A [SEP]',
        special_tokens=[('[CLS]', 1), ('[SEP]', 2)],
    )
    return tokenizer


def _never_download(*_args, **_kwargs):
    raise AssertionError('an agent-memory import must never download or stage a model')


def _wire_tokenizers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    retrieval: Tokenizer,
    reranker: Tokenizer | None = None,
    passage_total_tokens: int = RETRIEVAL_PASSAGE_TOTAL_TOKENS,
) -> tuple[SimpleNamespace, CompositeTotalTokenCounter]:
    bundle = tmp_path / 'embedder-bundle'
    bundle.mkdir(exist_ok=True)
    retrieval_path = bundle / 'tokenizer.json'
    retrieval.save(str(retrieval_path))
    monkeypatch.setattr(passage_geometry, 'resolve_staged_embedder_bundle', lambda _model_id: bundle)
    monkeypatch.setattr(registry, 'register_embed_model', _never_download)

    files = {'retrieval': retrieval_path}
    reranker_model = 'unregistered/test-reranker'
    if reranker is not None:
        reranker_path = tmp_path / 'reranker-tokenizer.json'
        reranker.save(str(reranker_path))
        files['reranker'] = reranker_path
        reranker_model = 'test/registered-reranker'
        profile = RerankSequenceProfile(
            passage_total_tokens=passage_total_tokens,
            query_content_tokens=128,
            single_template_tokens=2,
            pair_template_tokens=3,
            query_overflow_action='bypass',
        )
        spec = SimpleNamespace(
            content_tokenizer_sha256=content_tokenizer_fingerprint(reranker_path),
            sequence_profile=profile,
            passage_geometry_identity=lambda: {'sha256': 'a' * 64},
        )
        monkeypatch.setitem(lora_reranker.RERANK_BUNDLE_SPECS, reranker_model, spec)
        monkeypatch.setattr(reranker_files, 'resolve_staged_reranker_tokenizer', lambda _model_id: reranker_path)
        monkeypatch.setattr(reranker_files, 'stage_reranker_tokenizer', _never_download)

    config = SimpleNamespace(
        repo_root=tmp_path / 'project',
        memory_root=tmp_path / 'home' / '.daecore' / 'memory',
        embedder_model='test/embedder',
        reranker_model=reranker_model,
    )
    return config, CompositeTotalTokenCounter.from_files(files)


def _snapshot(config: SimpleNamespace):
    with closing(MemoryStore(config)) as store:
        records = sorted(store.list_records(include_inactive=True), key=lambda r: r.id)
        by_id = {record.id: record.to_dict() for record in records}
        events = [event.to_dict() for event in store.database.list_events()]
        files = {
            key: store.database.read_imported_file(*key)
            for key in sorted(store.database.imported_file_keys())
        }
        return by_id, events, files


def test_only_matching_bytes_and_packing_rules_skip_parsing_after_reopen(tmp_path, monkeypatch):
    import os

    from daecore.chunking import import_packer
    from daecore.documents import import_markdown

    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    note = folder / 'MEMORY.md'
    note.write_bytes(b'## One\n\n' + b'x ' * 90 + b'\n\n## Two\n\nAlso here.\n')
    sources = discover_native_memory_sources(home)
    _grant_consent(*sources)
    observed = []
    for owner, name in ((import_markdown, 'read_import_markdown'), (import_packer, 'pack_import')):
        original = getattr(owner, name)

        def observe(*args, func=original, **kwargs):
            observed.append(func.__name__)
            return func(*args, **kwargs)

        monkeypatch.setattr(owner, name, observe)

    def configure(limit, word='x'):
        return _wire_tokenizers(
            tmp_path, monkeypatch, retrieval=_whitespace_tokenizer(template=True),
            reranker=_whitespace_tokenizer({word: 3}, template=True), passage_total_tokens=limit,
        )[0]

    def sync(config, *, parse, **options):
        observed.clear()
        report = import_native_memory_sources(config, sources, **options)
        assert not report.errors and not report.skipped
        assert observed == (['read_import_markdown', 'pack_import'] if parse else [])
        return report

    config = configure(256)
    assert sync(config, parse=True).records_imported == 2
    before = _snapshot(config)
    assert sync(config, parse=False).skipped_unchanged == 2
    assert sync(config, parse=False, file=note).unchanged_replays == 1
    assert _snapshot(config) == before

    stamp = note.stat()
    note.write_bytes(note.read_bytes().replace(b'Also', b'Stay'))
    os.utime(note, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert sync(config, parse=True).records_updated == 1
    assert sync(config, parse=False).skipped_unchanged == 2
    config = configure(256, word='y')
    assert sync(config, parse=True).unchanged_replays == 1
    assert sync(config, parse=False).skipped_unchanged == 2
    config = configure(32, word='y')
    assert sync(config, parse=True).files_written == 1
    assert len(_snapshot(config)[0]) > 2


def test_imported_members_never_exceed_the_1024_token_limit(tmp_path, monkeypatch) -> None:
    """A section under the old 6,000-character ceiling but over 1,024 tokens is split under both active tokenizers."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    config, counter = _wire_tokenizers(
        tmp_path,
        monkeypatch,
        retrieval=_whitespace_tokenizer(template=True),
        reranker=_whitespace_tokenizer({'x': 3}, template=True),
        passage_total_tokens=RETRIEVAL_PASSAGE_TOTAL_TOKENS,
    )
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    # 3,000 bytes of short tokens: under the old 6,000-char cutter's ceiling,
    # so it emitted one ~1,500-token member; import mode must bound every member to <= 1,024 tokens.
    body = '## Compact facts\n\n' + ' '.join(['x'] * 1500) + '\n'
    assert len(body) < input_budget.MAX_SECTION_CHARS
    assert counter.count_total(body) > RETRIEVAL_PASSAGE_TOTAL_TOKENS
    note = memory / 'MEMORY.md'
    note.write_text(body, encoding='utf-8')

    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    report = import_native_memory_sources(config, [source])

    assert report.errors == []
    assert report.skipped == []
    with closing(MemoryStore(config)) as store:
        records = store.list_records(include_inactive=True)
    assert len(records) > 1
    assert all(counter.count_total(record.content) <= RETRIEVAL_PASSAGE_TOTAL_TOKENS for record in records)
    normalized = note.read_text(encoding='utf-8').encode('utf-8')
    version = _file_version(config, records[0])
    assert version is not None
    by_id = {record.id: record for record in records}
    for member in version.members:
        record = by_id[member.record_id]
        header_length = record.metadata.get(HEADER_LENGTH_KEY, 0)
        assert record.content[header_length:].encode('utf-8') == normalized[member.words_start:member.words_end]


def test_token_packing_refusal_keeps_previous_version_members_and_identifiers(tmp_path, monkeypatch) -> None:
    """When no advancing prefix fits the active token limit, the previously accepted version and IDs stay intact."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    config, _ = _wire_tokenizers(
        tmp_path,
        monkeypatch,
        retrieval=_byte_tokenizer(template=True),
        reranker=_byte_tokenizer(template=True),
        # Template costs 2 tokens; a 4-byte emoji costs 4 + 2 = 6 > 5 tokens and cannot advance.
        passage_total_tokens=5,
    )
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    note = memory / 'MEMORY.md'
    note.write_text('## A\n\na\n\n## B\n\nb\n', encoding='utf-8')

    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    first = import_native_memory_sources(config, [source], reconciliation=_reconciliation(0))
    assert first.records_imported == 2 and first.errors == [] and first.skipped == []
    before_records, before_events, before_files = _snapshot(config)
    [(file_key, before_version)] = list(before_files.items())
    prior_member_ids = [member.record_id for member in before_version.members]
    assert len(prior_member_ids) == 2

    # First section still fits, second holds a 4-byte character that cannot fit even alone.
    note.write_text('## A\n\na\n\n## B\n\n🦊\n', encoding='utf-8')
    refused = import_native_memory_sources(
        config,
        [discover_native_memory_sources(fake_home)[0]],
        reconciliation=_reconciliation(1),
    )
    assert refused.errors == []
    assert [item.path for item in refused.skipped] == [note.resolve()]
    assert refused.files_written == 0
    assert refused.records_imported == 0
    assert refused.records_updated == 0
    assert refused.records_withdrawn == 0
    assert refused.records_pending_removal == 0
    assert consent_state()[source.consent_key]['lifecycle'] == 'current'

    # A second reconciliation epoch still keeps the accepted version and member IDs.
    again = import_native_memory_sources(
        config,
        [discover_native_memory_sources(fake_home)[0]],
        reconciliation=_reconciliation(2),
    )
    assert again.errors == []
    assert [item.path for item in again.skipped] == [note.resolve()]
    assert again.records_withdrawn == 0
    after_records, after_events, after_files = _snapshot(config)
    assert after_records == before_records
    assert after_events == before_events
    assert after_files == before_files
    assert [member.record_id for member in after_files[file_key].members] == prior_member_ids


def test_an_unprepared_model_stops_the_import_instead_of_failing_each_file(tmp_path, monkeypatch) -> None:
    """Passage geometry belongs to the operation: a model not yet prepared stops the pass, downloads nothing,
    and no file records an error."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    config, _ = _wire_tokenizers(tmp_path, monkeypatch, retrieval=_whitespace_tokenizer({'a': 3, 'b': 4}))
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    note = memory / 'MEMORY.md'
    note.write_text('## A\n\na\n', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    first = import_native_memory_sources(config, [source], reconciliation=_reconciliation(0))
    assert first.records_imported == 1 and first.errors == []
    before = _snapshot(config)

    monkeypatch.setattr(passage_geometry, 'resolve_staged_embedder_bundle', lambda _model_id: None)
    note.write_text('## A\n\na b\n', encoding='utf-8')
    with pytest.raises(passage_geometry.PassageGeometryError, match='not prepared'):
        import_native_memory_sources(
            config,
            [discover_native_memory_sources(fake_home)[0]],
            reconciliation=_reconciliation(1),
        )
    assert _snapshot(config) == before


def test_member_byte_limit_refusal_keeps_previous_version_members_and_identifiers(tmp_path, monkeypatch) -> None:
    """A member that fits tokens but exceeds the stored byte ceiling refuses the whole file and keeps prior IDs."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    config, _ = _wire_tokenizers(
        tmp_path,
        monkeypatch,
        retrieval=_whole_input_tokenizer(),
        reranker=_whole_input_tokenizer(),
        passage_total_tokens=RETRIEVAL_PASSAGE_TOTAL_TOKENS,
    )
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    note = memory / 'MEMORY.md'
    note.write_text('# First\n\nKeep me.\n\n# Second\n\nKeep me too.\n', encoding='utf-8')

    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    first = import_native_memory_sources(config, [source], reconciliation=_reconciliation(0))
    assert first.records_imported == 2 and first.errors == [] and first.skipped == []
    before_records, before_events, before_files = _snapshot(config)
    [(file_key, before_version)] = list(before_files.items())
    prior_member_ids = [member.record_id for member in before_version.members]

    # Section 2 fits the token limit (whole input = 1 token) but exceeds MAX_MEMORY_CONTENT_BYTES.
    oversize_section = 'é' * (MAX_MEMORY_CONTENT_BYTES // 2 + 1)
    note.write_text(f'# First\n\nStill valid.\n\n# Second\n\n{oversize_section}\n', encoding='utf-8')
    refused = import_native_memory_sources(
        config,
        [discover_native_memory_sources(fake_home)[0]],
        reconciliation=_reconciliation(1),
    )
    assert refused.errors == []
    assert len(refused.skipped) == 1
    assert refused.skipped[0].path == note.resolve()
    assert 'byte' in refused.skipped[0].reason
    assert refused.files_written == 0
    assert refused.records_withdrawn == 0
    assert consent_state()[source.consent_key]['lifecycle'] == 'current'

    after_records, after_events, after_files = _snapshot(config)
    assert after_records == before_records
    assert after_events == before_events
    assert after_files == before_files
    assert [member.record_id for member in after_files[file_key].members] == prior_member_ids


def test_packing_time_limit_refusal_keeps_previous_version_and_retries(tmp_path, monkeypatch) -> None:
    """An expired packing deadline is reported as a retryable error while keeping prior members and IDs."""
    from daecore.documents import import_markdown

    fake_home = _wire_home(monkeypatch, tmp_path)
    config, _ = _wire_tokenizers(
        tmp_path,
        monkeypatch,
        retrieval=_whitespace_tokenizer(template=True),
        reranker=_whitespace_tokenizer(template=True),
        passage_total_tokens=RETRIEVAL_PASSAGE_TOTAL_TOKENS,
    )
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    note = memory / 'MEMORY.md'
    note.write_text('# First\n\nOriginal one.\n\n# Second\n\nOriginal two.\n', encoding='utf-8')

    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    first = import_native_memory_sources(config, [source], reconciliation=_reconciliation(0))
    assert first.records_imported == 2
    before_records, before_events, before_files = _snapshot(config)

    note.write_text('# First\n\nUpdated one.\n\n# Second\n\nUpdated two.\n', encoding='utf-8')
    real_read = import_markdown.read_import_markdown

    with monkeypatch.context() as patch:
        def read_then_expire(*args, **kwargs):
            doc = real_read(*args, **kwargs)
            patch.setattr(input_budget, 'PARSE_SECONDS', -1.0)
            return doc

        patch.setattr(import_markdown, 'read_import_markdown', read_then_expire)
        timed = import_native_memory_sources(
            config,
            [discover_native_memory_sources(fake_home)[0]],
            reconciliation=_reconciliation(1),
        )
    assert timed.skipped == []
    assert len(timed.errors) == 1 and 'time limit' in timed.errors[0]
    assert timed.files_written == 0
    assert timed.records_withdrawn == 0
    after_records, after_events, after_files = _snapshot(config)
    assert after_records == before_records
    assert after_events == before_events
    assert after_files == before_files

    recovered = import_native_memory_sources(
        config,
        [discover_native_memory_sources(fake_home)[0]],
        reconciliation=_reconciliation(2),
    )
    assert recovered.errors == [] and recovered.skipped == []
    assert recovered.records_updated == 2 and recovered.files_written == 1
