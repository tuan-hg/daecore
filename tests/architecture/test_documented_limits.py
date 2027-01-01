"""The limits the guides and the reply-contract reference state match the code that enforces them."""
from datetime import timedelta
from importlib.metadata import metadata
from pathlib import Path

import pytest

from daecore.backup.checkpoint.contracts import (
    IMPORT_UNDO_AGE,
    MANAGED_MIN_INTERVAL,
    MAX_MANAGED_CHECKPOINTS,
    UNRESTORABLE_COPY_AGE,
)
from daecore.config import SETTINGS_CATALOGUE
from daecore.daemon.attachments import FINAL_DETACH_GRACE_SEC
from daecore.document_extraction.limits import DOCUMENTS_PER_WORKER, WORKER_BYTES, WORKER_SECONDS
from daecore.documents.replaced_words import COMPARED_CHARS
from daecore.filesystem_walk import MAX_TRAVERSAL_DIRECTORIES, MAX_TRAVERSAL_FILES
from daecore.inference.sequence_budget import RETRIEVAL_PASSAGE_TOTAL_TOKENS
from daecore.memory.citation_upkeep import REPAIR_PATH_BYTES
from daecore.memory.forget import FORGET_DELAY
from daecore.memory.native_providers import NATIVE_MEMORY_PROVIDERS
from daecore.memory.records.contracts import ANNOTATIONS_CAP, CORRECTION_REASON_MAX
from daecore.model_ids import EMBEDDING_DIMENSION
from daecore.relay_support.protocol import MAX_INFLIGHT_REQUESTS, TOOL_TIMEOUT_SEC
from daecore.relay_support.windows_images import WINDOWS_CONNECTION
from daecore.retrieval.channel_fusion import LANE_DEPTH, RERANK_MAX
from daecore.retrieval.context_composer import (
    RESPONSE_BUDGET_BYTES,
    TAIL_EXCERPT_BYTES,
    WHOLE_RANKS,
)
from daecore.retrieval.dense import coarse_head
from daecore.retrieval.file_ingest import CRASHES_TO_LEAVE_OUT, FIRST_RETRY, LONGEST_RETRY
from daecore.retrieval.lexical import MAX_TERMS, RANK_DEPTH
from daecore.retrieval.prefix_selection import (
    AUTOMATIC_EXTRA,
    EXTENSION_FLOOR,
    FALLBACK_RESULTS,
    MAX_ADJACENT_DROP,
    MAX_SELECTED,
    MIN_RESULT_USEFULNESS,
    OPTIONAL_EXTRA,
    UNCONFIRMED_RESULTS,
)
from daecore.retrieval.reranking import PARTIAL_RERANK_CANDIDATES
from daecore.retrieval.searcher import DENSE_RANK_DEPTH
from daecore.retrieval.sweep import SWEEP_INTERVAL
from daecore.server.application import MCP_INSTRUCTIONS_MAX_BYTES
from daecore.server.health_report.queues import QUEUE_SHOWN
from daecore.server.next_calls import NEXT_LIMIT
from daecore.server.packet_contracts import ACTIVITY_BUDGET_BYTES, NEIGHBOR_EXCERPT_BYTES
from daecore.server.rate_limit import CALLS_PER_MINUTE
from daecore.server.reads.link_upkeep import SUMMARY_ITEMS
from daecore.server.reads.recent_context import ACTIVITY_LIMIT, NEWER_LIMIT
from daecore.server.reads.write_reply import RELATED_MIN_COSINE, RELATED_SECONDS, RELATED_SHOWN
from daecore.setup.hosts import HOST_INTEGRATIONS
from daecore.storage.index.hygiene_review import UNIT_FILE_CAP
from daecore.windows_processes import _WORKERS

GUIDES = Path(__file__).resolve().parents[2] / 'docs/architecture'
THRESHOLD = f'{MIN_RESULT_USEFULNESS:.0%}'
DECODER_MIB = WORKER_BYTES // 2**20


def _spelled(number: int) -> str:
    return {2: 'two', 3: 'three', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 10: 'ten', 20: 'twenty'}.get(number, str(number))


def _minutes(interval) -> str:
    return f'{interval.total_seconds() / 60:.0f} minutes'


@pytest.mark.parametrize(('guide', 'statement'), [
    ('../backup.md', f'at most every {_spelled(MANAGED_MIN_INTERVAL // timedelta(hours=1))} hours'),
    ('../backup.md', f'Daecore keeps {_spelled(MAX_MANAGED_CHECKPOINTS)} automatic backups'),
    ('../backup.md', f'for {_spelled(UNRESTORABLE_COPY_AGE.days)} days after an update changed the storage format'),
    ('../backup.md', f'before your latest import also stays for {_spelled(IMPORT_UNDO_AGE.days)} days'),
    ('../moving.md', f'latest import stays for {_spelled(IMPORT_UNDO_AGE.days)} days'),
    ('../troubleshooting.md', f'only the first {PARTIAL_RERANK_CANDIDATES} of {RERANK_MAX} candidates'),
    ('../questions.md', f'Instructions from the connection | At most {MCP_INSTRUCTIONS_MAX_BYTES:,} bytes'),
    ('../questions.md', f'One `recall` reply | At most {RESPONSE_BUDGET_BYTES:,} bytes'),
    ('../questions.md', f'a wait of {FORGET_DELAY // timedelta(hours=1)} hours in which you can undo'),
    ('../programs.md', f'It needs Python {metadata("mcp")["Requires-Python"].removeprefix(">=")} or later'),
    ('../programs.md', f'A call has {TOOL_TIMEOUT_SEC:.0f} seconds, including any wait'),
    ('../programs.md', f'Daecore runs {_spelled(MAX_INFLIGHT_REQUESTS)} calls at a time'),
    ('../programs.md', f'can call `recall`, and each tool that changes memory, {CALLS_PER_MINUTE} times a minute'),
    ('storage.md', f'before the newest import stays for {_spelled(IMPORT_UNDO_AGE.days)} days'),
    ('storage.md', f'share {_spelled(MAX_MANAGED_CHECKPOINTS)} places'),
    ('storage.md', f'The newest of them stays for {_spelled(UNRESTORABLE_COPY_AGE.days)} days'),
    ('README.md', f'stops {FINAL_DETACH_GRACE_SEC:.0f} seconds after its last connection ends'),
    ('README.md', f'a {DECODER_MIB} MiB memory limit'),
    ('memory.md', f'{RETRIEVAL_PASSAGE_TOTAL_TOKENS:,} tokens with the default model'),
    ('memory.md', f'holds at most {CORRECTION_REASON_MAX} characters'),
    ('memory.md', f'lists up to {_spelled(RELATED_SHOWN)} saved memories that are similar, with a cosine '
                  f'similarity of at least {RELATED_MIN_COSINE:.2f}'),
    ('memory.md', f'takes at most {_spelled(int(RELATED_SECONDS))} seconds'),
    ('../reference/mcp-results.md', f'Items 1 to {WHOLE_RANKS} arrive whole when they fit; items {WHOLE_RANKS + 1} to '
                                    f'{MAX_SELECTED} are excerpts of about {TAIL_EXCERPT_BYTES} bytes'),
    ('../reference/mcp-results.md', f'from rank {MAX_SELECTED + 1} in pages of up to {_spelled(MAX_SELECTED)} excerpts'),
    ('../reference/mcp-results.md', f'One optional page of up to {_spelled(OPTIONAL_EXTRA)} lower-confidence matches'),
    ('../reference/mcp-results.md', f'A page ends at {_spelled(ACTIVITY_LIMIT)} entries or {ACTIVITY_BUDGET_BYTES:,} bytes'),
    ('../reference/mcp-results.md', f'Changes made since the first page, up to {NEWER_LIMIT}'),
    ('../reference/mcp-results.md', f'end with `next`: up to {_spelled(NEXT_LIMIT)} calls'),
    ('../reference/mcp-results.md', f'Up to {_spelled(SUMMARY_ITEMS)} citations and written links of the new memory'),
    ('../reference/mcp-results.md', f'Up to {_spelled(RELATED_SHOWN)} saved memories on the same subject, each with its '
                                    f'similarity, dates and first {NEIGHBOR_EXCERPT_BYTES} bytes'),
    ('../reference/mcp-results.md', f'`next` after a {({4: "fourth"})[ANNOTATIONS_CAP]} note'),
    ('../reference/mcp-results.md', f'each at most {COMPARED_CHARS} characters around the difference'),
    ('../reference/mcp-results.md', f'cuts a path longer than {REPAIR_PATH_BYTES} bytes'),
    ('../reference/mcp-results.md', f'previews {_spelled(QUEUE_SHOWN)} memories per requested queue'),
    ('documents.md', f'A walk accepts at most {MAX_TRAVERSAL_FILES:,} files and {MAX_TRAVERSAL_DIRECTORIES:,} folders'),
    ('documents.md', f'one decoder reads up to {DOCUMENTS_PER_WORKER} PDF'),
    ('documents.md', f'Each request has a {WORKER_SECONDS:.0f}-second deadline, and the decoder has a '
                     f'{DECODER_MIB} MiB allocation limit'),
    ('documents.md', f'waits that double from {_minutes(FIRST_RETRY)} up to '
                     f"{'a day' if LONGEST_RETRY.total_seconds() == 86_400 else LONGEST_RETRY}"),
    ('documents.md', f'{_spelled(CRASHES_TO_LEAVE_OUT)} crashes of fresh decoders'),
    ('documents.md', f'and every {_minutes(SWEEP_INTERVAL)} or a hundred times as long as the last sweep took'),
    ('discovery.md', f'A unit in more than {UNIT_FILE_CAP} files cannot nominate a pair'),
    ('chunking.md', f'the limit is {RETRIEVAL_PASSAGE_TOTAL_TOKENS:,} tokens'),
    ('search.md', f"one bit for each of its embedding's {EMBEDDING_DIMENSION} dimensions"),
    ('search.md', f'A code takes {EMBEDDING_DIMENSION // 8} bytes'),
    ('search.md', f'a shortlist: {coarse_head(249_999):,} while fewer than 250,000 texts are eligible, '
                  f'{coarse_head(2_499_999):,} below 2.5 million, {coarse_head(24_999_999):,} below 25 million '
                  f'and {coarse_head(25_000_000):,} beyond'),
    ('search.md', f'its best {LANE_DEPTH} texts for each form'),
    ('search.md', f'its first {MAX_TERMS} distinct words'),
    ('search.md', f'Fusion keeps at most {RERANK_MAX} texts'),
    ('search.md', f'The first {PARTIAL_RERANK_CANDIDATES} texts of the shared order take the first '
                  f'{PARTIAL_RERANK_CANDIDATES} places. 2. The other {RERANK_MAX - PARTIAL_RERANK_CANDIDATES} places'),
    ('search.md', f'to the {RANK_DEPTH:,}th by words and the {DENSE_RANK_DEPTH}th by meaning'),
    ('search.md', f'until one falls below {THRESHOLD}, within a ceiling of {MAX_SELECTED}'),
    ('search.md', f'The leading results at {THRESHOLD} or higher, up to {MAX_SELECTED}'),
    ('search.md', f'Fewer than {_spelled(FALLBACK_RESULTS)} clear {THRESHOLD}'),
    ('search.md', f'The first {_spelled(FALLBACK_RESULTS)}, with the weaker ones'),
    ('search.md', f'Fewer than {_spelled(FALLBACK_RESULTS)} candidates exist'),
    ('search.md', f'Up to {_spelled(UNCONFIRMED_RESULTS)} results in the existing order'),
    ('search.md', f'Up to {_spelled(FALLBACK_RESULTS)}, marked unconfirmed'),
    ('search.md', f'The minimum of {_spelled(FALLBACK_RESULTS)} keeps a reply'),
    ('search.md', f'the ceiling of {MAX_SELECTED} limits context size'),
    ('search.md', f'The {THRESHOLD} figure is a selection threshold'),
    ('search.md', f'must score at least {EXTENSION_FLOOR:.0%} and drop by at most '
                  f'{MAX_ADJACENT_DROP * 100:g} percentage points'),
    ('search.md', f'first reply includes up to {AUTOMATIC_EXTRA} close matches'),
    ('search.md', f'can offer up to {OPTIONAL_EXTRA} more on request'),
])
def test_guide_states_the_limit_in_force(guide, statement):
    assert statement in ' '.join((GUIDES / guide).read_text(encoding='utf-8').split())


def test_a_fixed_result_count_stays_within_the_selectors_own_bounds():
    """Settings load below search, so the range is written in both places and must agree."""
    (setting,) = [entry for entry in SETTINGS_CATALOGUE if entry.key == 'search.results']
    assert (setting.minimum, setting.maximum) == (FALLBACK_RESULTS, MAX_SELECTED)


def test_the_overview_names_every_source_of_agent_memory():
    text = ' '.join((GUIDES / '../how-daecore-works.md').read_text(encoding='utf-8').split())
    names = ' and '.join(provider.display_name for provider in NATIVE_MEMORY_PROVIDERS)
    assert f'A synced copy of the notes that {names} keep for themselves' in text


def test_the_questions_page_names_every_supported_agent_and_windows_process():
    text = ' '.join((GUIDES / '../questions.md').read_text(encoding='utf-8').split())
    agents = [entry.title for entry in HOST_INTEGRATIONS]
    assert [name for name in agents if name not in text] == []
    assert [name for name in (*_WORKERS.values(), WINDOWS_CONNECTION) if f'**{name}**' not in text] == []
