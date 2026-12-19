"""Keywords as an earlier version split them, for tests of an index that version left."""
from __future__ import annotations

from contextlib import closing, contextmanager

import pytest

from daecore.storage.index import connections, lexical, metadata


@contextmanager
def earlier_word_rule():
    """Split text as versions before the pairs did: a whole run of Chinese or Japanese characters is one word."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lexical, 'WORD_RULE', 'unicode61')
        patch.setattr(lexical, 'index_tokens', lambda words, text: words.tokens(text))
        yield


def forget_word_rule(path) -> None:
    """Leave an index without the name of its word rule, as the versions before that name did."""
    with closing(connections.open_db(path)) as conn:
        metadata.delete_meta(conn, lexical.WORD_RULE_META)
        conn.commit()


def held_and_wanted_words(path) -> tuple[dict[str, int], dict[str, int]]:
    """The keywords a generation holds, and those its stored texts give when the running version splits them, each
    with the number of texts that hold it."""
    from collections import Counter

    from daecore.storage.index.payloads import read_texts

    with closing(connections.open_db(path)) as conn:
        words = lexical.tokenizer(conn)
        texts = read_texts(conn, [row[0] for row in conn.execute('SELECT text_sha256 FROM search_atoms')])
        wanted = Counter(word for text in texts for word in {part for part, _, _ in lexical.index_tokens(words, text)})
        return {str(row[0]): row[1] for row in conn.execute('SELECT term, documents FROM lexical_terms')}, dict(wanted)
