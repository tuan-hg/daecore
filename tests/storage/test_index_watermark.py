"""An index's freshness stamps: the instant it was written, and a nonce that marks each rewrite."""
import sqlite3

from daecore.storage.index import metadata


def test_a_watermark_stamps_its_instant_and_marks_the_index_rewritten():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    watermark = metadata.IndexWatermark(1_700_000_000, 1_700_000_000.25)

    watermark.stamp(conn)
    first_nonce = metadata.get_meta(conn, 'rebuild_nonce')
    watermark.stamp(conn)

    assert metadata.get_meta(conn, 'indexed_at') == '1700000000'
    assert metadata.get_meta(conn, 'indexed_at_micro') == '1700000000.25'
    assert first_nonce
    assert metadata.get_meta(conn, 'rebuild_nonce') != first_nonce
