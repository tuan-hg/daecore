"""Frozen schema-11 layout used by supported predecessor transition tests."""
import hashlib
import json

from daecore.sqlite_identity import sql_contract_tokens

SCHEMA_11_CATALOG = '337b1fe6092b01090578856c7746e1844d10c79f65034a6adf09c4da8b1cc89c'


def catalog_digest(conn):
    rows = [(kind, name, sql_contract_tokens(sql or '')) for kind, name, sql in conn.execute(
        "SELECT type,name,sql FROM sqlite_master WHERE name!='sqlite_sequence' ORDER BY name"
    )]
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def make_schema_11(conn):
    """Independent SQL fixture construction; never call the reverse converter."""
    for name in ('records_fts_insert', 'records_fts_delete', 'records_fts_update',
                 'records_query_state_update', 'events_activity_delete'):
        conn.execute(f'DROP TRIGGER {name}')
    for name in ('records_fts', 'record_queries', 'event_activity'):
        conn.execute(f'DROP TABLE {name}')
    conn.execute("UPDATE daecore_meta SET value='11' WHERE key='encrypted_schema_version'")
    conn.commit()
    assert catalog_digest(conn) == SCHEMA_11_CATALOG
