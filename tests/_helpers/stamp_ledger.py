"""Read back classifier stamps through the store's admitted metadata snapshot."""
import json


def read_stamps(database):
    with database.metadata_snapshot() as conn:
        return [json.loads(row[0]) for row in conn.execute('SELECT payload FROM stamp_ledger ORDER BY seq')]
