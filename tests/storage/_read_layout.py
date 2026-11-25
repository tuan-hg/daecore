"""Real auxiliary tables for fixtures that intentionally damage chunk layout."""


def initialize_auxiliary_tables(conn, *, retain_payloads=True):
    from daecore.storage.index.document_schema import init_document_schema
    from daecore.storage.index.file_ledger import init_file_ledger
    from daecore.storage.index.name_inventory import init_name_inventory
    from daecore.storage.index.payloads import initialize_retention
    from daecore.storage.index.search_atoms import init_search_schema

    init_search_schema(conn)
    init_document_schema(conn)
    init_name_inventory(conn)
    init_file_ledger(conn)
    if retain_payloads:
        initialize_retention(conn)
