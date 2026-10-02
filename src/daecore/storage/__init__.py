"""Encrypted storage: the SQLCipher database layer, the retrieval index, and the
daemon-global metadata store.

``storage.database`` opens encrypted databases and guards where they may live;
``storage.index`` holds the retrieval index, one module per concern. The modules
here hold the metadata store and its schema, store integrity and assurance, and
recovery cleanup. The package re-exports nothing: callers import the module
that owns a name, and a test patches that owner's attribute.
"""
