"""Give a memory store the layout of earlier versions, which keeps every empty page."""
from __future__ import annotations


def use_old_layout(store, *, empty_rows: int = 3000) -> None:
    """Rewrite ``store`` in the old layout, then leave what ``empty_rows`` deleted rows occupied."""
    conn = store.database._connection()
    conn.execute('PRAGMA auto_vacuum=NONE')
    conn.execute('VACUUM')
    with conn:
        conn.executemany('INSERT INTO name_alias_maps VALUES(?,?,?)',
                         (('0' * 64, f'{number:05}' + 'x' * 400, 'unused') for number in range(empty_rows)))
    with conn:
        conn.execute("DELETE FROM name_alias_maps WHERE alias_map=?", ('0' * 64,))


def pages(store):
    from daecore.sqlite_space import observe_pages

    return observe_pages(store.database._connection())
