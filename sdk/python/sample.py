"""Test the types with mypy. The lines marked `type: ignore` contain mistakes, and mypy fails if it does not find them."""
from __future__ import annotations

from daecore_sdk import Daecore, DaecoreError, connection
from daecore_sdk.tools import BrowseQuery, RecallReply, Where


def titles(reply: RecallReply) -> list[str]:
    return [item['content'] for item in reply['items'] if 'content' in item]


def main() -> None:
    where: Where = {'contains': 'release', 'created_by': {'model': None}}
    query: BrowseQuery = {'where': where, 'order': 'newest_first'}
    with Daecore('sample', timeout=60) as memory:
        print(titles(memory.recall('Why did we choose SQLite?')))
        for page in memory.pages(memory.browse, query=query):
            print(page['count'])
        try:
            saved = memory.remember('The nightly report runs at 06:00.', model=None)
            print(saved['outcome'])
        except DaecoreError as error:
            print(error.code if error.unconfirmed else error.action)
        memory.recall('x')['itmes']  # type: ignore[typeddict-item]
        memory.recall('x', workspace='all')  # type: ignore[call-arg]
        memory.remember('x')  # type: ignore[call-arg]
        memory.browse(query={'were': {}})  # type: ignore[arg-type]
        memory.pages(memory.browse, quer=query)  # type: ignore[call-arg]
    print(connection()['command'])
