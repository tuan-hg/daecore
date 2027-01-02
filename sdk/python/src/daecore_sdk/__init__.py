"""Use Daecore's memory from Python."""
from ._client import Daecore
from ._entry import Entry, connection
from ._errors import DaecoreError
from ._version import __version__

__all__ = ['Daecore', 'DaecoreError', 'Entry', '__version__', 'connection']
