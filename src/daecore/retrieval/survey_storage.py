"""Runtime surveys can spill private names to SQLCipher while install-time surveys stay in memory."""
from pathlib import Path
from secrets import token_bytes
from shutil import rmtree
from tempfile import mkdtemp

from daecore._survey_store import spill_surveys_with


def _encrypted_scratch(scope):
    from daecore_core import sqlcipher

    directory = Path(mkdtemp(prefix='daecore-survey-'))
    scope.callback(rmtree, directory)
    conn = sqlcipher.connect(str(directory / 'walk.db'), check_same_thread=False)
    scope.callback(conn.close)
    key = token_bytes(32).hex()
    conn.execute(f'''PRAGMA key = "x'{key}'"''')
    conn.execute('PRAGMA journal_mode=OFF')
    conn.execute('PRAGMA temp_store=MEMORY')
    return conn


def runtime_survey_storage():
    """Give this runtime walk encrypted storage when either a listing or its evidence outgrows memory."""
    return spill_surveys_with(_encrypted_scratch)
