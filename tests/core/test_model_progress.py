"""Progress cannot report success before model preparation has an outcome."""

from types import SimpleNamespace

import pytest

from daecore.inference.model_preparation import RolePrepareOutcome
from daecore.inference.model_progress import model_preparation_observer


@pytest.mark.parametrize('failure', [None, RuntimeError('interrupted preparation')])
def test_missing_preparation_outcome_never_renders_ready(capsys, failure):
    observer = model_preparation_observer(SimpleNamespace(reranker_model='unregistered'))
    if failure is None:
        with observer('reranker', 'ready detail'):
            pass
    else:
        with pytest.raises(RuntimeError, match='interrupted preparation'):
            with observer('reranker', 'ready detail') as report:
                report(RolePrepareOutcome('reranker', 'ready', 'stale outcome'))
                raise failure
    output = capsys.readouterr().out
    assert 'preparation did not complete' in output
    assert 'ready detail' not in output
    assert 'stale outcome' not in output
