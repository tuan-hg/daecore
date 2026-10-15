"""Progress cannot report success before model preparation has an outcome."""

import io
import sys
from types import SimpleNamespace

import pytest

from daecore.inference.model_preparation import RolePrepareOutcome
from daecore.inference.model_progress import model_preparation_observer
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND


@pytest.mark.parametrize('failure', [None, RuntimeError('interrupted preparation')])
def test_missing_preparation_outcome_never_renders_ready(capsys, failure):
    observer = model_preparation_observer(SimpleNamespace(reranker_model='unregistered'), rerun='daecore update')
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


@pytest.mark.parametrize('failure', [None, ValueError('model preparation failed'), KeyboardInterrupt()])
def test_final_output_failure_preserves_work_failure(monkeypatch, failure):
    class BrokenVerdict(io.StringIO):
        broken = False

        def write(self, text):
            if self.broken:
                raise OSError('terminal failed')
            return super().write(text)

    stream = BrokenVerdict()
    monkeypatch.setattr(sys, 'stdout', stream)
    observer = model_preparation_observer(SimpleNamespace(reranker_model='unregistered'), rerun='daecore update')
    expected = type(failure) if failure is not None else OSError
    with pytest.raises(expected) as result:
        with observer('reranker', 'ready detail') as report:
            report(RolePrepareOutcome('reranker', 'ready', 'model ready'))
            stream.broken = True
            if failure is not None:
                raise failure
    if failure is not None:
        assert result.value is failure
    else:
        assert str(result.value) == 'terminal failed'


def test_a_refused_folder_closes_its_row_with_the_path_and_fix(capsys):
    observer = model_preparation_observer(SimpleNamespace(embedder_model='unregistered'),
                                          rerun=MODEL_REPAIR_COMMAND)
    with observer('embedder', 'ready detail') as report:
        report(RolePrepareOutcome('embedder', 'failed', "Another account can change files in Daecore's model folder",
                                  'C:/models/managed', "remove other accounts' write access to that folder"))
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert 'C:/models/managed' in lines
    assert (f"fix: remove other accounts' write access to that folder, then run {MODEL_REPAIR_COMMAND}"
            in lines)
