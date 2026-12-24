"""Daecore alone reports a model download: the real hub library against a local host, and what a listener hears."""
from __future__ import annotations

import contextvars
import functools
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

from daecore.inference.model import hub_transfer
from daecore.inference.model.assets import ArtifactFile
from daecore.inference.model.hub_transfer import (
    CONNECTING,
    NO_CONNECTION,
    SERVER_BUSY,
    HubUnreachable,
    Transfer,
    observe_transfers,
)
from daecore.subprocesses import no_window_kwargs
from tests._helpers.model_host import BODY, FILE, REPO, REVISION, model_host

ITEM = ArtifactFile(FILE, FILE, hashlib.sha256(BODY).hexdigest(), len(BODY))
LIBRARY_DOWNLOAD = huggingface_hub.hf_hub_download


@pytest.fixture
def host(monkeypatch):
    """The real library, sent to a local host. Its waits between tries take no time."""
    clock = SimpleNamespace(**{**vars(time), 'sleep': lambda _seconds: None})
    monkeypatch.setattr('huggingface_hub.utils._http.time', clock)
    monkeypatch.setattr('huggingface_hub.file_download.time', clock)
    monkeypatch.setattr(hub_transfer, '_PAUSE_SECONDS', 0.0)
    with model_host() as server:
        monkeypatch.setattr(huggingface_hub, 'hf_hub_download', functools.partial(LIBRARY_DOWNLOAD, endpoint=server.url))
        yield server


def _fetch(folder: Path, heard: list, *, transfer: Transfer | None = None) -> Path:
    with observe_transfers(heard.append):
        return (transfer or Transfer(len(BODY))).fetch(REPO, ITEM, revision=REVISION, folder=folder)


def _waits(heard: list) -> list[str]:
    """What held the download up, in order and each once."""
    return list(dict.fromkeys(state.waiting for state in heard if state.waiting))


def test_a_download_is_heard_as_it_grows_and_nothing_reaches_the_terminal(host, tmp_path, capfd):
    heard = []
    path = _fetch(tmp_path, heard)
    assert path.read_bytes() == BODY
    assert (heard[0].waiting, heard[0].done, heard[0].fetched) == (CONNECTING, 0, 0)
    counts = [state.done for state in heard]
    assert counts == sorted(counts) and len(set(counts)) == 4
    assert (heard[-1].done, heard[-1].fetched, heard[-1].total) == (len(BODY),) * 3
    assert capfd.readouterr() == ('', '')


def test_a_connection_that_drops_half_way_is_told_and_the_download_goes_on(host, tmp_path, capfd):
    host.drops = 1
    heard = []
    assert _fetch(tmp_path, heard).read_bytes() == BODY
    assert _waits(heard) == [CONNECTING, NO_CONNECTION]
    # The words stand beside what had arrived, and go when the next bytes come.
    dropped = next(state for state in heard if state.waiting == NO_CONNECTION)
    assert 0 < dropped.done < len(BODY) and not heard[-1].waiting
    assert capfd.readouterr() == ('', '')


def test_a_host_that_stays_busy_ends_in_one_sentence_with_its_error(host, tmp_path, capfd):
    host.status = 503
    heard = []
    with pytest.raises(HubUnreachable, match=r'^huggingface\.co is too busy \(error 503\)$') as failure:
        _fetch(tmp_path, heard)
    assert failure.value.remedy == 'wait a few minutes'
    assert _waits(heard) == [CONNECTING, SERVER_BUSY]
    assert capfd.readouterr() == ('', '')


def test_a_file_the_host_refuses_is_not_asked_for_again(host, tmp_path):
    host.status = 404
    with pytest.raises(HubUnreachable, match=r'^huggingface\.co refused the download \(error 404\)$') as failure:
        _fetch(tmp_path, [])
    assert not failure.value.remedy
    assert len(host.requests) == 1


def test_a_host_that_cannot_be_reached_is_told_once(host, tmp_path, monkeypatch, capfd):
    import httpx

    def refused(*_args, **_kwargs):
        raise httpx.ConnectError('[WinError 10061] No connection could be made')

    monkeypatch.setattr(httpx.Client, 'send', refused)
    heard = []
    with pytest.raises(HubUnreachable, match=r'^huggingface\.co could not be reached$') as failure:
        _fetch(tmp_path, heard)
    assert failure.value.remedy == 'check the internet connection'
    assert _waits(heard) == [CONNECTING, NO_CONNECTION]
    assert capfd.readouterr() == ('', '')


def test_a_device_set_to_offline_names_the_setting(host, tmp_path, monkeypatch):
    monkeypatch.setattr('huggingface_hub.constants.HF_HUB_OFFLINE', True)
    monkeypatch.setattr(hub_transfer, '_PAUSE_SECONDS', pytest.fail)
    with pytest.raises(HubUnreachable, match='HF_HUB_OFFLINE is set') as failure:
        _fetch(tmp_path, [])
    assert failure.value.remedy == 'unset HF_HUB_OFFLINE'
    assert host.requests == []


def test_a_fresh_process_stays_silent_and_asks_for_nothing_but_the_file(tmp_path):
    """The library sets up its log, and asks its server which agent program runs it, on the first use in a process."""
    script = (
        'import json, sys\n'
        'from pathlib import Path\n'
        'from daecore.inference.model.assets import ArtifactFile\n'
        'from daecore.inference.model.hub_transfer import Transfer\n'
        'repo, revision, folder, item = json.loads(sys.argv[1])\n'
        'Transfer(1).fetch(repo, ArtifactFile(*item), revision=revision, folder=Path(folder))\n'
    )
    asked = json.dumps([REPO, REVISION, str(tmp_path), [ITEM.source_path, ITEM.local_path, ITEM.local_sha256, ITEM.local_bytes]])
    environment = {name: value for name, value in os.environ.items() if not name.startswith('HF_')}
    with model_host() as server:
        server.drops = 1
        done = subprocess.run(
            [sys.executable, '-c', script, asked], capture_output=True, text=True, timeout=60, check=False,
            env={**environment, 'HF_ENDPOINT': server.url, 'HF_HOME': str(tmp_path / 'hub')}, **no_window_kwargs())
        requests = list(server.requests)
    assert (done.returncode, done.stdout, done.stderr) == (0, '', '')
    assert [request.partition(' ')[0] for request in requests] == ['HEAD', 'GET', 'GET']
    assert all(request.endswith(FILE) for request in requests)


# --- The library's faster route, whose client is compiled code ---------------------------------

def _progress(written: int, received: int) -> SimpleNamespace:
    return SimpleNamespace(total_bytes=100, total_bytes_completed=written, total_transfer_bytes_completed=received,
                           total_bytes_completion_rate=1.0, total_transfer_bytes_completion_rate=1.0)


def test_the_faster_route_counts_received_and_written_bytes_once(tmp_path, monkeypatch):
    """It reports from a thread of its own, first what it received and later what it wrote. A file can need fewer
    bytes than its size."""
    from huggingface_hub.utils._xet_progress_reporting import XetDownloadProgressReporter

    screen = contextvars.ContextVar('screen', default='another screen')
    screen.set("this command's screen")
    heard, screens = [], []

    def download(_repo, filename, *, tqdm_class, local_dir, **_options):
        with XetDownloadProgressReporter(reconstruction_desc='writing', total=100, log_level=0, tqdm_class=tqdm_class) as bar:
            def report():
                for written, received in ((0, 30), (10, 60), (55, 70), (100, 70)):
                    bar.update_progress(_progress(written, received))

            thread = threading.Thread(target=report)
            thread.start()
            thread.join()
        path = Path(local_dir) / filename
        path.write_bytes(b'x' * 100)
        return str(path)

    def listen(state):
        heard.append(state)
        screens.append(screen.get())

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    with observe_transfers(listen):
        Transfer(100).fetch(REPO, ArtifactFile(FILE, FILE, '0' * 64, 100), revision=REVISION, folder=tmp_path)
    assert list(dict.fromkeys(state.done for state in heard)) == [0, 30, 60, 70, 100]
    assert all(state.steady for state in heard if not state.waiting)
    assert set(screens) == {"this command's screen"}


def test_the_faster_route_names_a_lost_connection_too(tmp_path, monkeypatch):
    tries = []

    def download(*_args, **_options):
        tries.append(time.monotonic())
        raise RuntimeError('Task error: CAS Client Error: Request middleware error: error sending request for url (x)')

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    monkeypatch.setattr(hub_transfer, '_PAUSE_SECONDS', 0.0)
    with pytest.raises(HubUnreachable, match='could not be reached'):
        _fetch(tmp_path, [])
    assert len(tries) == 3
    # That client tries for over a minute by itself, so a long silence ends the download sooner.
    monkeypatch.setattr(hub_transfer, '_PATIENCE_SECONDS', -1.0)
    with pytest.raises(HubUnreachable):
        _fetch(tmp_path, [])
    assert len(tries) == 4


# --- What every route shares ---------------------------------------------------------------------

def test_an_older_library_draws_nothing_and_counts_whole_files(tmp_path, monkeypatch):
    def download(_repo, filename, *, revision, local_dir):
        assert huggingface_hub.utils.are_progress_bars_disabled()
        path = Path(local_dir) / filename
        path.write_bytes(BODY)
        return str(path)

    huggingface_hub.utils.enable_progress_bars()
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    heard = []
    _fetch(tmp_path, heard)
    assert [(state.done, state.waiting) for state in heard] == [(0, CONNECTING), (len(BODY), '')]


def test_a_file_that_is_here_counts_as_done_but_not_as_downloaded(host, tmp_path):
    heard = []
    with observe_transfers(heard.append):
        transfer = Transfer(len(BODY) + 50)
        transfer.have(50)
        assert heard == []  # Nothing is downloading yet.
    _fetch(tmp_path, heard, transfer=transfer)
    assert (heard[0].done, heard[0].fetched) == (50, 0)
    assert (heard[-1].done, heard[-1].total, heard[-1].fetched) == (len(BODY) + 50, len(BODY) + 50, len(BODY))


def test_a_listener_that_fails_never_stops_the_download(host, tmp_path):
    def broken(_state):
        raise OSError('the terminal is gone')

    with observe_transfers(broken):
        assert Transfer(len(BODY)).fetch(REPO, ITEM, revision=REVISION, folder=tmp_path).stat().st_size == len(BODY)


def test_an_error_that_is_not_the_connection_stays_as_it_is(tmp_path, monkeypatch):
    def full(*_args, **_options):
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', full)
    with pytest.raises(OSError, match='No space left') as failure:
        _fetch(tmp_path, [])
    assert not isinstance(failure.value, HubUnreachable)
