"""Filesystem virtualization probe tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.setup.fs_probe import (  # noqa: E402
    detect_virtualized_path,
    read_virtualization_ack,
    write_virtualization_ack,
)

pytestmark = pytest.mark.usefixtures('configuration_authority')


def test_detects_windows_onedrive_path_as_cldflt_risk():
    finding = detect_virtualized_path(Path('C:/Users/Ada/OneDrive/.daecore'))

    assert finding is not None
    assert finding.kind == 'onedrive-cldflt'
    assert 'OneDrive' in finding.detail
    assert '--force-virtualized-fs' in finding.action_hint


def test_detects_dropbox_and_google_drive_paths():
    dropbox = detect_virtualized_path(Path('/Users/ada/Dropbox/.daecore'))
    gdrive = detect_virtualized_path(Path('/Users/ada/Google Drive/My Drive/.daecore'))

    assert dropbox is not None
    assert dropbox.kind == 'dropbox-fs'
    assert gdrive is not None
    assert gdrive.kind == 'gdrivefs'


def test_non_virtualized_path_is_allowed():
    assert detect_virtualized_path(Path('/Users/ada/.daecore')) is None


def test_plain_my_drive_folder_is_not_enough_to_flag_google_drive():
    assert detect_virtualized_path(Path('/Users/ada/My Drive/.daecore')) is None


def test_acknowledgement_round_trip_is_durable_json(tmp_path):
    daecore_home = tmp_path / '.daecore'
    finding = detect_virtualized_path(tmp_path / 'Dropbox' / '.daecore')
    assert finding is not None

    ack_path = write_virtualization_ack(finding, daecore_home=daecore_home)
    loaded = read_virtualization_ack(daecore_home=daecore_home)

    assert ack_path == daecore_home / 'fs_virtualization_acknowledged.json'
    assert loaded is not None
    assert loaded['kind'] == 'dropbox-fs'
    assert loaded['path'] == str(finding.path)
    assert loaded['fs_virtualization_acknowledged'] is True
    assert json.loads(ack_path.read_text(encoding='utf-8')) == loaded


def test_repeated_identical_acknowledgement_is_byte_stable(tmp_path):
    daecore_home = tmp_path / '.daecore'
    finding = detect_virtualized_path(tmp_path / 'Dropbox' / '.daecore')
    assert finding is not None

    ack_path = write_virtualization_ack(finding, daecore_home=daecore_home)
    first = ack_path.read_bytes()
    write_virtualization_ack(finding, daecore_home=daecore_home)

    assert ack_path.read_bytes() == first
