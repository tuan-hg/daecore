"""Lane derivation for one observed situation (`channel_of`).

The lane names which host surface produced a situation. It is engine-side
classification, kept when the per-lane audit log and its CLI rollup retired
with the rest of the unpublished Salience surface.
"""
from __future__ import annotations

from daecore.salience.situation import SituationVector, channel_of


def test_channel_is_prompt_when_no_tool_ran():
    assert channel_of(SituationVector(prompt='do x')) == 'prompt'


def test_channel_is_code_when_a_tool_touched_a_file():
    assert channel_of(SituationVector(tool='Edit', file_path='api/src/x.ts')) == 'code'


def test_channel_is_tool_when_a_tool_ran_without_a_file():
    assert channel_of(SituationVector(tool='Bash')) == 'tool'
    assert channel_of(SituationVector(tool='TodoWrite')) == 'tool'
