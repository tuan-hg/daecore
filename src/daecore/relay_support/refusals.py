"""A refusal to start in one plain sentence, for the startup helper, status, setup and restart alike."""
from __future__ import annotations

import json

from daecore.relay_support import protocol, uninstall_record

_UNINSTALL_SENTENCES = {
    'uninstalled': 'Daecore is uninstalled; run `daecore setup` to install it again.',
    'pending': 'An uninstall of Daecore is running or did not finish; run `daecore uninstall` to finish it.',
}


def refusal_note(refusal: dict) -> str:
    """A refusal record for the agent app's log: one plain sentence, then the
    record itself as one JSON line. One note keeps the pair together."""
    return f'daecore relay: {refusal_sentence(refusal)}\n{json.dumps(refusal, sort_keys=True)}'


def refusal_sentence(refusal: dict) -> str:
    """One plain sentence for a refusal record: what stops Daecore from starting and the step that clears it."""
    if refusal.get('kind') == uninstall_record.UNINSTALL_RECOVERY_KIND:
        sentence = _UNINSTALL_SENTENCES.get(
            refusal.get('status'), 'Daecore cannot use its uninstall record; run `daecore uninstall`.')
    elif refusal.get('kind') == protocol.LIFECYCLE_DISABLED_KIND:
        sentence = f'{protocol.TURNED_OFF_NOTICE}.'
    elif refusal.get('kind') == protocol.HOME_UNAVAILABLE_KIND:
        home = refusal.get('home')
        sentence = {
            'moved': (f"Daecore moved to {refusal.get('moved_to')}. This app is still set to use {home}; "
                      'run `daecore doctor`.'),
            'set_aside': f'{home} is a set-aside copy, not a Daecore folder; run `daecore doctor`.',
        }.get(refusal.get('status'), f'There is no Daecore at {home}; run `daecore setup`.')
    elif refusal.get('operation'):
        sentence = 'Daecore is busy with maintenance, such as an update or a restore; retry when it finishes.'
    else:
        sentence = 'Daecore cannot confirm it is safe to start; run `daecore status`.'
    return sentence
