"""One packaged rendering for installed setup skills and the printable guide."""
from __future__ import annotations

import sys

from daecore import term
from daecore.agent_use.features import AgentFeatures
from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.setup import template_root
from daecore.setup.hosts import SKILL_DOCUMENTS
from daecore.setup.merge.skill_file import SkillFileEngine
from daecore.setup.render import RelayConfigurationError, build_render_params, render


def print_guide() -> int:
    try:
        guide = rendered_guide()
    except RelayConfigurationError as exc:
        term.step('fail', 'Connection guide unavailable', detail=str(exc), stream=sys.stderr)
        diagnosis = template_root() / 'skill' / 'references' / 'diagnose.md'
        term.emit_line(diagnosis.read_text(encoding='utf-8').rstrip())
        return 1
    term.emit_line(guide)
    return 0


def rendered_guide(*, features: AgentFeatures | None = None) -> str:
    from daecore import __version__
    from daecore.setup.config import load_setup_config

    config = load_setup_config()
    params = build_render_params(daecore_version=__version__, daemon_port=config.daemon_port,
                                 codex_approval_mode=config.codex_approval_mode, features=features)
    if params.native_selection is None:
        raise RelayConfigurationError('No verified connection program. Run daecore update and retry.')
    documents = []
    for relative in SKILL_DOCUMENTS:
        raw = (template_root() / 'skill' / relative).read_text(encoding='utf-8')
        plan = SkillFileEngine().plan(None, render(raw, params), __version__,
                                      template_hash=compute_content_hash(normalise_newlines(raw)))
        documents.append(plan.payload)
    return '\n'.join(documents)
