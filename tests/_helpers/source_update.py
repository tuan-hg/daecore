"""Install a source update's wheels the way the update command does."""
from __future__ import annotations

from daecore.cli.commands.update import plan as update_plan
from daecore.cli.commands.update.packages import LocalTree


def install_tree(tmp_path, wheels, venv, **plan):
    """Install a source update's ``wheels`` into ``venv``, as a runtime beside the handover's."""
    tree = tmp_path / 'update-source'
    (tree / 'src').mkdir(parents=True)
    LocalTree(update_plan.UpdatePlan(venv_root=venv, source=str(tree), current_version='0.0.9', version='0.1.0',
                                     runtime_name='0.1.0+src', wheels=wheels, **plan)).install(venv, '0.1.0')
