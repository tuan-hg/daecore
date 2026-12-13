"""Unsigned local Git fixtures with explicit author identity."""
import os
import subprocess


def run_git(root, *args, date=None):
    environment = {**os.environ, 'GIT_AUTHOR_NAME': 'Test', 'GIT_AUTHOR_EMAIL': 'test@example.invalid',
                   'GIT_COMMITTER_NAME': 'Test', 'GIT_COMMITTER_EMAIL': 'test@example.invalid'}
    if date is not None:
        environment.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    try:
        return subprocess.run(['git', '-c', 'commit.gpgsign=false', *args], cwd=root, env=environment,
                              capture_output=True, text=True, check=True).stdout.strip()
    except subprocess.CalledProcessError as failed:
        failed.add_note(failed.stderr)
        raise


def linked_checkout(main, side):
    """Two real Git checkouts with the same heading and different instructions."""
    guide = main / 'docs' / 'guide.md'
    guide.parent.mkdir(parents=True, exist_ok=True)
    guide.write_text('# Release guide\n\nDeploy on Friday.\n', encoding='utf-8')
    run_git(main, 'init', '-q', '-b', 'main')
    run_git(main, 'add', 'docs/guide.md')
    run_git(main, 'commit', '-qm', 'Release guide')
    run_git(main, 'worktree', 'add', '-q', '--detach', str(side))
    (side / 'docs' / 'guide.md').write_text('# Release guide\n\nDeploy on Saturday.\n', encoding='utf-8')
    return side
