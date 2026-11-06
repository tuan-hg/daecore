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
