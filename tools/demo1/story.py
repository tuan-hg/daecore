"""Demo1, the invented project behind the documentation's samples.

Two agent apps, Claude Code and Codex, work on Demo1 from August to October 2026.
They save what they learn to Daecore, correct it when it changes, and read the
project's documents. This module holds the whole story: every project file at each
date, the notes each agent app keeps in its own memory folder, and every call the
agents make to Daecore, in order. A builder replays it through Daecore's real tools;
nothing here calls Daecore.

Every name, date and number is invented. Times are UTC.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from textwrap import dedent

WORKSPACE = 'Demo1'


@dataclass(frozen=True)
class Agent:
    """An agent app as Daecore records it: the name it connects with and its model."""

    client: str
    model: str


CLAUDE = Agent('claude-code', 'Claude Opus 5.5')
CODEX = Agent('codex-mcp-client', 'gpt-6.2-astra')


def at(text: str) -> datetime:
    return datetime.strptime(text, '%Y-%m-%d %H:%M').replace(tzinfo=UTC)


def text(body: str) -> str:
    return dedent(body).lstrip('\n')


@dataclass(frozen=True)
class Cite:
    """What a memory rests on: a project file and the words it quotes, or an earlier memory."""

    path: str | None = None
    quote: str | None = None
    memory: str | None = None


@dataclass(frozen=True)
class Write:
    """A project file is created or changed outside Daecore, by a person or an agent."""

    at: datetime
    path: str
    text: str


@dataclass(frozen=True)
class Save:
    """An agent saves a new memory."""

    key: str
    at: datetime
    agent: Agent
    content: str
    cites: tuple[Cite, ...] = ()


@dataclass(frozen=True)
class Replace:
    """An agent replaces a memory with corrected text. ``cites`` None carries the old citations over."""

    key: str
    at: datetime
    agent: Agent
    target: str
    content: str
    reason: str
    cites: tuple[Cite, ...] | None = None


@dataclass(frozen=True)
class Merge:
    """An agent merges memories that state one fact into one."""

    key: str
    at: datetime
    agent: Agent
    targets: tuple[str, ...]
    content: str
    reason: str


@dataclass(frozen=True)
class Retire:
    """An agent retires a wrong memory that nothing replaces."""

    at: datetime
    agent: Agent
    target: str
    reason: str


@dataclass(frozen=True)
class Note:
    """An agent adds context to a memory that still holds."""

    at: datetime
    agent: Agent
    target: str
    content: str


@dataclass(frozen=True)
class AgentNote:
    """A file in an agent app's own memory folder, which Daecore mirrors as agent memory.

    ``host`` is ``claude`` (the project's memory folder under ``~/.claude/projects``) or
    ``codex`` (``~/.codex/memories``).
    """

    at: datetime
    host: str
    name: str
    text: str


README_V1 = text('''
    # Demo1

    Demo1 is a web app for booking rooms in a shared office. It has an HTTP API and a
    PostgreSQL database.

    ## Run it locally

    1. Start the database with `docker compose up db`. It listens on port 5433.
    2. Apply the migrations with `python scripts/migrate.py`.
    3. Start the API with `python -m app.api`. It listens on port 8000.

    ## Documentation

    - [Architecture](docs/architecture.md)
    - [Deploying](docs/deploy.md)
    - [Restoring the database](docs/runbooks/restore.md)
    - [Why Demo1 uses PostgreSQL](docs/decisions/0002-use-postgresql.md)
''')

ARCHITECTURE_V1 = text('''
    # Architecture

    Demo1 has two parts: the API and the database.

    ## API

    The API serves the web app and the mobile app. It runs as two containers behind the
    load balancer.

    ## Errors

    Every error response has a JSON body with a `code` and a `message`. Clients branch on
    `code`; the message is for people and may change.

    ## Time

    The database stores times in UTC. The API returns every time with its offset, and the
    apps show it in the user's time zone.
''')

ARCHITECTURE_V2 = ARCHITECTURE_V1.replace(
    'Demo1 has two parts: the API and the database.',
    'Demo1 has three parts: the API, the worker and the database.',
).replace('## Errors', text('''
    ## Worker

    The worker runs background jobs, such as the daily email digest. It runs as one
    container and takes jobs from the `jobs` table, as
    [the job queue decision](decisions/0003-job-queue.md) explains.

    ## Errors''').rstrip('\n'))

DEPLOY_V1 = text('''
    # Deploying Demo1

    ## Before you deploy

    - CI must pass on the commit you deploy.
    - `python scripts/migrate.py --check` lists the migrations the release will apply.

    ## Deploy

    Deploy from the release branch: `deploy release release/1.4`. The command builds the
    image, applies the migrations and replaces the containers one at a time.

    ## Roll back

    `deploy rollback` restores the previous release. A release can be rolled back within
    30 minutes without restoring the database; after that, a migration may have changed
    data the previous release cannot read.
''')

DEPLOY_V2 = DEPLOY_V1.replace(text('''
    Deploy from the release branch: `deploy release release/1.4`. The command builds the
    image, applies the migrations and replaces the containers one at a time.
'''), text('''
    Tag the commit on main, then run `deploy release <tag>`. The command builds the image,
    applies the migrations and replaces the containers one at a time.
''')).replace('rolled back within\n30 minutes', 'rolled back within\n15 minutes')

RESTORE = text('''
    # Restoring the database

    Restore the database only when a rollback cannot fix the problem.

    ## Steps

    1. Stop the worker, then the API, so nothing writes during the restore.
    2. Restore the newest backup with `deploy restore --latest`.
    3. Run `python scripts/migrate.py --check` and apply any migration the backup lacks.
    4. Start the API, then the worker.

    A full restore of the production database takes about 40 minutes.
''')

DECISION_POSTGRES = text('''
    # 2. Use PostgreSQL

    Date: 2026-08-03. Status: accepted.

    ## Context

    The API and the planned background worker will write to the database at the same
    time. SQLite allows one writer at a time, so jobs would wait behind booking requests.

    ## Decision

    Demo1 uses PostgreSQL 16 in every environment, local development and tests included.

    ## Consequences

    Local development needs Docker for the database. Tests create a fresh database for
    each run.
''')

DECISION_QUEUE = text('''
    # 3. Keep the job queue in PostgreSQL

    Date: 2026-09-01. Status: accepted.

    ## Context

    Background jobs need a queue. A separate queue service, such as Redis, would be one
    more system to run, watch and back up.

    ## Decision

    Jobs are rows in the `jobs` table. A worker claims a job with
    `SELECT ... FOR UPDATE SKIP LOCKED` inside a transaction.

    ## Consequences

    One database holds all state, so one backup restores everything. Revisit this decision
    if the queue reaches about a million jobs a day.
''')

SETTINGS_V1 = text('''
    """Demo1 settings, read from the environment once, when this module is imported."""
    import os

    DATABASE_URL = os.environ['DEMO1_DATABASE_URL']
    MAX_UPLOAD_MB = 10
''')

SETTINGS_V2 = SETTINGS_V1.replace('MAX_UPLOAD_MB = 10', 'MAX_UPLOAD_MB = 25  # short videos')

MIGRATE = text('''
    """Apply waiting migrations and record each one in the schema_migrations table."""
    import sys

    from app.db import apply_waiting, waiting

    if __name__ == '__main__':
        if '--check' in sys.argv:
            print('\\n'.join(waiting()))
        else:
            apply_waiting()
''')

WORKER_V1 = text('''
    """The background worker: claims jobs from the jobs table and runs them."""
    import time

    from app.jobs import claim_next, run

    POLL_SECONDS = 2


    def main():
        while True:
            job = claim_next()
            if job is None:
                time.sleep(POLL_SECONDS)
            else:
                run(job)
''')

WORKER_V2 = text('''
    """The background worker: waits for a notification, then claims jobs and runs them."""
    from app.db import listen
    from app.jobs import claim_next, run

    WAKE_CHANNEL = 'jobs_ready'


    def main():
        for _ in listen(WAKE_CHANNEL):
            while (job := claim_next()) is not None:
                run(job)
''')

DIGEST = text('''
    """The daily email digest, which the worker sends to each user at 07:00 in their time zone."""
    from app.mail import send

    SEND_HOUR = 7
    MAX_ATTEMPTS = 3
    RETRY_MINUTES = 5


    def send_digest(account):
        send(account.email, subject='Your bookings today', body=account.digest())
''')

AGENT_NOTES = (
    AgentNote(at('2026-08-20 17:05'), 'claude', 'feedback_status_updates.md', text('''
        ---
        name: status-updates
        description: How the project lead wants progress reported
        type: feedback
        ---

        Give the project lead short status updates: the outcome first, then what is left.
    ''')),
    AgentNote(at('2026-10-01 09:00'), 'claude', 'project_beta.md', text('''
        ---
        name: public-beta
        description: When Demo1's public beta starts
        type: project
        ---

        Demo1's public beta starts on 2026-11-02. Booking and login must be stable by then.
    ''')),
    AgentNote(at('2026-09-05 12:00'), 'codex', 'MEMORY.md', text('''
        # Demo1

        - The API listens on port 8000 locally; the web app expects it there.
        - Run `make check` before committing. It runs the linter and the fast tests.
    ''')),
)


STEPS = (
    # August: the project starts.
    Write(at('2026-08-03 08:00'), 'README.md', README_V1),
    Write(at('2026-08-03 08:00'), 'docs/architecture.md', ARCHITECTURE_V1),
    Write(at('2026-08-03 08:00'), 'docs/deploy.md', DEPLOY_V1),
    Write(at('2026-08-03 08:00'), 'docs/runbooks/restore.md', RESTORE),
    Write(at('2026-08-03 08:00'), 'docs/decisions/0002-use-postgresql.md', DECISION_POSTGRES),
    Write(at('2026-08-03 08:00'), 'app/settings.py', SETTINGS_V1),
    Write(at('2026-08-03 08:00'), 'scripts/migrate.py', MIGRATE),
    Save('postgres', at('2026-08-03 10:12'), CLAUDE,
         'Demo1 uses PostgreSQL 16 in every environment, local development and tests included. '
         'SQLite was ruled out because the API and the planned background worker will write at the '
         'same time, and SQLite allows one writer at a time.',
         (Cite('docs/decisions/0002-use-postgresql.md', 'SQLite allows one writer at a time'),)),
    Save('small-prs', at('2026-08-03 16:40'), CLAUDE,
         'The project lead wants each pull request to hold one change, with its tests in the same '
         'pull request, because every pull request is reviewed by hand.'),
    Save('db-port', at('2026-08-04 09:05'), CODEX,
         'Local development runs PostgreSQL in Docker with `docker compose up db`, on port 5433 '
         'rather than 5432, so it does not clash with a PostgreSQL installed on the device.',
         (Cite('README.md', 'It listens on port 5433'),)),
    Save('migrate-script', at('2026-08-05 14:30'), CODEX,
         'Apply migrations only with `python scripts/migrate.py`. The script records each migration '
         'in the schema_migrations table; a change applied by hand on 2026-08-05 left that table out '
         'of step, and the next deploy tried to apply it again.'),
    Save('error-codes', at('2026-08-06 11:20'), CLAUDE,
         'API errors return a JSON body with `code` and `message`. Clients branch on `code` only, '
         'because the message is written for people and may change.',
         (Cite('docs/architecture.md', 'the message is for people and may change'),)),
    Save('digest-plan', at('2026-08-07 15:00'), CLAUDE,
         'The daily email digest runs inside the API process for now. It moves to a background '
         'worker once the job queue exists, planned for September.'),
    Save('full-suite', at('2026-08-10 10:00'), CODEX,
         'Run the full test suite before every push. A push on 2026-08-10 broke the booking tests, '
         'which only the full suite runs.'),
    Save('rollback-window', at('2026-08-11 13:45'), CLAUDE,
         'A Demo1 release can be rolled back with `deploy rollback` within 30 minutes without '
         'restoring the database. After that, a migration may have changed data the previous '
         'release cannot read.',
         (Cite('docs/deploy.md', 'within 30 minutes without restoring the database'),)),
    Save('utc', at('2026-08-12 09:30'), CLAUDE,
         'Demo1 stores every time in UTC, and the API returns each time with its offset. The apps '
         "convert times to the user's time zone; the API never returns a time without an offset.",
         (Cite('docs/architecture.md', 'The database stores times in UTC'),)),
    Save('settings-import', at('2026-08-13 17:10'), CODEX,
         'settings.py reads DEMO1_DATABASE_URL when it is imported, so a test must set that '
         'variable before it imports the app; otherwise the import fails with a KeyError.'),
    Save('test-db', at('2026-08-14 11:00'), CLAUDE,
         'Each test run creates a fresh PostgreSQL database, so no run sees data an earlier run left '
         'behind.',
         (Cite('docs/decisions/0002-use-postgresql.md', 'Tests create a fresh database for each run'),)),
    Save('release-branches', at('2026-08-19 10:30'), CODEX,
         'Each Demo1 version gets a release branch, such as release/1.4. Fixes are made on main and '
         'cherry-picked onto the release branch, which is what gets deployed.',
         (Cite('docs/deploy.md', 'Deploy from the release branch'),)),
    Save('ci-timeout', at('2026-08-20 16:20'), CLAUDE,
         "Tests that start the API need a 10-second startup timeout in CI. The CI runners have 2 "
         "CPUs, and the 2-second timeout that works on a developer's device failed there on "
         '2026-08-20.'),
    Save('login-limit-plan', at('2026-08-21 14:00'), CLAUDE,
         'Add rate limiting to the login endpoint before the public beta.'),
    Save('secrets-claude', at('2026-08-25 09:40'), CLAUDE,
         'Secrets, such as the database password, come from environment variables. `.env` files are '
         'listed in .gitignore and never committed.'),
    Save('make-docs', at('2026-08-27 15:30'), CODEX,
         'The API reference is generated with `make docs` into docs/api/.'),

    # September: the worker and the job queue arrive.
    Write(at('2026-09-01 09:30'), 'docs/decisions/0003-job-queue.md', DECISION_QUEUE),
    Save('job-queue', at('2026-09-01 10:00'), CODEX,
         "Background jobs are rows in PostgreSQL's `jobs` table, not a separate queue service such "
         'as Redis, so one database holds all state and one backup restores everything.',
         (Cite('docs/decisions/0003-job-queue.md', 'one backup restores everything'),)),
    Write(at('2026-09-02 09:00'), 'app/worker.py', WORKER_V1),
    Save('worker-poll', at('2026-09-02 11:15'), CODEX,
         'The worker, started with `python -m app.worker`, checks the jobs table every POLL_SECONDS '
         '(2 seconds), set in app/worker.py.'),
    Write(at('2026-09-03 15:30'), 'app/jobs/email_digest.py', DIGEST),
    Write(at('2026-09-03 15:30'), 'docs/architecture.md', ARCHITECTURE_V2),
    Replace('digest-moved', at('2026-09-03 16:00'), CLAUDE, 'digest-plan',
            'The daily email digest runs in the background worker since 2026-09-03, as the job in '
            'app/jobs/email_digest.py; the API process no longer sends it.',
            'The job queue landed on 2026-09-03 and the digest moved to the worker, so the plan to '
            'move it is done.',
            (Cite('docs/architecture.md', 'such as the daily email digest'),)),
    Save('digest-retry', at('2026-09-04 10:30'), CODEX,
         'A digest that fails to send is retried 3 times, 5 minutes apart (MAX_ATTEMPTS and '
         'RETRY_MINUTES in email_digest.py). After the third failure the job is marked failed and '
         'the on-call channel is alerted.',
         (Cite(memory='digest-moved'),)),
    Save('affected-tests', at('2026-09-09 13:00'), CLAUDE,
         'Before pushing, run only the tests for the area that changed. CI runs the full suite on '
         'every push, and it takes about 25 minutes.'),
    Save('restore-time', at('2026-09-10 09:20'), CODEX,
         'A full restore of the production database takes about 40 minutes, so restores are '
         'rehearsed once a month on a copy.',
         (Cite('docs/runbooks/restore.md', 'takes about 40 minutes'),)),
    Retire(at('2026-09-10 15:00'), CLAUDE, 'make-docs',
           'There is no make docs target and no docs/api folder; the API serves its own reference '
           'at /docs.'),
    Note(at('2026-09-11 10:00'), CLAUDE, 'db-port',
         'CI uses port 5433 too since 2026-09-11, so the same DEMO1_DATABASE_URL works locally and '
         'in CI.'),
    Replace('login-limit', at('2026-09-14 11:30'), CODEX, 'login-limit-plan',
            'Login is rate limited since 2026-09-14: 5 attempts a minute for each account and 20 for '
            'each IP address. A blocked request gets the error code `too_many_attempts`.',
            'The planned rate limit shipped on 2026-09-14; this records the limits it uses.'),
    Save('secrets-codex', at('2026-09-15 16:45'), CODEX,
         'Never commit `.env` files: secrets are read from environment variables, and .gitignore '
         'excludes .env.'),
    Merge('secrets', at('2026-09-16 09:10'), CLAUDE, ('secrets-claude', 'secrets-codex'),
          'Secrets, such as the database password, come from environment variables. `.env` files '
          'are listed in .gitignore and are never committed.',
          'Both memories state the same rule about secrets and .env files.'),
    Save('containers', at('2026-09-17 14:00'), CLAUDE,
         'Production runs the API as two containers behind the load balancer and the worker as one '
         'more container.',
         (Cite('docs/architecture.md', 'It runs as two containers behind the load balancer'),
          Cite('docs/architecture.md', 'It runs as one container'))),
    Save('flags', at('2026-09-22 10:40'), CLAUDE,
         'Feature flags are rows in the `flags` table. They are read once per request and never '
         'cached between requests, so turning a flag off takes effect on the next request.'),
    Save('skip-locked', at('2026-09-24 17:30'), CODEX,
         'A worker must claim a job with `SELECT ... FOR UPDATE SKIP LOCKED` inside a transaction. '
         'On 2026-09-24 a claim made outside a transaction let two workers take the same job, and '
         'one booking email went out twice.',
         (Cite('docs/decisions/0003-job-queue.md', 'inside a transaction'),)),
    Save('uploads-plan', at('2026-09-29 11:00'), CLAUDE,
         "Move file uploads from the API containers' local disk to object storage before the beta, "
         'because the disk fills up and each container sees only its own files.'),
    Write(at('2026-09-30 15:00'), 'docs/deploy.md', DEPLOY_V2),
    Replace('release-tags', at('2026-09-30 15:20'), CLAUDE, 'release-branches',
            'Releases are tagged on main and deployed from the tag with `deploy release <tag>`. '
            'Release branches were dropped on 2026-09-30 because fixes kept missing them.',
            'docs/deploy.md changed on 2026-09-30: releases now deploy from a tag on main, and the '
            'release branches are gone.',
            (Cite('docs/deploy.md', 'Tag the commit on main'),)),

    # October: the run-up to the beta.
    Replace('uploads-storage', at('2026-10-05 10:00'), CODEX, 'uploads-plan',
            'File uploads are stored in object storage under uploads/<account>/<file> since '
            '2026-10-05; the API containers no longer keep uploaded files on local disk.',
            'The move to object storage shipped on 2026-10-05.'),
    Save('health-check', at('2026-10-07 18:30'), CLAUDE,
         'The health check endpoint must not query the database. On 2026-10-07 a slow database made '
         'every health check time out, and the load balancer removed all API containers at once.'),
    Note(at('2026-10-12 09:15'), CLAUDE, 'job-queue',
         'The jobs table took about 40,000 jobs a day in October; the decision record says to '
         'revisit at about a million.'),
    Save('digest-hour', at('2026-10-14 09:50'), CODEX,
         "app/jobs/email_digest.py sends each digest at 07:00 in the user's own time zone "
         '(SEND_HOUR = 7).'),
    Save('api-versions', at('2026-10-16 13:10'), CLAUDE,
         'Public API versions are named by their release date, such as 2026-10-01, not by number, '
         'so clients can tell how old a version is.'),
    Write(at('2026-10-20 11:00'), 'app/worker.py', WORKER_V2),
    Save('release-notes', at('2026-10-20 16:00'), CLAUDE,
         "Release notes are written from the merged pull requests' titles, so a title must say what "
         'changed for users, not how.'),
    Save('migration-review', at('2026-10-22 11:30'), CODEX,
         'The project lead reviews every database migration personally; agents open migration pull '
         'requests as drafts.'),
    Save('upload-limit', at('2026-10-28 10:15'), CODEX,
         'The API rejects uploads larger than 10 MB (MAX_UPLOAD_MB in app/settings.py), so large '
         'files fail fast before they reach object storage.',
         (Cite('app/settings.py'),)),
    Write(at('2026-10-28 17:30'), 'app/settings.py', SETTINGS_V2),
    Replace('upload-limit-25', at('2026-10-29 09:30'), CLAUDE, 'upload-limit',
            'The API rejects uploads larger than 25 MB (MAX_UPLOAD_MB in app/settings.py). The limit '
            'was raised from 10 MB on 2026-10-28 so that short videos can be uploaded.',
            'app/settings.py now sets MAX_UPLOAD_MB = 25; the 10 MB limit saved on 2026-10-28 was '
            'raised the same day.'),
    Save('video-uploads', at('2026-10-30 11:00'), CLAUDE,
         'Videos up to 25 MB upload through the normal endpoint; a resumable endpoint for larger '
         'videos is planned for November.',
         (Cite(memory='upload-limit-25'),)),
)

# The story ends here; samples are captured as of this time.
END = at('2026-10-30 17:00')
