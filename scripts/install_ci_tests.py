"""Install the locked test environment and one compiled core on every CI platform."""
import argparse
import subprocess
import sys

import lock_runtime

# The compiled core a job installs, and the folder its workflow step filled. The caller
# names one; nothing here looks at which folder exists.
CORE_INSTALLS = {
    # This run's build. Rust changes can keep the same wheel version, so no other build qualifies.
    'built': ['--find-links', 'core-wheels', 'daecore-core'],
    # The released core that core.lock names: a wheel that matches none of its hashes is refused.
    'locked': ['--find-links', 'locked-core', '--require-hashes', '-r', 'src/daecore/_release/core.lock'],
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core', required=True, choices=sorted(CORE_INSTALLS),
                        help="'built' for this run's core build, 'locked' for the wheels core.lock names")
    core = parser.parse_args(argv).core
    install = ['uv', 'pip', 'install', '--python', sys.executable]
    dev = '.github/ci-dev.lock'
    subprocess.run([*install, '--no-cache', '--no-index', *CORE_INSTALLS[core]], check=True)
    subprocess.run([*install, '--require-hashes', '-r', 'src/daecore/_release/runtime.lock', '-r', dev], check=True)
    subprocess.run([*install, '--no-deps', '--build-constraint', dev, '-e', '.'], check=True)
    # The source build can be ahead of the app pin. Check every other
    # requirement unchanged and require the exact version from Cargo.
    runtime = ['--group', 'runtime']
    if core == 'built':
        runtime = lock_runtime.source_runtime_group()
    subprocess.run([*install, '--no-cache', '--no-index', *runtime, '--group', 'dev'], check=True)


if __name__ == '__main__':
    main()
