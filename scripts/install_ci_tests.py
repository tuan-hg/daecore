"""Install the locked test environment with this run's core wheel on every CI platform."""
import subprocess
import sys


def main() -> None:
    install = ['uv', 'pip', 'install', '--python', sys.executable]
    dev = '.github/ci-dev.lock'
    # Rust changes can keep the same wheel version. Only this job's build qualifies.
    subprocess.run([*install, '--no-cache', '--no-index', '--find-links', 'core-wheels', 'daecore-core'], check=True)
    subprocess.run([*install, '--require-hashes', '-r', 'src/daecore/_release/runtime.lock', '-r', dev], check=True)
    subprocess.run([*install, '--no-deps', '--build-constraint', dev, '-e', '.'], check=True)
    # Check that the installed pins still satisfy today's groups, including the local core.
    subprocess.run([*install, '--no-cache', '--no-index', '--group', 'runtime', '--group', 'dev'], check=True)


if __name__ == '__main__':
    main()
