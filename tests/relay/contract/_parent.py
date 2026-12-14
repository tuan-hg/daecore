"""Keep an extra set of pipe handles open outside the relay's immediate parent."""
import subprocess
import sys

if __name__ == '__main__':
    sys.exit(subprocess.call(sys.argv[1:], stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr))
