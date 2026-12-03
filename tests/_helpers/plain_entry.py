"""Plain control for reader tests. Production accepts only a confined launch or its fixed probe."""
import runpy
import sys


def serve(**kwargs):
    from daecore.document_extraction.worker import main

    main(**kwargs)


if __name__ == '__main__':
    entry = sys.argv.pop(1)
    sys.argv[1:1] = ['--probe-control']
    runpy.run_path(entry)['main'](serve)
