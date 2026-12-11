#!/usr/bin/env bash
# The suite and installed verifier both run in a virtual environment.
# The python.org build on macOS cannot load the keyword index's SQLite extension.
set -eo pipefail
python -m pip install --require-hashes -r src/daecore/_release/tools.lock
if [[ "$RUNNER_OS" == macOS ]]; then
  uv venv --seed --managed-python --python 3.14 "$RUNNER_TEMP/venv"
else
  uv venv --seed --python "$(python -c 'import sys; print(sys.executable)')" "$RUNNER_TEMP/venv"
fi
if [[ "$RUNNER_OS" == Windows ]]; then
  echo "$RUNNER_TEMP/venv/Scripts" >> "$GITHUB_PATH"
else
  echo "$RUNNER_TEMP/venv/bin" >> "$GITHUB_PATH"
fi
echo "VIRTUAL_ENV=$RUNNER_TEMP/venv" >> "$GITHUB_ENV"
