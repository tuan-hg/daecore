#!/usr/bin/env bash
# The source suite, installed relay and release verifier share this interpreter policy.
set -euo pipefail
python -m pip install --require-hashes -r src/daecore/_release/tools.lock
if [[ "$RUNNER_OS" == Windows ]]; then
  uv venv --seed --python "$(python -c 'import sys; print(sys.executable)')" "$RUNNER_TEMP/venv"
  echo "$RUNNER_TEMP/venv/Scripts" >> "$GITHUB_PATH"
else
  # Relay checks the real interpreter and every directory above it. The
  # hosted tool cache can be writable by others, even under a fresh venv.
  # The managed macOS build also supports the keyword index's SQLite extension.
  export UV_PYTHON_INSTALL_DIR="$RUNNER_TEMP/relay-python"
  mkdir -m 700 "$UV_PYTHON_INSTALL_DIR"
  uv venv --seed --managed-python --python "$(cat src/daecore/_release/python-version)" "$RUNNER_TEMP/venv"
  chmod -R go-w "$UV_PYTHON_INSTALL_DIR"
  echo "$RUNNER_TEMP/venv/bin" >> "$GITHUB_PATH"
fi
echo "VIRTUAL_ENV=$RUNNER_TEMP/venv" >> "$GITHUB_ENV"
