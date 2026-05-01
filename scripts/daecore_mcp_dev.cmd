@echo off
setlocal

rem Workspace-local MCP launcher for development checkouts.
rem Resolution order:
rem   1. DAECORE_PYTHON, when set to a concrete python.exe path.
rem   2. %USERPROFILE%\.venvs\daecore\Scripts\python.exe, the documented
rem      user-home venv convention for this Windows workspace family.
rem   3. py -3.12, then python, for installed-package or CI-style shells.
rem The Python-side launcher resolves the Daecore checkout and daecore.toml.

set "SCRIPT_DIR=%~dp0"
set "PY_EXE="

if not "%DAECORE_PYTHON%"=="" (
  if exist "%DAECORE_PYTHON%" set "PY_EXE=%DAECORE_PYTHON%"
)

if "%PY_EXE%"=="" (
  if exist "%USERPROFILE%\.venvs\daecore\Scripts\python.exe" set "PY_EXE=%USERPROFILE%\.venvs\daecore\Scripts\python.exe"
)

if not "%PY_EXE%"=="" (
  "%PY_EXE%" "%SCRIPT_DIR%daecore_mcp_launcher.py" %*
  exit /b %ERRORLEVEL%
)

py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 (
  py -3.12 "%SCRIPT_DIR%daecore_mcp_launcher.py" %*
  exit /b %ERRORLEVEL%
)

python -c "import sys" >nul 2>nul
if not errorlevel 1 (
  python "%SCRIPT_DIR%daecore_mcp_launcher.py" %*
  exit /b %ERRORLEVEL%
)

echo daecore_mcp_dev: unable to find Python. Set DAECORE_PYTHON to a Python 3.12+ executable with Daecore dependencies installed. 1>&2
exit /b 1
