#!/bin/sh
# Install the `daecore` command on macOS or Linux:
#
#   curl -LsSf https://raw.githubusercontent.com/tuan-hg/daecore/main/install.sh | sh
#
# It installs uv when it is missing, installs Daecore with uv and puts the
# command on PATH. Setup is the next step: open a new terminal and run
# `daecore setup`. `daecore uninstall` later removes Daecore, the command
# included.
#
# Nothing runs until the last line, so a download that stops partway runs
# nothing.

set -eu

say() {
    printf '%s\n' "$*"
}

fail() {
    printf 'Daecore installer: %s\n' "$*" >&2
    exit 1
}

# Print a URL's content with curl, or with wget where curl is missing.
download() {
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf "$1"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$1"
    else
        fail 'curl or wget is needed to download uv. Install one of them, then run this installer again.'
    fi
}

# uv on PATH, or in the folder its installer uses before PATH names it.
find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    for dir in "${UV_INSTALL_DIR:-}" "${XDG_BIN_HOME:-}" "${XDG_DATA_HOME:+$XDG_DATA_HOME/../bin}" "$HOME/.local/bin"; do
        if [ -n "$dir" ] && [ -x "$dir/uv" ]; then
            printf '%s\n' "$dir/uv"
            return 0
        fi
    done
    return 1
}

install_uv() {
    say 'Installing uv, which installs Daecore...'
    installer=$(mktemp) || fail 'a temporary file for the uv installer could not be created.'
    if ! download https://astral.sh/uv/install.sh >"$installer"; then
        rm -f "$installer"
        fail 'uv could not be downloaded from astral.sh. Check the connection, then run this installer again.'
    fi
    # Daecore's command folder is put on PATH below, and uv is installed in it.
    if ! UV_NO_MODIFY_PATH=1 sh "$installer"; then
        rm -f "$installer"
        fail "uv's installer stopped; its message is above."
    fi
    rm -f "$installer"
}

# Put uv's command folder on PATH for new terminals, or say how.
put_on_path() {
    if ! "$uv" tool update-shell; then
        say "Add $bin to PATH, then open a new terminal."
    fi
}

editor_hint() {
    say 'In VS Code or another editor, close every window of the editor and start it again first.'
}

main() {
    if command -v daecore >/dev/null 2>&1; then
        say "Daecore is already installed: $(command -v daecore)"
        say 'To update it, run: daecore update'
        return 0
    fi
    if command -v pipx >/dev/null 2>&1 && pipx list --short 2>/dev/null | grep -q '^daecore '; then
        say 'Daecore is already installed with pipx, but its command folder is not on PATH.'
        say 'To fix that, run: pipx ensurepath'
        say 'Then open a new terminal.'
        return 0
    fi
    if ! uv=$(find_uv); then
        install_uv
        uv=$(find_uv) || fail 'uv was installed but cannot be found. Open a new terminal, then run this installer again.'
    fi
    bin=$("$uv" tool dir --bin) || fail 'uv could not name its command folder.'
    # An installed Daecore is updated by `daecore update`, never installed over.
    if "$uv" tool list 2>/dev/null | grep -q '^daecore '; then
        say 'Daecore is already installed with uv, but its command folder is not on PATH.'
        put_on_path
        say ''
        say 'Open a new terminal. To update Daecore, run: daecore update'
        editor_hint
        return 0
    fi
    say 'Installing Daecore...'
    # uv warns when its command folder is not on PATH; that is handled below.
    PATH="$bin:$PATH" "$uv" tool install --python 3.14 daecore || fail 'uv could not install Daecore; its message is above.'
    case ":$PATH:" in
        *":$bin:"*)
            say ''
            say 'Daecore is installed. Next, run: daecore setup'
            ;;
        *)
            put_on_path
            say ''
            say 'Daecore is installed. Open a new terminal, then run: daecore setup'
            editor_hint
            ;;
    esac
}

main "$@"
