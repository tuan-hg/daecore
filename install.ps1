# Install the `daecore` command on Windows, from PowerShell:
#
#   irm https://raw.githubusercontent.com/tuan-hg/daecore/main/install.ps1 | iex
#
# PowerShell's execution policy does not apply to text run through `iex`, so
# this works under the default policy. uv documents its own installer with the
# policy eased, so it runs below in a separate PowerShell that eases it for
# that run only.
#
# It installs uv when it is missing, installs Daecore with uv and puts the
# command on PATH. Setup is the next step: open a new terminal and run
# `daecore setup`. `daecore uninstall` later removes Daecore, the command
# included.
#
# The script is one block, so a download that stops partway runs nothing, and
# an error ends this script without closing the PowerShell window.

& {
    # uv on PATH, or in the folder its installer uses before PATH names it.
    function Find-Uv {
        $command = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($command) { return $command.Source }
        $folders = @($env:UV_INSTALL_DIR, $env:XDG_BIN_HOME)
        if ($env:XDG_DATA_HOME) { $folders += Join-Path $env:XDG_DATA_HOME '..\bin' }
        $folders += Join-Path $env:USERPROFILE '.local\bin'
        foreach ($folder in $folders) {
            if ($folder) {
                $candidate = Join-Path $folder 'uv.exe'
                if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
            }
        }
        return $null
    }

    $existing = Get-Command daecore -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($existing) {
        Write-Host "Daecore is already installed: $($existing.Source)"
        Write-Host 'To update it, run: daecore update'
        return
    }
    $pipx = Get-Command pipx -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($pipx -and ((& $pipx.Source list --short 2>$null) -match '^daecore ')) {
        Write-Host 'Daecore is already installed with pipx, but its command folder is not on PATH.'
        Write-Host 'To fix that, run: pipx ensurepath'
        Write-Host 'Then open a new terminal.'
        return
    }

    $uv = Find-Uv
    if (-not $uv) {
        Write-Host 'Installing uv, which installs Daecore...'
        # Daecore's command folder is put on PATH below, and uv is installed in it.
        # A separate PowerShell keeps the setting out of this window.
        $installUv = '$env:UV_NO_MODIFY_PATH = ''1''; irm https://astral.sh/uv/install.ps1 | iex'
        & powershell -NoProfile -ExecutionPolicy ByPass -Command $installUv
        if ($LASTEXITCODE -ne 0) { throw "Daecore installer: uv's installer stopped; its message is above." }
        $uv = Find-Uv
        if (-not $uv) { throw 'Daecore installer: uv was installed but cannot be found. Open a new terminal, then run this installer again.' }
    }

    $bin = & $uv tool dir --bin
    if ($LASTEXITCODE -ne 0 -or -not $bin) { throw 'Daecore installer: uv could not name its command folder.' }
    $bin = ([string]($bin | Select-Object -First 1)).Trim()
    $onPath = $env:PATH -split ';' | Where-Object { $_ -and $_.TrimEnd('\') -ieq $bin.TrimEnd('\') }
    $editorHint = 'In VS Code or another editor, close every window of the editor and start it again first.'

    # An installed Daecore is updated by `daecore update`, never installed over.
    if ((& $uv tool list 2>$null) -match '^daecore ') {
        Write-Host 'Daecore is already installed with uv, but its command folder is not on PATH.'
        & $uv tool update-shell
        if ($LASTEXITCODE -ne 0) { Write-Host "Add $bin to PATH, then open a new terminal." }
        Write-Host ''
        Write-Host 'Open a new terminal. To update Daecore, run: daecore update'
        Write-Host $editorHint
        return
    }

    Write-Host 'Installing Daecore...'
    # uv warns when its command folder is not on PATH; that is handled below.
    $path = $env:PATH
    try {
        $env:PATH = "$bin;$path"
        & $uv tool install --python 3.14 daecore
    } finally {
        $env:PATH = $path
    }
    if ($LASTEXITCODE -ne 0) { throw 'Daecore installer: uv could not install Daecore; its message is above.' }

    if ($onPath) {
        Write-Host ''
        Write-Host 'Daecore is installed. Next, run: daecore setup'
        return
    }
    & $uv tool update-shell
    if ($LASTEXITCODE -ne 0) { Write-Host "Add $bin to PATH, then open a new terminal." }
    Write-Host ''
    Write-Host 'Daecore is installed. Open a new terminal, then run: daecore setup'
    Write-Host $editorHint
}
