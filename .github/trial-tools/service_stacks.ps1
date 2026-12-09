# Trial tool, removed with trials.yml: while the installed verifier runs, write the Python stacks of every
# process started from its sandbox, so a first start that never becomes ready shows where it waits.
param(
    [Parameter(Mandatory)][string]$PySpy,
    [Parameter(Mandatory)][string]$Out,
    [int]$Seconds = 40,
    [int]$Minutes = 120
)
$deadline = (Get-Date).AddMinutes($Minutes)
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Out) | Out-Null
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds $Seconds
    # Every Python: a process created through WMI may not show its command line to this one.
    $pythons = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $null -eq $_.CommandLine -or $_.CommandLine -like '*daecore-sandbox*' }
    foreach ($process in $pythons) {
        $command = if ($null -eq $process.CommandLine) { "(unreadable) $($process.ExecutablePath)" } else { $process.CommandLine }
        Add-Content -LiteralPath $Out -Value @(
            "===== $(Get-Date -Format o) pid $($process.ProcessId) parent $($process.ParentProcessId)",
            "command: $command")
        & $PySpy dump --pid $process.ProcessId 2>&1 | Add-Content -LiteralPath $Out
        Add-Content -LiteralPath $Out -Value '----- native'
        & $PySpy dump --native --pid $process.ProcessId 2>&1 | Add-Content -LiteralPath $Out
    }
}
