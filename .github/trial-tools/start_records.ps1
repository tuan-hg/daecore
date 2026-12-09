# Trial tool, removed with trials.yml: print what the kept verifier sandbox recorded about each service start,
# and what Windows logged about Python processes that crashed.
$homes = Get-ChildItem -Path "$env:SystemDrive\daecore-sandbox\*\home" -Directory -ErrorAction SilentlyContinue
if (-not $homes) { 'no kept sandbox home' }
foreach ($sandboxHome in $homes) {
    "===== $($sandboxHome.FullName)"
    '--- daemon-boot.log'
    $boot = Join-Path $sandboxHome.FullName 'daemon-boot.log'
    if (Test-Path -LiteralPath $boot) { Get-Content -LiteralPath $boot -Tail 60 }
    '--- service starts in command-history.jsonl'
    $history = Join-Path $sandboxHome.FullName 'command-history.jsonl'
    if (Test-Path -LiteralPath $history) {
        Select-String -LiteralPath $history -Pattern 'cli\.serve' | ForEach-Object Line
    }
    '--- daemon_events.jsonl, last 40 lines'
    $events = Join-Path $sandboxHome.FullName 'daemon_events.jsonl'
    if (Test-Path -LiteralPath $events) { Get-Content -LiteralPath $events -Tail 40 }
    '--- relay folder'
    $relay = Join-Path $sandboxHome.FullName 'relay'
    if (Test-Path -LiteralPath $relay) {
        foreach ($item in Get-ChildItem -LiteralPath $relay -Force) {
            "$($item.Name)  $($item.Length) bytes  $($item.LastWriteTime.ToString('o'))"
            # A start request carries the service's environment; results and outcomes hold only a pid and a state.
            $request = $item.Name -like '.daemon-spawn-*' -and $item.Name -notlike '*-result.json'
            if ($item.Name -like '*.json' -and -not $request) { Get-Content -LiteralPath $item.FullName -Raw }
        }
    }
}
'===== Windows application errors that name Python, last hour'
Get-WinEvent -FilterHashtable @{ LogName = 'Application'; Level = 2; StartTime = (Get-Date).AddHours(-1) } `
    -ErrorAction SilentlyContinue |
    Where-Object { $_.Message -like '*python*' } |
    Select-Object -First 20 |
    ForEach-Object { "$($_.TimeCreated.ToString('o')) $($_.ProviderName) $($_.Id)"; $_.Message }
